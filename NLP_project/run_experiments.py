"""
run_experiments.py -- reproduces every number, table and figure used in the report.

Full experiment (GPU/Colab recommended):
    python run_experiments.py --n_questions 1000 --k 3

Offline smoke test (no internet / no GPU needed):
    python tests/make_smoke_data.py
    python run_experiments.py --squad_json tests/smoke_squad.json --n_questions 0 \
        --retrievers tfidf,bm25 --gen_systems closed_book,tfidf,bm25 --generator extractive --out results_smoke
"""
import argparse, json, os, platform, sys, time
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import rag_core as rc

NICE = {"closed_book": "Closed-book", "tfidf": "TF-IDF", "bm25": "BM25", "dense": "Dense (SBERT)", "hybrid": "Hybrid (RRF)"}


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--n_questions", type=int, default=1000, help="0 = use all questions")
    p.add_argument("--k", type=int, default=3, help="passages passed to the generator")
    p.add_argument("--dev_frac", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--squad_json", default=None)
    p.add_argument("--retrievers", default="tfidf,bm25,dense,hybrid")
    p.add_argument("--gen_systems", default="closed_book,bm25,dense,hybrid")
    p.add_argument("--generator", choices=["flan", "extractive"], default="flan")
    p.add_argument("--gen_model", default="google/flan-t5-base")
    p.add_argument("--dense_model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--w_grid", default="0.2,0.35,0.5,0.65,0.8")
    p.add_argument("--out", default="results")
    return p.parse_args()


def fmt(x, pct=True, d=1):
    return f"{100 * x:.{d}f}" if pct else f"{x:.{d}f}"


def main():
    a = parse()
    os.makedirs(a.out, exist_ok=True)
    np.random.seed(a.seed)

    # ---------------- Task 1: data ----------------
    passages, examples = rc.load_squad(a.n_questions, a.seed, a.squad_json)
    passages = [rc.normalize_text(p) for p in passages]
    dev, test = rc.split_dev_test(examples, a.dev_frac, a.seed)
    print(f"corpus={len(passages)} passages | dev={len(dev)} | test={len(test)} questions")
    q_dev, g_dev = [e.question for e in dev], [e.gold_pid for e in dev]
    q_test, g_test = [e.question for e in test], [e.gold_pid for e in test]

    # ---------------- Task 2: retrievers ----------------
    names = a.retrievers.split(",")
    R = {}
    if "tfidf" in names: R["tfidf"] = rc.TfidfRetriever(passages)
    if "bm25" in names or "hybrid" in names: R["bm25"] = rc.BM25Retriever(passages)
    if "dense" in names or "hybrid" in names: R["dense"] = rc.DenseRetriever(passages, a.dense_model)
    best_w = None
    if "hybrid" in names:
        H = rc.HybridRetriever(R["bm25"], R["dense"])
        scores = {}
        for w in map(float, a.w_grid.split(",")):
            H.weight = w
            idx, _ = H.search(q_dev, 10)
            m = rc.retrieval_metrics(idx, g_dev, ks=(a.k,))
            scores[w] = (m[f"recall@{a.k}"], m["mrr"])
        best_w = max(scores, key=scores.get)
        H.weight = best_w
        R["hybrid"] = H
        print("hybrid weight tuning on DEV:", scores, "-> best", best_w)
    R = {n: R[n] for n in names if n in R}

    # ---------------- Task 3: retrieval evaluation (test split) ----------------
    ks = tuple(range(1, 11))
    results = {"config": vars(a) | {"corpus_size": len(passages), "n_dev": len(dev), "n_test": len(test),
                                    "hybrid_weight": best_w, "python": sys.version.split()[0],
                                    "platform": platform.platform()},
               "retrieval": {}, "generation": {}}
    tops = {}
    for n, r in R.items():
        (idx, _), dt = rc.timed(r.search, q_test, 10)
        tops[n] = idx
        m = rc.retrieval_metrics(idx, g_test, ks)
        m["latency_ms_per_query"] = 1000 * dt / len(q_test)
        results["retrieval"][n] = m
        print(f"[retrieval] {n:7s} R@1={m['recall@1']:.3f} R@3={m['recall@3']:.3f} R@5={m['recall@5']:.3f} MRR={m['mrr']:.3f}")

    # ---------------- Task 3: generation evaluation ----------------
    gen = rc.FlanT5Generator(a.gen_model) if a.generator == "flan" else rc.ExtractiveGenerator()
    rows, cat_counts, outcome = [], {}, {}
    for sysname in a.gen_systems.split(","):
        if sysname == "closed_book":
            ctxs = [[] for _ in test]
            gold_hit = np.zeros(len(test), dtype=bool)
        else:
            ctxs = [[passages[j] for j in row[:a.k]] for row in tops[sysname]]
            gold_hit = (tops[sysname][:, :a.k] == np.asarray(g_test)[:, None]).any(1)
        preds, dt = rc.timed(gen.generate, q_test, ctxs)
        em = np.array([rc.exact_match(p, e.answers) for p, e in zip(preds, test)])
        f1 = np.array([rc.f1_score(p, e.answers) for p, e in zip(preds, test)])
        gr = np.array([rc.groundedness(p, "\n".join(c)) for p, c in zip(preds, ctxs)])
        abst = np.array([rc.is_abstention(p) for p in preds])
        correct = f1 >= 0.5
        halluc = (~correct) & (~abst) & (gr < 1.0)           # wrong AND not supported by retrieved context
        cats = []
        for i in range(len(test)):
            if correct[i]: cats.append("correct")
            elif abst[i]: cats.append("abstained")
            elif sysname == "closed_book": cats.append("closed_book_error")
            elif not gold_hit[i]: cats.append("retrieval_failure")
            elif gr[i] < 1.0: cats.append("hallucination")
            else: cats.append("reader_error")
        cat_counts[sysname] = pd.Series(cats).value_counts().to_dict()
        outcome[sysname] = [[int((gold_hit & correct).sum()), int((gold_hit & ~correct).sum())],
                            [int((~gold_hit & correct).sum()), int((~gold_hit & ~correct).sum())]]
        results["generation"][sysname] = {
            "EM": em.mean(), "EM_ci": rc.bootstrap_ci(em), "F1": f1.mean(), "F1_ci": rc.bootstrap_ci(f1),
            "faithfulness": None if sysname == "closed_book" else gr.mean(),
            "hallucination_rate": halluc.mean(), "abstention_rate": abst.mean(),
            "latency_s_per_query": dt / len(test)}
        for i, e in enumerate(test):
            rows.append(dict(system=sysname, qid=e.qid, question=e.question, gold="|".join(e.answers),
                             prediction=preds[i], EM=em[i], F1=round(f1[i], 3), groundedness=round(gr[i], 3),
                             gold_in_topk=bool(gold_hit[i]), category=cats[i]))
        g = results["generation"][sysname]
        print(f"[generation] {sysname:12s} EM={g['EM']:.3f} F1={g['F1']:.3f} halluc={g['hallucination_rate']:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(f"{a.out}/predictions_all.csv", index=False)
    df[df.category != "correct"].groupby("system").head(150).to_csv(f"{a.out}/error_samples.csv", index=False)
    results["error_taxonomy"], results["outcome_matrix"] = cat_counts, outcome
    json.dump(results, open(f"{a.out}/results.json", "w"), indent=2, default=float)

    # ---------------- Task 5: figures ----------------
    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(figsize=(4.2, 2.9))
    for n in R: ax.plot(ks, [results["retrieval"][n][f"recall@{k}"] for k in ks], marker="o", ms=3, label=NICE[n])
    ax.set_xlabel("k (retrieved passages)"); ax.set_ylabel("Recall@k"); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(f"{a.out}/fig_retrieval_recall.png", dpi=300); plt.close(fig)

    gs = list(results["generation"])
    fig, ax = plt.subplots(figsize=(4.6, 2.9)); w = 0.26; x = np.arange(len(gs))
    for j, (key, lab) in enumerate([("EM", "EM"), ("F1", "F1"), ("faithfulness", "Faithfulness")]):
        vals = [results["generation"][s][key] or 0 for s in gs]
        ax.bar(x + (j - 1) * w, vals, w, label=lab)
    ax.set_xticks(x); ax.set_xticklabels([NICE[s] for s in gs], rotation=15); ax.set_ylim(0, 1.05)
    ax.legend(ncol=3, fontsize=7, loc="lower right"); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(f"{a.out}/fig_generation_scores.png", dpi=300); plt.close(fig)

    rag_sys = [s for s in gs if s != "closed_book"]
    if rag_sys:
        fig, axs = plt.subplots(1, len(rag_sys), figsize=(1.9 * len(rag_sys) + 0.6, 2.2), squeeze=False)
        for ax, s in zip(axs[0], rag_sys):
            M = np.array(outcome[s]); ax.imshow(M, cmap="Blues")
            for (i, j), v in np.ndenumerate(M): ax.text(j, i, v, ha="center", va="center", fontsize=8)
            ax.set_xticks([0, 1]); ax.set_xticklabels(["correct", "wrong"], fontsize=7)
            ax.set_yticks([0, 1]); ax.set_yticklabels(["gold\nretrieved", "gold\nmissed"], fontsize=7)
            ax.set_title(NICE[s], fontsize=8)
        fig.tight_layout(); fig.savefig(f"{a.out}/fig_outcome_matrix.png", dpi=300); plt.close(fig)

    tax = pd.DataFrame(cat_counts).T.fillna(0)
    tax = tax.div(tax.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    tax.rename(index=NICE).plot(kind="barh", stacked=True, ax=ax, colormap="tab20c")
    ax.set_xlabel("Share of test questions"); ax.legend(fontsize=6, loc="center left", bbox_to_anchor=(1, .5))
    fig.tight_layout(); fig.savefig(f"{a.out}/fig_error_taxonomy.png", dpi=300); plt.close(fig)

    # ---------------- LaTeX tables for the IEEE report ----------------
    L = []
    L.append("\\begin{table}[t]\\caption{Retrieval performance on the test split (\\%).}\\label{tab:retrieval}\\centering\\small")
    L.append("\\begin{tabular}{lccccc}\\toprule Retriever & R@1 & R@3 & R@5 & MRR & ms/query\\\\\\midrule")
    for n, m in results["retrieval"].items():
        L.append(f"{NICE[n]} & {fmt(m['recall@1'])} & {fmt(m['recall@3'])} & {fmt(m['recall@5'])} & {fmt(m['mrr'])} & {m['latency_ms_per_query']:.1f}\\\\")
    L.append("\\bottomrule\\end{tabular}\\end{table}")
    open(f"{a.out}/table_retrieval.tex", "w").write("\n".join(L))

    L = ["\\begin{table}[t]\\caption{Answer quality and faithfulness on the test split (\\%). Brackets: 95\\% bootstrap CI of F1.}\\label{tab:generation}\\centering\\small",
         "\\begin{tabular}{lcccc}\\toprule System & EM & F1 [95\\% CI] & Faithful. & Halluc.\\\\\\midrule"]
    for s, g in results["generation"].items():
        faith = "--" if g["faithfulness"] is None else fmt(g["faithfulness"])
        L.append(f"{NICE[s]} & {fmt(g['EM'])} & {fmt(g['F1'])} [{fmt(g['F1_ci'][0])}, {fmt(g['F1_ci'][1])}] & {faith} & {fmt(g['hallucination_rate'])}\\\\")
    L.append("\\bottomrule\\end{tabular}\\end{table}")
    open(f"{a.out}/table_generation.tex", "w").write("\n".join(L))

    cols = list(tax.columns)
    L = ["\\begin{table}[t]\\caption{Error taxonomy (\\% of test questions).}\\label{tab:errors}\\centering\\small",
         "\\begin{tabular}{l" + "c" * len(cols) + "}\\toprule System & " + " & ".join(c.replace("_", " ") for c in cols) + "\\\\\\midrule"]
    for s in tax.index:
        L.append(f"{NICE[s]} & " + " & ".join(fmt(tax.loc[s, c]) for c in cols) + "\\\\")
    L.append("\\bottomrule\\end{tabular}\\end{table}")
    open(f"{a.out}/table_errors.tex", "w").write("\n".join(L))
    print(f"\nDone. Outputs in ./{a.out}/")


if __name__ == "__main__":
    main()
