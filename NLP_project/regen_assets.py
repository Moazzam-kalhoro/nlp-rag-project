"""
regen_assets.py -- (1) VERIFY that figures/tables agree with results/results.json
                   (2) rebuild Table IV (fits one IEEE column) and Fig. 4 (legend no longer overlaps) in seconds,
                       without re-running the experiment.
Usage:  python regen_assets.py            (reads ./results/results.json, writes into ./results/)
"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else "results"
R = json.load(open(f"{OUT}/results.json"))
NICE = {"closed_book": "Closed-book", "tfidf": "TF-IDF", "bm25": "BM25", "dense": "Dense (SBERT)", "hybrid": "Hybrid (RRF)"}
n, k = R["config"]["n_test"], R["config"]["k"]
fmt = lambda x: f"{100 * x:.1f}"

# ---------------- 1. consistency checks (figure numbers <-> tables <-> metrics) ----------------
print(f"CHECKS  (n_test={n}, k={k})")
ok = True
for s, M in R["outcome_matrix"].items():
    if s == "closed_book":
        continue
    tot = sum(map(sum, M))
    hit = (M[0][0] + M[0][1]) / tot
    cor = (M[0][0] + M[1][0]) / tot
    tax = R["error_taxonomy"][s]
    cor_tax = tax.get("correct", 0) / n
    r_k = R["retrieval"][s][f"recall@{k}"]
    checks = {"matrix cells sum to n_test": tot == n,
              f"gold-retrieved share == Recall@{k}": abs(hit - r_k) < 1e-9,
              "correct share == taxonomy 'correct'": abs(cor - cor_tax) < 1e-9,
              "taxonomy counts sum to n_test": sum(tax.values()) == n}
    for name, res in checks.items():
        ok &= bool(res)
        print(f"  [{'PASS' if res else 'FAIL'}] {NICE[s]:14s} {name}")
print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED -- investigate before submitting")

# ---------------- 2. Table IV that fits a single column ----------------
order = ["correct", "reader_error", "abstained", "retrieval_failure", "hallucination", "closed_book_error"]
head = {"correct": "Correct", "reader_error": "Reader err.", "abstained": "Abstain", "retrieval_failure": "Retr.\\ fail",
        "hallucination": "Halluc.", "closed_book_error": "No retr."}
cols = [c for c in order if any(c in v for v in R["error_taxonomy"].values())]
L = ["\\begin{table}[t]\\caption{Error taxonomy (\\% of test questions). ``No retr.'' = wrong closed-book answer.}\\label{tab:errors}\\centering\\small",
     "\\resizebox{\\columnwidth}{!}{\\begin{tabular}{l" + "c" * len(cols) + "}\\toprule System & " + " & ".join(head[c] for c in cols) + "\\\\\\midrule"]
for s, v in R["error_taxonomy"].items():
    L.append(f"{NICE[s]} & " + " & ".join(fmt(v.get(c, 0) / n) for c in cols) + "\\\\")
L.append("\\bottomrule\\end{tabular}}\\end{table}")
open(f"{OUT}/table_errors.tex", "w").write("\n".join(L))

# ---------------- 3. Fig. 4 with the legend above the bars ----------------
gs = list(R["generation"])
fig, ax = plt.subplots(figsize=(4.6, 3.0)); w = 0.26; x = np.arange(len(gs))
for j, (key, lab) in enumerate([("EM", "EM"), ("F1", "F1"), ("faithfulness", "Faithfulness")]):
    ax.bar(x + (j - 1) * w, [R["generation"][s][key] or 0 for s in gs], w, label=lab)
ax.set_xticks(x); ax.set_xticklabels([NICE[s] for s in gs], rotation=15); ax.set_ylim(0, 1.15)
ax.legend(ncol=3, fontsize=7, loc="upper left"); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_generation_scores.png", dpi=300); plt.close(fig)
print(f"Rewrote {OUT}/table_errors.tex and {OUT}/fig_generation_scores.png")
