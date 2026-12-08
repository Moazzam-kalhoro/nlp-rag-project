"""Run: python tests/test_core.py   (offline unit tests of metrics + retrievers + hybrid fusion)"""
import sys, json; sys.path.insert(0, ".")
import numpy as np, rag_core as rc

# metrics
assert rc.normalize_answer("The  Eiffel-Tower!") == "eiffeltower"
assert rc.exact_match("the Eiffel Tower", ["Eiffel Tower"]) == 1.0
assert abs(rc.f1_score("big red dog", ["red dog"]) - 0.8) < 1e-9
assert rc.groundedness("red dog", "a big red dog runs") == 1.0 and rc.groundedness("blue cat", "a big red dog") == 0.0
top = np.array([[3, 1, 2], [0, 1, 2]]); m = rc.retrieval_metrics(top, [1, 5], ks=(1, 3))
assert m["recall@1"] == 0.0 and m["recall@3"] == 0.5 and abs(m["mrr"] - 0.25) < 1e-9
# chunking
ch = rc.chunk_text(" ".join(str(i) for i in range(300)), 120, 30); assert len(ch) >= 3 and ch[0].split()[-1] == "119"

# retrievers on synthetic corpus
data = json.load(open("tests/smoke_squad.json"))["data"][0]["paragraphs"]
P = [d["context"] for d in data]; Q = [d["qas"][1]["question"] for d in data]; gold = list(range(len(P)))
for R in (rc.TfidfRetriever(P), rc.BM25Retriever(P)):
    idx, _ = R.search(Q, 5); assert rc.retrieval_metrics(idx, gold, (1,))["recall@1"] > 0.95, R.name

# hybrid: stub dense retriever with random scores must not break fusion; weight=1 must equal BM25 ranking
class Stub(rc.Retriever):
    def score_matrix(self, q): return np.random.default_rng(0).random((len(q), len(P)))
bm = rc.BM25Retriever(P); H = rc.HybridRetriever(bm, Stub(), weight=1.0)
assert (H.search(Q, 5)[0][:, 0] == bm.search(Q, 5)[0][:, 0]).all()
H.weight = 0.5; assert H.search(Q, 5)[0].shape == (len(Q), 5)
print("all tests passed")
