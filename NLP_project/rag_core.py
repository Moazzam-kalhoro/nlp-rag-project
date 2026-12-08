"""
rag_core.py  --  Core library for the RAG question-answering project (NLP Assignment 02)

Contains:
  1. Data loading (SQuAD v1.1) and corpus construction
  2. Text preprocessing / normalisation
  3. Three retrievers (TF-IDF, BM25, Dense SBERT) + Hybrid (Reciprocal Rank Fusion)
  4. Generators (Flan-T5 for RAG / closed-book, extractive baseline for offline debugging)
  5. Evaluation metrics (retrieval, answer quality, faithfulness, hallucination)
"""
from __future__ import annotations

import json
import random
import re
import string
import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer

# --------------------------------------------------------------------------------------
# 1. DATA
# --------------------------------------------------------------------------------------
@dataclass
class QAExample:
    qid: str
    question: str
    answers: List[str]
    gold_pid: int          # index of the gold passage in the corpus


def _build_from_rows(rows: Sequence[dict]):
    """rows: dicts with keys id, context, question, answers(list[str])."""
    pid_of: Dict[str, int] = {}
    passages: List[str] = []
    examples: List[QAExample] = []
    for r in rows:
        ctx = r["context"]
        if ctx not in pid_of:
            pid_of[ctx] = len(passages)
            passages.append(ctx)
        examples.append(QAExample(r["id"], r["question"], list(dict.fromkeys(r["answers"])), pid_of[ctx]))
    return passages, examples


def load_squad(n_questions: int = 1000, seed: int = 42, squad_json: str | None = None):
    """
    Returns (passages, examples).
    * corpus  = ALL unique paragraphs of the SQuAD v1.1 validation set (distractors included)
    * queries = a random sample of n_questions questions
    Either loads the official JSON file (dev-v1.1.json) or downloads it through HuggingFace.
    """
    rows = []
    if squad_json:
        with open(squad_json, encoding="utf-8") as f:
            data = json.load(f)["data"]
        for art in data:
            for par in art["paragraphs"]:
                for qa in par["qas"]:
                    rows.append(dict(id=qa["id"], context=par["context"], question=qa["question"],
                                     answers=[a["text"] for a in qa["answers"]]))
    else:
        from datasets import load_dataset
        ds = load_dataset("rajpurkar/squad", split="validation")
        for r in ds:
            rows.append(dict(id=r["id"], context=r["context"], question=r["question"],
                             answers=r["answers"]["text"]))
    passages, examples = _build_from_rows(rows)
    rng = random.Random(seed)
    if n_questions and n_questions < len(examples):
        examples = rng.sample(examples, n_questions)
    return passages, examples


def split_dev_test(examples: List[QAExample], dev_frac: float = 0.3, seed: int = 42):
    """Dev split is used ONLY to tune hyper-parameters (hybrid weight); test split for final numbers."""
    ex = examples[:]
    random.Random(seed).shuffle(ex)
    n_dev = int(len(ex) * dev_frac)
    return ex[:n_dev], ex[n_dev:]


# --------------------------------------------------------------------------------------
# 2. PREPROCESSING
# --------------------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"[a-z0-9]+")
try:                                    # stemming is optional (nltk has no data download need for Porter)
    from nltk.stem import PorterStemmer
    _stemmer = PorterStemmer()
    _stem = _stemmer.stem
except Exception:                       # pragma: no cover
    _stem = lambda w: w                 # noqa: E731


def normalize_text(text: str) -> str:
    """Whitespace + unicode-quote normalisation used before chunking / display."""
    text = text.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", text).strip()


def sparse_tokens(text: str, stem: bool = True) -> List[str]:
    """lower-case -> regex tokenisation -> stop-word removal -> Porter stemming (sparse retrievers only)."""
    toks = [t for t in _TOKEN_RE.findall(text.lower()) if t not in ENGLISH_STOP_WORDS]
    return [_stem(t) for t in toks] if stem else toks


def chunk_text(text: str, chunk_words: int = 120, overlap: int = 30) -> List[str]:
    """Sliding-window chunking (used by the web app for user-supplied documents)."""
    words = normalize_text(text).split()
    if len(words) <= chunk_words:
        return [" ".join(words)] if words else []
    step = max(1, chunk_words - overlap)
    return [" ".join(words[i:i + chunk_words]) for i in range(0, len(words), step)
            if len(words[i:i + chunk_words]) > overlap]


# --------------------------------------------------------------------------------------
# 3. RETRIEVERS
# --------------------------------------------------------------------------------------
class Retriever:
    name = "base"

    def score_matrix(self, queries: Sequence[str]) -> np.ndarray:        # (n_queries, n_passages)
        raise NotImplementedError

    def search(self, queries: Sequence[str], k: int = 5):
        S = self.score_matrix(queries)
        k = min(k, S.shape[1])
        idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
        order = np.take_along_axis(S, idx, 1).argsort(1)[:, ::-1]
        idx = np.take_along_axis(idx, order, 1)
        return idx, np.take_along_axis(S, idx, 1)


class TfidfRetriever(Retriever):
    name = "tfidf"

    def __init__(self, passages: Sequence[str]):
        self.vec = TfidfVectorizer(analyzer=sparse_tokens, sublinear_tf=True)
        self.P = self.vec.fit_transform(passages)

    def score_matrix(self, queries):
        return (self.vec.transform(queries) @ self.P.T).toarray()


class BM25Retriever(Retriever):
    """Okapi BM25 implemented with sparse matrices (k1=1.5, b=0.75)."""
    name = "bm25"

    def __init__(self, passages: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.vec = CountVectorizer(analyzer=sparse_tokens)
        tf = self.vec.fit_transform(passages).tocsr().astype(float)
        n_docs = tf.shape[0]
        dl = np.asarray(tf.sum(1)).ravel()
        avgdl = dl.mean()
        df = np.asarray((tf > 0).sum(0)).ravel()
        idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5))
        coo = tf.tocoo()
        denom = coo.data + k1 * (1 - b + b * dl[coo.row] / avgdl)
        w = idf[coo.col] * coo.data * (k1 + 1) / denom
        self.W = csr_matrix((w, (coo.row, coo.col)), shape=tf.shape).T.tocsr()   # terms x docs

    def score_matrix(self, queries):
        q = self.vec.transform(queries).tocsr()
        q.data[:] = 1.0
        return (q @ self.W).toarray()


class DenseRetriever(Retriever):
    """Bi-encoder retrieval with Sentence-BERT (exact cosine search; use FAISS for >1M passages)."""
    name = "dense"

    def __init__(self, passages: Sequence[str], model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 device: str | None = None, batch_size: int = 64):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device=device)
        self.P = self.model.encode(list(passages), batch_size=batch_size, normalize_embeddings=True,
                                   show_progress_bar=True, convert_to_numpy=True)

    def score_matrix(self, queries):
        Q = self.model.encode(list(queries), batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
        return Q @ self.P.T


def _ranks(S: np.ndarray) -> np.ndarray:
    """rank (1 = best) of every passage for every query"""
    order = np.argsort(-S, axis=1)
    ranks = np.empty_like(order)
    rows = np.arange(S.shape[0])[:, None]
    ranks[rows, order] = np.arange(1, S.shape[1] + 1)[None, :]
    return ranks


class HybridRetriever(Retriever):
    """Reciprocal Rank Fusion (Cormack et al., 2009):  score = w/(c+rank_sparse) + (1-w)/(c+rank_dense)."""
    name = "hybrid"

    def __init__(self, sparse: Retriever, dense: Retriever, weight: float = 0.5, c: int = 60):
        self.sparse, self.dense, self.weight, self.c = sparse, dense, weight, c
        self._cache = {}

    def score_matrix(self, queries):
        key = tuple(queries)
        if key not in self._cache:                       # cache base matrices so tuning w is cheap
            self._cache = {key: (self.sparse.score_matrix(queries), self.dense.score_matrix(queries))}
        Ss, Sd = self._cache[key]
        return self.weight / (self.c + _ranks(Ss)) + (1 - self.weight) / (self.c + _ranks(Sd))


# --------------------------------------------------------------------------------------
# 4. GENERATORS
# --------------------------------------------------------------------------------------
RAG_PROMPT = ("Answer the question using only the context. Reply with a short span copied from the context. "
              "If the context does not contain the answer, reply 'unanswerable'.\n"
              "Question: {q}\nContext: {ctx}\nAnswer:")
CLOSED_PROMPT = "Answer the question with a short answer.\nQuestion: {q}\nAnswer:"


class FlanT5Generator:
    def __init__(self, model_name: str = "google/flan-t5-base", device: str | None = None,
                 max_input_tokens: int = 768, max_new_tokens: int = 32, batch_size: int = 8):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device).eval()
        self.max_in, self.max_new, self.bs = max_input_tokens, max_new_tokens, batch_size

    def generate(self, questions: Sequence[str], contexts: Sequence[Sequence[str]]) -> List[str]:
        prompts = [CLOSED_PROMPT.format(q=q) if not c else
                   RAG_PROMPT.format(q=q, ctx="\n".join(f"[{i+1}] {p}" for i, p in enumerate(c)))
                   for q, c in zip(questions, contexts)]
        out: List[str] = []
        for i in range(0, len(prompts), self.bs):
            enc = self.tok(prompts[i:i + self.bs], return_tensors="pt", padding=True,
                           truncation=True, max_length=self.max_in).to(self.device)
            with self.torch.no_grad():
                ids = self.model.generate(**enc, max_new_tokens=self.max_new, num_beams=2)
            out += [s.strip() for s in self.tok.batch_decode(ids, skip_special_tokens=True)]
        return out


class ExtractiveGenerator:
    """Non-neural debugging baseline: returns the context sentence with the highest question overlap."""

    def generate(self, questions, contexts):
        res = []
        for q, ctxs in zip(questions, contexts):
            if not ctxs:
                res.append("")
                continue
            qt = set(sparse_tokens(q))
            sents = [s for c in ctxs for s in re.split(r"(?<=[.!?])\s+", c) if s]
            res.append(max(sents, key=lambda s: len(qt & set(sparse_tokens(s)))))
        return res


# --------------------------------------------------------------------------------------
# 5. METRICS
# --------------------------------------------------------------------------------------
def normalize_answer(s: str) -> str:
    """Official SQuAD normalisation: lower-case, strip punctuation / articles / extra spaces."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, golds: Sequence[str]) -> float:
    return float(any(normalize_answer(pred) == normalize_answer(g) for g in golds))


def f1_score(pred: str, golds: Sequence[str]) -> float:
    def f1(p, g):
        pt, gt = normalize_answer(p).split(), normalize_answer(g).split()
        common = Counter(pt) & Counter(gt)
        n = sum(common.values())
        if n == 0:
            return 0.0
        prec, rec = n / len(pt), n / len(gt)
        return 2 * prec * rec / (prec + rec)
    return max(f1(pred, g) for g in golds)


def groundedness(answer: str, context: str) -> float:
    """Lexical faithfulness: share of the answer's content tokens that occur in the retrieved context."""
    at = sparse_tokens(answer, stem=False)
    if not at:
        return 1.0
    ct = set(sparse_tokens(context, stem=False))
    return sum(t in ct for t in at) / len(at)


def is_abstention(answer: str) -> bool:
    return "unanswerable" in answer.lower() or not answer.strip()


def retrieval_metrics(top_idx: np.ndarray, gold: Sequence[int], ks=(1, 3, 5, 10)) -> Dict[str, float]:
    gold = np.asarray(gold)
    res = {}
    for k in ks:
        if k > top_idx.shape[1]:
            continue
        hit = (top_idx[:, :k] == gold[:, None]).any(1)
        res[f"recall@{k}"] = float(hit.mean())
        res[f"precision@{k}"] = float(hit.mean() / k)     # exactly one gold passage per question
    match = top_idx == gold[:, None]
    first = np.where(match.any(1), match.argmax(1) + 1, np.inf)
    res["mrr"] = float(np.mean(1.0 / first))
    return res


def bootstrap_ci(values: Sequence[float], n_boot: int = 1000, seed: int = 0):
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def timed(fn: Callable, *a, **kw):
    t = time.perf_counter()
    out = fn(*a, **kw)
    return out, time.perf_counter() - t
