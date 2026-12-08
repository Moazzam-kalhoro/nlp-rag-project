"""
app.py -- Streamlit RAG question-answering application (Task 4)
Run:  streamlit run app.py
"""
import streamlit as st
import rag_core as rc

st.set_page_config(page_title="RAG QA System", page_icon="🔎", layout="wide")
st.title("🔎 Retrieval-Augmented Question Answering")
st.caption("NLP Assignment 02 · Retrieval (TF-IDF / BM25 / Dense / Hybrid) + Flan-T5 generator · answers are checked against the retrieved evidence")

with st.sidebar:
    st.header("Settings")
    source = st.radio("Knowledge source", ["SQuAD v1.1 validation corpus", "My own text / .txt file"])
    method = st.selectbox("Retriever", ["hybrid", "dense", "bm25", "tfidf"])
    k = st.slider("Passages given to the generator (k)", 1, 5, 3)
    weight = st.slider("Hybrid weight on BM25", 0.0, 1.0, 0.5, 0.05, disabled=method != "hybrid")
    use_rag = st.checkbox("Use retrieval (untick = closed-book)", True)
    gen_model = st.selectbox("Generator", ["google/flan-t5-base", "google/flan-t5-small", "google/flan-t5-large"])


@st.cache_resource(show_spinner="Loading generator ...")
def load_generator(name):
    return rc.FlanT5Generator(name)


@st.cache_resource(show_spinner="Indexing the knowledge source ...")
def build_index(passages_tuple, method):
    P = list(passages_tuple)
    if method == "tfidf": return rc.TfidfRetriever(P)
    if method == "bm25": return rc.BM25Retriever(P)
    dense = rc.DenseRetriever(P)
    return dense if method == "dense" else rc.HybridRetriever(rc.BM25Retriever(P), dense)


if source.startswith("SQuAD"):
    @st.cache_data(show_spinner="Loading SQuAD ...")
    def squad_passages():
        return tuple(rc.normalize_text(p) for p in rc.load_squad(n_questions=0)[0])
    passages = squad_passages()
else:
    up = st.file_uploader("Upload a .txt file", type=["txt"])
    txt = up.read().decode("utf-8", errors="ignore") if up else st.text_area("...or paste text here", height=200)
    passages = tuple(rc.chunk_text(txt)) if txt else ()

question = st.text_input("Ask a question", placeholder="e.g. Which river flows through the city of Warsaw?")
if st.button("Answer", type="primary") and question:
    if use_rag and not passages:
        st.warning("Please provide a knowledge source first."); st.stop()
    gen = load_generator(gen_model)
    ctx, scores = [], []
    if use_rag:
        ret = build_index(passages, method)
        if method == "hybrid": ret.weight = weight
        idx, sc = ret.search([question], k)
        ctx, scores = [passages[i] for i in idx[0]], sc[0]
    answer = gen.generate([question], [ctx])[0]
    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader("Answer")
        st.success(answer or "(empty)")
        if ctx:
            g = rc.groundedness(answer, "\n".join(ctx))
            if rc.is_abstention(answer): st.info("The model abstained: the evidence does not contain the answer.")
            elif g >= 1.0: st.success(f"✅ Grounded: every content word of the answer appears in the retrieved evidence ({g:.0%}).")
            else: st.error(f"⚠️ Possible hallucination: only {g:.0%} of the answer's content words appear in the evidence.")
        else:
            st.warning("Closed-book mode: no evidence available to verify this answer.")
    with c2:
        st.subheader("Retrieved evidence")
        for i, (p, s) in enumerate(zip(ctx, scores), 1):
            with st.expander(f"[{i}] score = {s:.3f}", expanded=i == 1):
                st.write(p)
