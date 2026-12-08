# RAG Question Answering – NLP Assignment 02 (SZABIST-ISB, MS DS&CS)

Research question: *Does hybrid (sparse + dense) retrieval reduce hallucination and improve factual accuracy of a
small RAG system compared with single-retriever RAG and closed-book generation?*

## Files
| File | Purpose |
|---|---|
| `rag_core.py` | preprocessing, TF-IDF / BM25 / Dense / Hybrid-RRF retrievers, Flan-T5 generator, metrics |
| `run_experiments.py` | full experiment: tuning on dev, evaluation on test, figures, LaTeX tables, error analysis |
| `app.py` | Streamlit demo application (Task 4) |
| `tests/` | offline unit tests + synthetic smoke data |

## Run (Google Colab T4 or any machine with Python 3.10+)
```bash
pip install -r requirements.txt
python tests/make_smoke_data.py && python tests/test_core.py   # offline sanity tests
python run_experiments.py --n_questions 1000 --k 3   # ~10-15 min on a T4 GPU
streamlit run app.py                           # demo app  (screenshot it for the report)
```
Outputs go to `results/`: `results.json`, `table_*.tex`, `fig_*.png`, `predictions_all.csv`, `error_samples.csv`.
Copy `table_*.tex` and `fig_*.png` next to `report/main.tex` and compile — the report picks them up automatically.

Colab hint: `!streamlit run app.py & npx localtunnel --port 8501` (or run locally for screenshots).
CPU-only: add `--n_questions 300` and `--gen_model google/flan-t5-small`.
