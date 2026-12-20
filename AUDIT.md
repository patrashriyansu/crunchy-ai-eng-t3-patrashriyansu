# Requirement review

| Requirement | Status | Evidence |
|---|---|---|
| 100+ documents, chunking and vector retrieval | Done | corpus.json, rag.py |
| Local embedding and language models | Done | rag.py, requirements.txt |
| Three prompts and 30 answerable evaluation questions | Done | evaluate.py, results.json |
| Ten unanswerable questions | Done for test set | unanswerable.json, results.json, EVAL.md |
| Cost and latency | Done | EVAL.md, results.json |
| Public demo | Live with limitation | web_demo.py serves TF-IDF excerpts. The full MiniLM/SmolLM2 pipeline runs locally. |

Status reflects the recorded evidence. See README.md for execution instructions.

Public demo at last verification: https://crunchy-ai-eng-t3-patrashriyansu.onrender.com
