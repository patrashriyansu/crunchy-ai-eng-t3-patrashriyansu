# Requirement review

| Requirement | Status | Evidence |
|---|---|---|
| 100+ documents, chunking and vector retrieval | Done | corpus.json, rag.py |
| Local embedding and language models | Done | rag.py, requirements.txt |
| Three prompts and 30 answerable evaluation questions | Done | evaluate.py, results.json |
| Ten unanswerable questions | Done for test set | unanswerable.json, results.json, EVAL.md |
| Cost and latency | Done | EVAL.md, results.json |
| Public demo | Implemented | web_demo.py runs quantized MiniLM retrieval and SmolLM2 generation. It can return a verified documentation excerpt when the generated answer omits a recognized API name. |

Status reflects the recorded evidence. See README.md for execution instructions.

Public demo at last verification: https://crunchy-ai-eng-t3-patrashriyansu.onrender.com
