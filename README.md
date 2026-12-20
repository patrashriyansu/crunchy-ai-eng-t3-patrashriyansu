# T3 · Python reference RAG

Variant digit: 6. This application answers questions using public Python standard-library API docstrings. The included corpus contains 123 module documents generated from Python 3.14. The Python documentation is distributed under the PSF license. Rebuild with `python build_corpus.py` if desired.

Install `requirements.txt` in a virtual environment. Run `python rag.py "Which JSON function parses a string?"`. The first run downloads the public MiniLM embedding model and SmolLM2-135M-Instruct. Set `EMBED_MODEL` and `LANG_MODEL` to local model directories for offline use. Run `python evaluate.py` for the full evaluation.

Chunks use 700 characters with 120-character overlap to retain API descriptions near boundaries. FAISS searches normalized embeddings by inner product. The evaluation tests three prompt versions against the same questions and reports document hit rate, keyword-based answer quality, refusal rate, latency and local API cost. Keyword matching can miss paraphrases and can count a wrong answer that happens to mention the expected name.

The local model is small and may hallucinate. The refusal filter is a limited heuristic. See EVAL.md for measured results and limitations.

## Public demo

The public demo uses MiniLM vector retrieval and quantized SmolLM2 generation through ONNX Runtime. The first start downloads public model files and verifies their SHA-256 checksums. The included vectors were created by the local MiniLM experiment. The query encoder uses a quantized model, so rankings may differ slightly from the local experiment. The deployment runs one generation at a time to limit memory use.

Select a prompt version to compare the three instructions. A recognized API lookup can return a documentation excerpt when the generated answer omits its name. The small generator can still make mistakes. Set `WEB_MODEL_DIR` to reuse a model cache.

POST a JSON question and optional `prompt` number to `/api/predict`. For a generation job, poll `/api/jobs/<job_id>` until its status is `complete`. The browser does this automatically. One generation runs at a time, and completed results expire after ten minutes.

Install `requirements-web.txt` and run `python web_demo.py`. Open port 8000 or the port set by `PORT`.

## Deployment

[Open the public demo](https://crunchy-ai-eng-t3-patrashriyansu.onrender.com)
