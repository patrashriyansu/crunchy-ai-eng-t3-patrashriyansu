"""Download public, quantized inference models into the local cache."""
from pathlib import Path
import hashlib
import os
import time
import urllib.request

MODEL_DIR = Path(os.getenv("WEB_MODEL_DIR", str(Path(__file__).resolve().parent/"web-models")))
FILES = {
    "encoder.onnx": "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/onnx/model_quint8_avx2.onnx?download=true",
    "tokenizer.json": "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/tokenizer.json?download=true",
    "generator.onnx": "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/onnx/model_quantized.onnx?download=true",
    "generator-tokenizer.json": "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/tokenizer.json?download=true",
}
SHA256 = {
    "encoder.onnx": "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "generator.onnx": "ecc1a19eece6494e2963cf74f78ace35916e8d0b803168ddd41db00979f18e39",
    "generator-tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
}
def digest(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def ensure_models():
    MODEL_DIR.mkdir(parents=True,exist_ok=True)
    for name,url in FILES.items():
        dest=MODEL_DIR/name
        if dest.exists() and digest(dest)==SHA256[name]: continue
        for attempt in range(3):
            try:
                part=dest.with_suffix(dest.suffix+".part")
                req=urllib.request.Request(url,headers={"User-Agent":"Python-reference-RAG/1.0"})
                with urllib.request.urlopen(req,timeout=90) as src, part.open("wb") as out:
                    while block:=src.read(1024*1024): out.write(block)
                if SHA256[name] and digest(part)!=SHA256[name]: raise ValueError("Model checksum mismatch")
                part.replace(dest)
                break
            except Exception:
                if attempt==2: raise
                time.sleep(2**attempt)
    return MODEL_DIR

if __name__ == "__main__":
    directory=ensure_models()
    for p in sorted(directory.iterdir()):
        if p.is_file(): print(p.name,p.stat().st_size,hashlib.file_digest(p.open("rb"),"sha256").hexdigest())
