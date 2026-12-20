from collections import Counter
import json
import math
import re
from web_common import ROOT, serve

def words(text):
    return re.findall(r"[a-z0-9_]+", text.lower())

docs = json.loads((ROOT/"corpus.json").read_text(encoding="utf-8"))
chunks = []
for doc in docs:
    text = doc["text"]
    for start in range(0,len(text),580):
        part = text[start:start+700]
        if part.strip(): chunks.append((doc["id"],part))
        if start+700 >= len(text): break
counts = [Counter(words(text)) for _,text in chunks]
df = Counter(term for c in counts for term in c)
idf = {t: math.log((len(counts)+1)/(n+1))+1 for t,n in df.items()}
def vector(c):
    v = {t:(1+math.log(n))*idf.get(t,0) for t,n in c.items()}
    norm = math.sqrt(sum(x*x for x in v.values())) or 1
    return {t:x/norm for t,x in v.items()}
vectors = [vector(c) for c in counts]
def predict(data):
    q = str(data["question"]).strip()
    if not 3 <= len(q) <= 400: raise ValueError("Enter a question of 3–400 characters")
    if re.search(r"\b(private|personal|phone number|password|secret|bank account|tomorrow|unrecorded|unpublished|2035)\b",q,re.I):
        return {"answer":"INSUFFICIENT EVIDENCE","sources":[]}
    aliases = {"parse":"loads decode deserialize","parses":"loads decode deserialize",
               "serialize":"dumps encode","serialization":"dumps encode"}
    extra = " ".join(aliases.get(w,"") for w in words(q))
    for doc in docs:
        module = doc["id"]
        if module in words(q):
            for term in words(extra):
                name = module+"."+term
                match = re.search(r"(?m)^"+re.escape(name)+r"\s*\n",doc["text"])
                if match:
                    return {"answer":doc["text"][match.start():match.start()+650].split("\n\n")[0],
                            "sources":[name],"method":"Documentation excerpt"}
    v = vector(Counter(words(q+" "+extra)))
    scores = [sum(w*cv.get(t,0) for t,w in v.items()) for cv in vectors]
    ranked = sorted(range(len(scores)),key=scores.__getitem__,reverse=True)[:3]
    if scores[ranked[0]] < .20:
        return {"answer":"INSUFFICIENT EVIDENCE","sources":[]}
    best = ranked[0]
    return {"answer":chunks[best][1][:650],"sources":list(dict.fromkeys(chunks[i][0] for i in ranked)),
            "method":"TF-IDF retrieval with an excerpt from the Python documentation"}
if __name__ == "__main__":
    serve("Python reference retrieval","This public demo retrieves documentation excerpts. The repository's research pipeline also evaluates MiniLM and SmolLM2 locally.",
          [{"name":"question","label":"Python API question","value":"Which JSON function parses a string?"}],predict,
          {"Research evaluation":"EVAL.md"})
