import argparse
import json
from pathlib import Path
import numpy as np
from rag import RAG, ROOT

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=30)
    args=p.parse_args()
    pairs=json.loads((ROOT/"eval_set.json").read_text())
    negatives=json.loads((ROOT/"unanswerable.json").read_text())
    rag=RAG()
    results={}
    for version in (1,2,3):
        rows=[]
        for q,doc,expected in pairs[:args.limit]:
            r=rag.answer(q,version)
            rows.append({"question":q,"expected":expected,"hit":doc in r["sources"],
                         "quality":expected.casefold() in r["answer"].casefold(),**r})
        results[str(version)]={"hit_rate":float(np.mean([r["hit"] for r in rows])),
             "answer_keyword_rate":float(np.mean([r["quality"] for r in rows])),
             "p50_seconds":float(np.percentile([r["seconds"] for r in rows],50)),
             "p95_seconds":float(np.percentile([r["seconds"] for r in rows],95)),
             "api_cost_per_query_usd":0, "rows":rows}
        print("version",version,{k:v for k,v in results[str(version)].items() if k!="rows"},flush=True)
    neg=[{"question":q,**rag.answer(q)} for q in negatives]
    results["unanswerable"]={"decline_rate":sum("INSUFFICIENT EVIDENCE" in r["answer"] for r in neg)/len(neg),"rows":neg}
    times=[r["seconds"] for r in results["3"]["rows"]]
    results["cost_latency"]={"queries":len(times),"api_cost_usd":0,"p50_seconds":float(np.percentile(times,50)),
                            "p95_seconds":float(np.percentile(times,95)),"compute_seconds":sum(times)}
    (ROOT/"results.json").write_text(json.dumps(results,indent=2))
