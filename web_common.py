import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent

def serve(title, description, fields, predict, assets=None, job_status=None):
    assets = assets or {}
    config = json.dumps(fields).replace("<", "\\u003c")
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title><style>
body{font:16px system-ui;background:#101827;color:#e5e7eb;margin:0}main{max-width:800px;margin:36px auto;padding:20px}
h1{color:#7dd3fc}form,section{background:#1e293b;padding:20px;border-radius:12px;margin:16px 0}
label{display:block;margin:10px 0}input,select,button{font:inherit;padding:9px;border-radius:6px;border:1px solid #64748b}
input,select{width:100%;box-sizing:border-box;background:#0f172a;color:white}button{background:#38bdf8;color:#082f49;cursor:pointer;margin-top:12px}
pre{white-space:pre-wrap;overflow-wrap:anywhere}a{color:#7dd3fc}img{max-width:100%}
</style><main><h1>__TITLE__</h1><p>__DESC__</p><form id="form"><div id="fields"></div>
<button>Run model</button></form><section><h2>Result</h2><pre id="result">Submit the form to run the model.</pre></section>
<div id="assets"></div></main><script>
const fields=__CONFIG__; const form=document.querySelector('#form');
for(const f of fields){let label=document.createElement('label');label.textContent=f.label;
let el=document.createElement(f.options?'select':'input');el.name=f.name;
if(f.options){for(const v of f.options){let o=document.createElement('option');o.value=v;o.textContent=v;el.append(o)}}
else{el.type=f.type||'text';el.value=f.value??'';el.required=true;if(f.type==='number')el.step='any'}
label.append(el);document.querySelector('#fields').append(label)}
form.onsubmit=async e=>{e.preventDefault();let data=Object.fromEntries(new FormData(form));
let out=document.querySelector('#result');out.textContent='Running…';
try{let r=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
let result=await r.json();if(result.job_id){let id=result.job_id;
for(let i=0;i<180;i++){await new Promise(ok=>setTimeout(ok,2000));let s=await fetch('/api/jobs/'+id);result=await s.json();
if(result.status!=='running'){result=result.result??result;break}out.textContent='Generating… '+(i*2+2)+' seconds'}}
out.textContent=JSON.stringify(result,null,2)}catch(e){out.textContent=String(e)}};
fetch('/api/assets').then(r=>r.json()).then(a=>{for(const [name,url] of Object.entries(a)){let s=document.createElement('section');let l=document.createElement('a');l.href=url;l.textContent=name;s.append(l);if(name.startsWith('Sample image')){let im=document.createElement('img');im.src=url;im.style.width='110px';im.style.display='block';s.append(im)}document.querySelector('#assets').append(s)}})
</script></html>""".replace("__TITLE__", title).replace("__DESC__", description).replace("__CONFIG__", config)
    class Handler(BaseHTTPRequestHandler):
        def send(self, status, body, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            try: self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError): pass
        def js(self, status, data):
            self.send(status, json.dumps(data, allow_nan=False).encode(), "application/json")
        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/": return self.send(200, page.encode(), "text/html; charset=utf-8")
            if path == "/healthz": return self.js(200, {"status":"ok"})
            if job_status and path.startswith("/api/jobs/"):
                result=job_status(path.rsplit("/",1)[-1])
                return self.js(200,result) if result else self.js(404,{"error":"Unknown or expired job"})
            if path == "/api/assets": return self.js(200, {k:"/assets/"+str(i) for i,k in enumerate(assets)})
            for i, file in enumerate(assets.values()):
                if path == "/assets/"+str(i):
                    p = ROOT / file
                    if p.is_file():
                        return self.send(200, p.read_bytes(), "image/png" if p.suffix==".png" else "text/plain; charset=utf-8")
            self.js(404, {"error":"Not found"})
        def do_POST(self):
            if urlsplit(self.path).path != "/api/predict": return self.js(404, {"error":"Not found"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 8192: raise ValueError("Invalid request size")
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict): raise ValueError("Expected a JSON object")
                result = predict(data)
                self.js(202 if "job_id" in result else 200, result)
            except (ValueError, KeyError, TypeError, OverflowError) as e:
                self.js(400, {"error":str(e)})
    ThreadingHTTPServer(("0.0.0.0", int(os.getenv("PORT", "8000"))), Handler).serve_forever()
