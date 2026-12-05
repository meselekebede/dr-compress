"""Demo UI: semantic search on the CPU with the models of the study, side by side.

    python demo/app.py --runs-root <runs_root>/seed42 --docs demo/sample_docs.jsonl           # every finished run is offered
    python demo/app.py --model C1=<run>/final --model C4=<run2>/final --docs my_docs.txt --threads 1 --port 8000

Open http://127.0.0.1:8000. Pick one or more models, type a query, and compare what each returns, how long the query encoding and
search take on this computer, and how large each model is. Documents are encoded once per model (the first search with a model builds
its index and caches the embeddings beside the documents), so the first search with a large model takes longer.

This is an illustration of the deployment scenario, not an evaluation: the thesis results come from the controlled experiments on MS MARCO.
Only the Python standard library is used for the web part (no extra installs); the models need torch and transformers.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Efficient dense retrieval demo</title>
<style>
:root{--bg:#fafaf8;--fg:#1d1d1b;--mut:#6b6b66;--line:#dcdcd5;--acc:#1f5f8b;--card:#fff}
@media (prefers-color-scheme:dark){:root{--bg:#171716;--fg:#ececea;--mut:#a0a09a;--line:#383835;--acc:#6db3e0;--card:#1f1f1d}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,Segoe UI,sans-serif}
main{max-width:1180px;margin:0 auto;padding:24px 18px 60px}h1{font-size:20px;margin:0 0 4px}p.sub{color:var(--mut);margin:0 0 18px}
form{display:flex;gap:8px;margin-bottom:12px}input[type=text]{flex:1;padding:10px 12px;font-size:16px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--fg)}
button{padding:10px 18px;font-size:15px;border:0;border-radius:8px;background:var(--acc);color:#fff;cursor:pointer}button:disabled{opacity:.5}
.models{display:flex;flex-wrap:wrap;gap:8px 16px;margin-bottom:14px;font-size:14px}.models label{display:flex;align-items:center;gap:6px}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:14px}
.col{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}.col h2{font-size:15px;margin:0 0 2px}
.meta{color:var(--mut);font-size:12.5px;margin-bottom:8px}.bar{height:6px;border-radius:3px;background:var(--line);margin:2px 0 8px}.bar i{display:block;height:100%;border-radius:3px;background:var(--acc)}
.hit{padding:7px 0;border-top:1px solid var(--line)}.hit b{font-weight:600}.hit .s{color:var(--mut);font-size:12px}.hit p{margin:2px 0 0;font-size:14px}
.err{color:#b3261e}.note{margin-top:22px;color:var(--mut);font-size:12.5px}
</style></head><body><main>
<h1>Semantic search on a CPU</h1>
<p class="sub">Compare the original and compressed retrieval models on the same documents. Timings are for this computer.</p>
<form id="f"><input id="q" type="text" placeholder="Ask something, e.g. what makes a model smaller and faster?" autofocus><button id="go">Search</button></form>
<div class="models" id="models"></div><div class="cols" id="out"></div>
<p class="note" id="note"></p>
<script>
const $=s=>document.querySelector(s);let MODELS=[];
function esc(t){return t.replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
async function init(){const r=await (await fetch('/api/models')).json();MODELS=r.models;$('#note').textContent=r.docs+' documents. '+r.threads+' CPU thread(s). Illustration only; the thesis results come from the controlled MS MARCO experiments.';
 $('#models').innerHTML=MODELS.map((m,i)=>`<label><input type="checkbox" value="${esc(m.name)}" ${i<2?'checked':''}> ${esc(m.name)}</label>`).join('')}
$('#f').onsubmit=async e=>{e.preventDefault();const q=$('#q').value.trim();if(!q)return;
 const names=[...document.querySelectorAll('#models input:checked')].map(x=>x.value);if(!names.length)return;
 $('#go').disabled=true;$('#out').innerHTML='<p class="meta">Searching (the first search with a model builds its index)...</p>';
 try{const r=await (await fetch('/api/search',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({query:q,k:5,models:names})})).json();
  $('#out').innerHTML=r.results.map(m=>m.error?`<div class="col"><h2>${esc(m.model)}</h2><p class="err">${esc(m.error)}</p></div>`:
   `<div class="col"><h2>${esc(m.model)}</h2><div class="meta">${m.info.n_layers} layers · ${(m.info.params_total/1e6).toFixed(1)} M parameters · ${m.info.size_mb.toFixed(0)} MB · query ${m.encode_ms.toFixed(1)} ms + search ${m.search_ms.toFixed(2)} ms${m.info.index_build_s?` · index built in ${m.info.index_build_s.toFixed(1)} s`:''}</div>`+
   m.hits.map(h=>`<div class="hit"><b>${esc(h.title||('#'+h.id))}</b> <span class="s">${h.score.toFixed(3)}</span><div class="bar"><i style="width:${Math.max(2,Math.min(100,h.score*100))}%"></i></div><p>${esc(h.text)}</p></div>`).join('')+`</div>`).join('')}
 catch(err){$('#out').innerHTML='<p class="err">'+esc(String(err))+'</p>'}$('#go').disabled=false};
init();
</script></main></body></html>"""


class Registry:
    def __init__(self, specs: dict[str, Path], docs: list[dict], cache_dir: Path, threads: int, batch_size: int):
        self.specs, self.docs, self.cache, self.threads, self.batch = specs, docs, cache_dir, threads, batch_size
        self.loaded: dict = {}
        self.lock = threading.Lock()

    def names(self) -> list[str]:
        return list(self.specs)

    def get(self, name: str):
        from dr_compress.search_index import load_search_model
        with self.lock:                                   # one model is built at a time; searches after that run in parallel
            if name not in self.loaded:
                self.loaded[name] = load_search_model(name, self.specs[name], self.docs, self.cache, self.batch, self.threads)
            return self.loaded[name]

    def describe(self) -> list[dict]:
        out = []
        for n, p in self.specs.items():
            d = dict(name=n, path=str(p))
            s = (p.parent if p.name == "final" else p) / "run_summary.json"
            if s.exists():
                j = json.loads(s.read_text(encoding="utf-8"))
                d.update(task=j.get("task"), level=j.get("level"), params_total=j.get("params_total"))
            out.append(d)
        return out


def discover(runs_root: Path) -> dict[str, Path]:
    """Finished runs below runs_root, named like 'C4 bert>distilbert L1'."""
    specs = {}
    for sp in sorted(runs_root.rglob("run_summary.json")):
        if "_smoke" in sp.parts or not (sp.parent / "final" / "prune_spec.json").exists():
            continue
        s = json.loads(sp.read_text(encoding="utf-8"))
        who = (f"{s['teacher']}>{s['student']}" if s.get("teacher") and s.get("student") else s.get("model") or s.get("student") or "")
        name = " ".join(x for x in (s["task"], who, s.get("level")) if x)
        specs[name] = sp.parent / "final"
    return specs


def make_handler(reg: Registry):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):                        # quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif self.path == "/api/models":
                self._send(200, json.dumps(dict(models=reg.describe(), docs=len(reg.docs), threads=reg.threads)).encode(), "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/search":
                return self._send(404, b"not found", "text/plain")
            try:
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n) or b"{}")
                q, k = str(req["query"])[:500], max(1, min(int(req.get("k", 5)), 20))
                results = []
                for name in req.get("models", []):
                    if name not in reg.specs:
                        results.append(dict(model=name, error="unknown model"))
                        continue
                    try:
                        sm = reg.get(name)
                        r = sm.search(q, k)
                        r["info"] = sm.info
                        results.append(r)
                    except Exception as e:  # noqa: BLE001
                        results.append(dict(model=name, error=f"{type(e).__name__}: {e}"))
                self._send(200, json.dumps(dict(results=results)).encode(), "application/json")
            except Exception as e:  # noqa: BLE001
                self._send(400, json.dumps(dict(error=str(e))).encode(), "application/json")
    return H


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", help="offer every finished run below this folder")
    ap.add_argument("--model", action="append", default=[], help="NAME=DIR (a run's final/ directory); may be repeated")
    ap.add_argument("--docs", default=str(Path(__file__).with_name("sample_docs.jsonl")), help=".jsonl (title, text) or .txt (one document per line)")
    ap.add_argument("--cache-dir", default=str(Path(__file__).with_name(".cache")))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)

    from dr_compress.search_index import read_documents
    specs = discover(Path(a.runs_root)) if a.runs_root else {}
    for s in a.model:
        n, _, d = s.partition("=")
        specs[n] = Path(d)
    if not specs:
        ap.error("no models: give --runs-root with finished runs, or --model NAME=DIR")
    docs = read_documents(a.docs)
    import torch
    torch.set_num_threads(a.threads)
    reg = Registry(specs, docs, Path(a.cache_dir), a.threads, a.batch_size)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(reg))
    print(f"{len(specs)} model(s), {len(docs)} documents, {a.threads} thread(s): http://{a.host}:{srv.server_address[1]}  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
