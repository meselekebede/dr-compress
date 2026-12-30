"""Demo UI: semantic search on the CPU with the models of the study, side by side.

    python demo/app.py --runs-root <runs_root>/seed42 --docs demo/sample_docs.jsonl           # every finished run is offered
    python demo/app.py --model C1=<run>/final --model C4=<run2>/final --docs my_docs.txt --threads 1 --port 8000

Open http://127.0.0.1:8000. Pick one or more models, type a query, and compare what each returns, how long the query encoding and
search take on this computer, and how large each model is. Documents are encoded once per model (the first search with a model builds
its index and caches the embeddings beside the documents, or press "Prepare models" to do that beforehand).

What the page shows:
  * a comparison table: layers, parameters, size on disk, query-encoding time, search time, total, the speed relative to a reference
    model you choose, and how much its ranking agrees with the reference ranking;
  * the top documents of every model, marked when the reference model also returns them.
Agreement with a reference says how similar two rankings are, not which one is more relevant. Timing is the median of the number of
repeats you choose (one warm-up run is discarded when there are several); it is a property of this computer and this thread count.

This is an illustration of the deployment scenario, not an evaluation: the thesis results come from the controlled experiments on MS MARCO.
Only the Python standard library is used for the web part (no extra installs); the models need torch and transformers.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

NAMES = {"bert": "BERT-base", "roberta": "RoBERTa-base", "distilbert": "DistilBERT", "minilm": "MiniLM-L6"}
SAMPLE_EXAMPLES = ["what is the capital of ethiopia", "how long does it take to boil an egg", "symptoms of vitamin d deficiency"]
MAX_REPEATS = 30

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Efficient dense retrieval demo</title>
<style>
:root{--bg:#f7f7f4;--fg:#1d1d1b;--mut:#66665f;--line:#dcdcd4;--acc:#1f5f8b;--acc2:#e8f1f7;--card:#fff;--good:#1d7a46;--warn:#9a5b00;--bad:#b3261e}
@media (prefers-color-scheme:dark){:root{--bg:#151514;--fg:#ececea;--mut:#a3a39c;--line:#383835;--acc:#6db3e0;--acc2:#1c2a35;--card:#1d1d1b;--good:#5ec78b;--warn:#e0a84a;--bad:#f2867e}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,"Segoe UI",sans-serif}
main{max-width:1200px;margin:0 auto;padding:26px 18px 60px}h1{font-size:22px;margin:0 0 4px}p.sub{color:var(--mut);margin:0 0 18px;max-width:75ch}
:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
form#f{display:flex;gap:8px;margin-bottom:8px}input[type=text]{flex:1;min-width:0;padding:11px 13px;font-size:16px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--fg)}
button{padding:10px 18px;font-size:15px;border:0;border-radius:8px;background:var(--acc);color:#fff;cursor:pointer;font-weight:600}
@media (prefers-color-scheme:dark){button{color:#10202b}}
button.ghost{background:transparent;color:var(--acc);border:1px solid var(--line);font-weight:500;padding:7px 12px;font-size:13.5px}button:disabled{opacity:.5;cursor:default}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:16px;align-items:center;font-size:13px;color:var(--mut)}
.chip{background:var(--card);border:1px solid var(--line);color:var(--fg);padding:4px 10px;border-radius:99px;cursor:pointer;font-weight:400;font-size:13px}
.panel{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin-bottom:14px}
fieldset{border:0;margin:0 0 8px;padding:0}legend{font-size:12px;text-transform:uppercase;letter-spacing:.05em;color:var(--mut);padding:0;margin-bottom:5px}
.pills{display:flex;flex-wrap:wrap;gap:6px}.pill{display:block;cursor:pointer}.pill input{position:absolute;opacity:0;pointer-events:none}
.pill span{display:block;border:1px solid var(--line);border-radius:8px;padding:5px 10px;font-size:13.5px;line-height:1.3;background:var(--bg)}
.pill small{display:block;color:var(--mut);font-size:11.5px}.pill input:checked+span{border-color:var(--acc);background:var(--acc2)}
.pill input:focus-visible+span{outline:2px solid var(--acc);outline-offset:2px}.pill.loaded span small::after{content:" · ready";color:var(--good)}
.opts{display:flex;flex-wrap:wrap;gap:10px 22px;align-items:center;margin-top:6px;font-size:13.5px;color:var(--mut)}
.opts label{display:flex;align-items:center;gap:6px}select{padding:5px 8px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg);font-size:13.5px}
#status{min-height:22px;color:var(--mut);font-size:13.5px;margin:2px 0 10px}
.tablewrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13.5px}th,td{padding:7px 10px;text-align:right;border-top:1px solid var(--line);white-space:nowrap}
th:first-child,td:first-child{text-align:left;white-space:normal;min-width:190px}th{font-size:12px;color:var(--mut);font-weight:600;border-top:0}
td .bar{display:block;height:4px;border-radius:2px;background:var(--acc);margin-top:3px;min-width:2px}.ref{color:var(--mut)}.good{color:var(--good)}.warn{color:var(--warn)}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:14px}
.col h2{font-size:15px;margin:0 0 1px}.meta{color:var(--mut);font-size:12.5px;margin-bottom:6px}
.hit{padding:8px 0;border-top:1px solid var(--line)}.hit b{font-weight:600}.hit .s{color:var(--mut);font-size:12px;font-variant-numeric:tabular-nums}
.hit p{margin:2px 0 0;font-size:14px}.tag{display:inline-block;font-size:11px;padding:0 6px;border-radius:99px;border:1px solid var(--line);margin-left:4px;color:var(--mut)}
.tag.in{color:var(--good);border-color:var(--good)}.tag.out{color:var(--warn);border-color:var(--warn)}
.err{color:var(--bad)}.note{margin-top:20px;color:var(--mut);font-size:12.5px;max-width:90ch}.skel{color:var(--mut);font-size:13.5px}
h3{font-size:13px;color:var(--mut);margin:16px 0 6px;text-transform:uppercase;letter-spacing:.05em;font-weight:600}
</style></head><body><main>
<h1>Semantic search on a CPU</h1>
<p class="sub">Compare the original and compressed retrieval models on the same documents, on this computer. See what each one returns and what it costs to run.</p>
<form id="f"><input id="q" type="text" aria-label="Your question" placeholder="Ask something, e.g. what makes a model smaller and faster?" autocomplete="off" autofocus><button id="go">Search</button></form>
<div class="chips" id="examples"></div>
<div class="panel">
 <div id="models"></div>
 <div class="opts">
  <label>Reference model <select id="ref" aria-label="Reference model"></select></label>
  <label>Timing <select id="rep" aria-label="Timing repeats"><option value="1">single run</option><option value="10" selected>median of 10</option><option value="30">median of 30</option></select></label>
  <label>Results <select id="k" aria-label="Results per model"><option>3</option><option selected>5</option><option>10</option></select></label>
  <button type="button" class="ghost" id="prep">Prepare models</button>
 </div>
</div>
<div id="status" role="status" aria-live="polite"></div>
<div id="summary"></div><div class="cols" id="out"></div>
<p class="note" id="note"></p>
<script>
const $=s=>document.querySelector(s);let ST={models:[],loaded:new Set()},RES={},NAMES=[];
const esc=t=>String(t==null?'':t).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const fmt=x=>x>=10?x.toFixed(1):x.toFixed(2);
async function post(u,b){const r=await fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)});const j=await r.json();if(!r.ok||j.error&&!j.results)throw new Error(j.error||r.statusText);return j}
function checked(){return [...document.querySelectorAll('#models input:checked')].map(x=>x.value)}
function syncRef(){const c=checked(),cur=$('#ref').value;$('#ref').innerHTML=c.map(n=>`<option value="${esc(n)}">${esc(label(n))}</option>`).join('');if(c.includes(cur))$('#ref').value=cur}
const label=n=>(ST.models.find(m=>m.name===n)||{}).label||n;
function mark(){document.querySelectorAll('#models .pill').forEach(p=>p.classList.toggle('loaded',ST.loaded.has(p.dataset.name)))}
function pick(ms){const c1=ms.find(m=>m.task==='C1');if(c1){const c3=ms.find(m=>m.task==='C3'&&m.student===c1.student);return c3?[c1.name,c3.name]:[c1.name]}return ms.slice(0,2).map(m=>m.name)}
async function init(){const r=await (await fetch('/api/models')).json();ST.models=r.models;ST.loaded=new Set(r.models.filter(m=>m.loaded).map(m=>m.name));
 const def=new Set(pick(r.models)),groups={};r.models.forEach(m=>(groups[m.group]=groups[m.group]||[]).push(m));
 $('#models').innerHTML=Object.entries(groups).map(([g,ms])=>`<fieldset><legend>${esc(g)}</legend><div class="pills">`+ms.map(m=>
  `<label class="pill" data-name="${esc(m.name)}" title="${esc(m.name)}"><input type="checkbox" value="${esc(m.name)}" ${def.has(m.name)?'checked':''}><span>${esc(m.label)}<small>${m.n_layers?m.n_layers+' layers · ':''}${m.params_total?(m.params_total/1e6).toFixed(1)+' M parameters':''}</small></span></label>`).join('')+`</div></fieldset>`).join('');
 document.querySelectorAll('#models input').forEach(i=>i.onchange=syncRef);syncRef();mark();
 $('#examples').innerHTML=r.examples.length?'Try: '+r.examples.map(e=>`<button type="button" class="chip">${esc(e)}</button>`).join(''):'';
 document.querySelectorAll('.chip').forEach(b=>b.onclick=()=>{$('#q').value=b.textContent;$('#f').requestSubmit()});
 $('#note').textContent=r.docs+' documents · '+r.threads+' CPU thread(s) · '+r.platform+'. Illustration only: the thesis results come from the controlled MS MARCO experiments. '+
  'Agreement with the reference ranking shows how similar two rankings are, not which is more relevant. On a collection this small, search time is negligible next to query encoding; search over millions of passages is measured separately in the experiments.'}
function render(){const names=NAMES,ref=RES[$('#ref').value]&&RES[$('#ref').value].hits?RES[$('#ref').value]:null;
 const done=names.map(n=>RES[n]).filter(r=>r&&!r.error);const maxT=Math.max(1,...done.map(r=>r.total_ms));
 const rid=ref?new Set(ref.hits.map(h=>h.id)):null;
 let rows=names.map(n=>{const r=RES[n];if(!r)return `<tr><td>${esc(label(n))}</td><td colspan="9" class="ref">waiting…</td></tr>`;
  if(r.error)return `<tr><td>${esc(label(n))}</td><td colspan="9" class="err">${esc(r.error)}</td></tr>`;
  const i=r.info,isRef=ref&&r===ref;let sp='',top1='',ov='';
  if(ref){if(isRef){sp='<span class="ref">reference</span>';top1=ov=sp}else{const x=ref.total_ms/r.total_ms;sp=`<span class="${x>=1.05?'good':x<=.95?'warn':''}">${x.toFixed(2)}×</span>`;
   top1=r.hits[0].id===ref.hits[0].id?'<span class="good">same</span>':'different';ov=r.hits.filter(h=>rid.has(h.id)).length+' of '+r.hits.length}}
  return `<tr><td>${esc(label(n))}</td><td>${i.n_layers}</td><td>${(i.params_total/1e6).toFixed(1)} M</td><td>${i.size_mb.toFixed(0)} MB</td><td>${fmt(r.encode_ms)} ms</td><td>${fmt(r.search_ms)} ms</td>`+
  `<td><b>${fmt(r.total_ms)} ms</b><span class="bar" style="width:${Math.max(2,100*r.total_ms/maxT)}%"></span></td><td>${sp}</td><td>${top1}</td><td>${ov}</td></tr>`}).join('');
 $('#summary').innerHTML=`<h3>Comparison</h3><div class="panel tablewrap"><table><thead><tr><th>Model</th><th>Layers</th><th>Parameters</th><th>Size</th><th>Query encoding</th><th>Search</th><th>Total</th><th>Speed vs reference</th><th>Top result</th><th>Top-${ref?ref.hits.length:'k'} overlap</th></tr></thead><tbody>${rows}</tbody></table></div>`;
 $('#out').innerHTML=names.map(n=>{const r=RES[n];if(!r)return `<div class="panel col"><h2>${esc(label(n))}</h2><p class="skel">Loading the model and building its index (first use only)…</p></div>`;
  if(r.error)return `<div class="panel col"><h2>${esc(label(n))}</h2><p class="err">${esc(r.error)}</p></div>`;
  const isRef=ref&&r===ref,i=r.info;
  return `<div class="panel col"><h2>${esc(label(n))}</h2><div class="meta">${esc(n)}${i.index_build_s?' · index built in '+i.index_build_s.toFixed(1)+' s':''}</div>`+r.hits.map(h=>
   `<div class="hit"><b>${esc(h.title||('#'+h.id))}</b> <span class="s" title="cosine similarity">${h.score.toFixed(3)}</span>${rid&&!isRef?(rid.has(h.id)?'<span class="tag in">also in reference</span>':'<span class="tag out">not in reference</span>'):''}<p>${esc(h.text)}</p></div>`).join('')+`</div>`}).join('')}
$('#ref').onchange=render;
$('#f').onsubmit=async e=>{e.preventDefault();const q=$('#q').value.trim(),names=checked();if(!q||!names.length){$('#status').textContent=names.length?'':'Select at least one model.';return}
 NAMES=names;RES={};$('#go').disabled=$('#prep').disabled=true;render();$('#status').textContent='Searching…';
 for(const n of names){try{const j=await post('/api/search',{query:q,k:+$('#k').value,repeats:+$('#rep').value,models:[n]});RES[n]=j.results[0];if(!RES[n].error)ST.loaded.add(n)}catch(err){RES[n]={model:n,error:String(err)}}render();mark()}
 const rp=+$('#rep').value;$('#status').textContent='Done. Timings are '+(rp>1?'the median of '+rp+' runs':'a single run, which is noisy; use a median for comparisons')+'.';$('#go').disabled=$('#prep').disabled=false};
$('#prep').onclick=async()=>{const names=checked();if(!names.length)return;$('#go').disabled=$('#prep').disabled=true;
 for(const n of names){$('#status').textContent='Preparing '+label(n)+' (loading the model, encoding the documents)…';try{await post('/api/load',{models:[n]});ST.loaded.add(n);mark()}catch(err){$('#status').textContent='Could not prepare '+label(n)+': '+err;$('#go').disabled=$('#prep').disabled=false;return}}
 $('#status').textContent='Models ready. The next search will not include index construction.';$('#go').disabled=$('#prep').disabled=false};
init();
</script></main></body></html>"""


def describe_run(s: dict) -> dict:
    """Plain-language label and group of a finished run, from its run_summary.json."""
    task, level = s.get("task"), s.get("level")
    n_layers = (s.get("structure") or {}).get("n_layers")
    skey = s.get("student") or (s.get("model") if task == "C1" else None)        # a baseline student run stores its name as "model"
    student = NAMES.get(skey, skey)
    teacher = NAMES.get(s.get("teacher"), s.get("teacher"))
    model = NAMES.get(s.get("model"), s.get("model"))
    pruned = f"pruned to {n_layers} layers" if n_layers else "pruned"
    if task == "C0":
        label, group = f"{model} (teacher)", "Teachers"
    elif task == "C1":
        label, group = f"{student} baseline", student
    elif task == "C2":
        label, group = f"{student} distilled from {teacher}", student
    elif task == "C3":
        label, group = f"{student} {pruned}", student
    elif task == "C4":
        label, group = f"{student} distilled from {teacher}, then {pruned}", student
    elif task == "C5":
        label, group = f"{student} {pruned}, then distilled from {teacher}", student
    else:
        label, group = None, None
    return dict(label=label, group=group, task=task, level=level, student=skey, n_layers=n_layers,
                params_total=s.get("params_total"))


def timed_search(sm, query: str, k: int, repeats: int = 1) -> dict:
    """One search, or the median timing of `repeats` searches after one discarded warm-up run (the hits come from the first run)."""
    repeats = max(1, min(int(repeats), MAX_REPEATS))
    first = sm.search(query, k)
    first["repeats"] = 1
    if repeats == 1:
        return first
    runs = [sm.search(query, k) for _ in range(repeats)]          # the call above is the warm-up and is not counted
    for key in ("encode_ms", "search_ms", "total_ms"):
        first[key] = statistics.median(r[key] for r in runs)
    first["encode_ms_min"] = min(r["encode_ms"] for r in runs)
    first["encode_ms_max"] = max(r["encode_ms"] for r in runs)
    first["repeats"] = repeats
    return first


class Registry:
    def __init__(self, specs: dict[str, Path], docs: list[dict], cache_dir: Path, threads: int, batch_size: int, examples: list[str] | None = None):
        self.specs, self.docs, self.cache, self.threads, self.batch = specs, docs, cache_dir, threads, batch_size
        self.examples = list(examples or [])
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
            d = dict(name=n, path=str(p), label=n, group="Models", loaded=n in self.loaded)
            s = (p.parent if p.name == "final" else p) / "run_summary.json"
            if s.exists():
                j = json.loads(s.read_text(encoding="utf-8"))
                info = describe_run(j)
                d.update({k: v for k, v in info.items() if v is not None})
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


def machine() -> str:
    cpu = platform.processor() or platform.machine()
    return f"{platform.system()} · {cpu}"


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
                self._send(200, json.dumps(dict(models=reg.describe(), docs=len(reg.docs), threads=reg.threads,
                                                examples=reg.examples, platform=machine())).encode(), "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path not in ("/api/search", "/api/load"):
                return self._send(404, b"not found", "text/plain")
            try:
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/api/load":                 # build the index of each named model now, so the next search does not include it
                    infos = {}
                    for name in req.get("models", []):
                        if name not in reg.specs:
                            return self._send(400, json.dumps(dict(error=f"unknown model: {name}")).encode(), "application/json")
                        infos[name] = reg.get(name).info
                    return self._send(200, json.dumps(dict(loaded=infos)).encode(), "application/json")
                q, k = str(req["query"])[:500], max(1, min(int(req.get("k", 5)), 20))
                repeats = req.get("repeats", 1)
                results = []
                for name in req.get("models", []):
                    if name not in reg.specs:
                        results.append(dict(model=name, error="unknown model"))
                        continue
                    try:
                        sm = reg.get(name)
                        r = timed_search(sm, q, k, repeats)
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
    ap.add_argument("--example", action="append", default=None, help="example question shown as a button; may be repeated")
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
    examples = a.example if a.example is not None else (SAMPLE_EXAMPLES if Path(a.docs).name == "sample_docs.jsonl" else [])
    import torch
    torch.set_num_threads(a.threads)
    reg = Registry(specs, docs, Path(a.cache_dir), a.threads, a.batch_size, examples)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(reg))
    print(f"{len(specs)} model(s), {len(docs)} documents, {a.threads} thread(s): http://{a.host}:{srv.server_address[1]}  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
