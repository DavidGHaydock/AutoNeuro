# truth abuv owt
"""web.py — dashboard P2: minimal offline web UI (stdlib only).

A single page served from a ThreadingHTTPServer: a TR-tier state strip, the
block panels (trajectory, selection values, latest posterior) drawn in vanilla
SVG, and replay controls (pause/step/speed/block slider). No CDN, no external
dependencies — the page runs fully offline against the decision records in a
run directory, so the human can drive a replayed session in a browser.

Endpoints:
    GET /           single-page UI (inline HTML/CSS/JS)
    GET /state      {"text": state strip, "blocks": n, "tasks": [...]}
    GET /records    decision records loaded from the run directory
"""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .tailer import load_records
from .state import render_state

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>AutoNeuro dashboard (offline)</title>
<style>
 body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#0f1115;color:#e8e8e8}
 header{padding:10px 16px;border-bottom:1px solid #2a2d35}
 #strip{font-family:ui-monospace,Menlo,monospace;font-size:14px;color:#9fd7a0}
 #controls{display:flex;gap:10px;align-items:center;padding:8px 16px;border-bottom:1px solid #2a2d35}
 button{background:#2a2d35;color:#e8e8e8;border:1px solid #3a3e48;border-radius:6px;padding:6px 14px;cursor:pointer}
 button:hover{background:#3a3e48}
 input[type=range]{width:220px}
 .panel{background:#171a21;border:1px solid #2a2d35;border-radius:10px;margin:12px 16px;padding:12px}
 .panel h3{margin:0 0 8px;font-size:13px;color:#9aa4b2;font-weight:600}
 svg text{fill:#cfd6df;font-size:11px}
 .grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}
 @media(max-width:900px){.grid{grid-template-columns:1fr}}
</style></head>
<body>
<header><div id="strip">loading…</div></header>
<div id="controls">
  <button id="play">pause</button>
  <button id="step">step</button>
  <input type="range" id="block" min="0" max="0" value="0">
  <span id="blocklabel">block 0/0</span>
  <label>speed <input type="range" id="speed" min="1" max="20" value="4"></label>
</div>
<div class="grid">
  <div class="panel"><h3>Task trajectory</h3><svg id="traj" width="100%" height="220"></svg></div>
  <div class="panel"><h3>Selection values (latest block)</h3><svg id="sel" width="100%" height="220"></svg></div>
  <div class="panel" style="grid-column:1/-1"><h3>Posterior mean over the task axis</h3><svg id="post" width="100%" height="200"></svg></div>
</div>
<script>
let R=[],i=0,timer=null,playing=false;
const $=id=>document.getElementById(id);
function line(s,a,b){
  const l=document.createElementNS("http://www.w3.org/2000/svg","line");
  l.setAttribute("x1",a[0]);l.setAttribute("y1",a[1]);l.setAttribute("x2",b[0]);l.setAttribute("y2",b[1]);
  l.setAttribute("stroke","#e69f00");l.setAttribute("stroke-width","2");s.appendChild(l);}
function draw(){
  const n=R.length; if(!n) return;
  i=Math.min(i,n-1); $("block").max=n-1; $("block").value=i;
  $("blocklabel").textContent=`block ${i}/${n-1}`;
  const r=R[i];
  // trajectory
  const T=$("traj"),W=T.clientWidth,H=220;
  T.innerHTML="";
  const tasks=[...new Set(R.map(q=>q.chosen_task_id||q.chosen_point))];
  const ymap=new Map(tasks.map((t,k)=>[t,k]));
  const pts=[];
  for(let k=0;k<=i;k++){
    const t=R[k].chosen_task_id||R[k].chosen_point;
    pts.push([(k/(n-1))*W,20+(ymap.get(t)/(tasks.length-1))*(H-40)]);
  }
  for(let k=1;k<pts.length;k++) line(T,pts[k-1],pts[k]);
  tasks.forEach((t,k)=>{const tx=document.createElementNS("http://www.w3.org/2000/svg","text");tx.setAttribute("x",6);tx.setAttribute("y",20+k*((H-40)/(tasks.length-1))+4);tx.textContent=t;T.appendChild(tx);});
  // selection values
  const S=$("sel");S.innerHTML="";
  const sv=r.selection_values||[];
  if(sv.length){
    const bw=(W-40)/sv.length, mx=Math.max(...sv.map(Math.abs))||1;
    sv.forEach((v,k)=>{const h=Math.max(2,Math.abs(v)/mx*(H-50));const x0=20+k*bw;const rect=document.createElementNS("http://www.w3.org/2000/svg","rect");rect.setAttribute("x",x0);rect.setAttribute("y",H-30-h);rect.setAttribute("width",Math.max(2,bw-4));rect.setAttribute("height",h);rect.setAttribute("fill","#009e73");S.appendChild(rect);});
  }
  // posterior
  const P=$("post");P.innerHTML="";
  const mu=r.posterior_mean||[];
  if(mu.length){
    const bw=(W-40)/(mu.length-1), mn=Math.min(...mu), mx2=Math.max(...mu);
    let py=null;
    mu.forEach((v,k)=>{const y=H-30-((v-mn)/(mx2-mn+1e-9))*(H-50);const c=document.createElementNS("http://www.w3.org/2000/svg","circle");c.setAttribute("cx",20+k*bw);c.setAttribute("cy",y);c.setAttribute("r",3);c.setAttribute("fill","#009e73");P.appendChild(c);if(py!==null)line(P,[20+(k-1)*bw,py],[20+k*bw,y]);py=y;});
  }
}
async function load(){const q=await fetch("/records");R=await q.json();i=R.length-1;draw();const s=await fetch("/state");const st=await s.json();$("strip").textContent=st.text||"(no telemetry)";}
$("play").onclick=()=>{playing=!playing;$("play").textContent=playing?"pause":"play";if(playing){timer=setInterval(()=>{if(i>=R.length-1){i=0;}else{i++;}draw();},1000/Math.max(1,$("speed").value));}else{clearInterval(timer);}};
$("step").onclick=()=>{if(i<R.length-1)i++;draw();};
$("block").oninput=e=>{i=+e.target.value;draw();};
load();
</script></body></html>"""


class DashboardHandler(BaseHTTPRequestHandler):
    directory = None

    def do_GET(self):
        if self.path == "/":
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/records":
            self._json(load_records(self.directory))
        elif self.path == "/state":
            records = load_records(self.directory)
            block_events = [{"type": "block", "block_idx": k,
                             "task": r.get("chosen_task_id"),
                             "selection_ms": None} for k, r in enumerate(records)]
            self._json({"text": render_state(block_events),
                        "blocks": len(records),
                        "tasks": [r.get("chosen_task_id") for r in records]})
        else:
            self.send_response(404)
            self.end_headers()

    def _json(self, obj):
        body = json.dumps(obj, default=str).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def serve(directory, host="127.0.0.1", port=8055):
    """Start the dashboard server; returns (httpd, url). Call httpd.shutdown()
    to stop. The dashboard renders the decision records in `directory`."""
    handler = type("Handler", (DashboardHandler,), {"directory": directory})
    httpd = ThreadingHTTPServer((host, port), handler)
    return httpd, f"http://{host}:{port}"


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="AutoNeuro dashboard (offline web UI)")
    parser.add_argument("--replay", "--dir", dest="dir", required=True,
                        help="run directory with agent_decision_block*.json records")
    parser.add_argument("--port", type=int, default=8055)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args(argv)
    httpd, url = serve(args.dir, host=args.host, port=args.port)
    print(f"AutoNeuro dashboard: {url}  (replaying {args.dir}; Ctrl-C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        httpd.shutdown()
