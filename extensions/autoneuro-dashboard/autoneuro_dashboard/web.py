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
import os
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
<header><div id="strip">loading…</div><div style="padding-top:8px"><label style="font-size:12px;color:#9aa4b2">run </label><select id="runsel" style="background:#2a2d35;color:#e8e8e8;border:1px solid #3a3e48;border-radius:6px;padding:4px"></select></div></header>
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
  <div class="panel" style="grid-column:1/-1"><h3>Per-volume QC (FD / DVARS, 0.5 mm / 0.5% thresholds)</h3><svg id="qc" width="100%" height="220"></svg></div>
  <div class="panel" style="grid-column:1/-1"><h3>Presentation strip (stimuli + responses)</h3><svg id="pres" width="100%" height="120"></svg></div>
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
async function loadQC(){
  const Q=$("qc");Q.innerHTML="";
  const q=await fetch("/qc");const data=await q.json();
  const ev=data.events||[];if(!ev.length){const tx=document.createElementNS("http://www.w3.org/2000/svg","text");tx.setAttribute("x",10);tx.setAttribute("y",30);tx.textContent="(no QC telemetry — pass --telemetry <jsonl>)";Q.appendChild(tx);return;}
  const W=Q.clientWidth,H=220,n=ev.length;
  const fd=ev.map(e=>e.fd||0),dv=ev.map(e=>e.dvars||0);
  const fdm=Math.max(...fd,0.5),dvm=Math.max(...dv,0.5);
  const fdy=v=>H-20-(v/fdm)*(H-40),dvy=v=>H-20-(v/dvm)*(H-40);
  // FD trace + threshold
  for(let k=1;k<n;k++)lineQ(Q,(k-1)/(n-1)*W,fdy(fd[k-1]),k/(n-1)*W,fdy(fd[k]),"#e69f00");
  for(let k=1;k<n;k++)lineQ(Q,(k-1)/(n-1)*W,dvy(dv[k-1]),k/(n-1)*W,dvy(dv[k]),"#009e73");
  lineQ(Q,0,fdy(0.5),W,fdy(0.5),"#888"); lineQ(Q,0,dvy(0.5),W,dvy(0.5),"#888");
  const t1=document.createElementNS("http://www.w3.org/2000/svg","text");t1.setAttribute("x",6);t1.setAttribute("y",14);t1.textContent="FD (orange) / DVARS (green); dashed = 0.5 thresholds";Q.appendChild(t1);
}
function lineQ(s,x1,y1,x2,y2,c){const l=document.createElementNS("http://www.w3.org/2000/svg","line");l.setAttribute("x1",x1);l.setAttribute("y1",y1);l.setAttribute("x2",x2);l.setAttribute("y2",y2);l.setAttribute("stroke",c);l.setAttribute("stroke-width","1.5");l.setAttribute("stroke-dasharray",c==="#888"?"4,3":"");s.appendChild(l);}
async function loadPres(){
  const P=$("pres");P.innerHTML="";
  const q=await fetch("/presentation");const data=await q.json();
  const ev=data.events||[];if(!ev.length){const tx=document.createElementNS("http://www.w3.org/2000/svg","text");tx.setAttribute("x",10);tx.setAttribute("y",30);tx.textContent="(no presentation log — pass --presentation <jsonl>)";P.appendChild(tx);return;}
  const W=P.clientWidth,H=120,t0=ev[0].t||0,t1=ev[ev.length-1].t||t0;
  const span=Math.max(t1-t0,1e-6);
  const colors={"stimulus":"#e69f00","instructions":"#cfd6df","playing_audio":"#9fd7a0","rest":"#3a3e48","done":"#888"};
  ev.forEach(e=>{const x0=((e.t-t0)/span)*W;const x1=x0+Math.max(4,((e.duration||0)/span)*W);
    const r=document.createElementNS("http://www.w3.org/2000/svg","rect");
    r.setAttribute("x",x0);r.setAttribute("y",20);r.setAttribute("width",Math.max(2,x1-x0));r.setAttribute("height",30);
    r.setAttribute("fill",colors[e.event]||"#555");P.appendChild(r);
    if(e.event==="response"){const c=document.createElementNS("http://www.w3.org/2000/svg","circle");c.setAttribute("cx",x0);c.setAttribute("cy",70);c.setAttribute("r",4);c.setAttribute("fill","#ff6b6b");P.appendChild(c);}});
  const t2=document.createElementNS("http://www.w3.org/2000/svg","text");t2.setAttribute("x",6);t2.setAttribute("y",12);t2.textContent=`${data.n_events} events, ${data.n_responses} responses (red = response)`;P.appendChild(t2);
}
async function load(){const dir=new URLSearchParams(location.search).get("dir");const q=await fetch("/records"+(dir?"?dir="+dir:""));R=await q.json();i=R.length-1;draw();const s=await fetch("/state"+(dir?"?dir="+dir:""));const st=await s.json();$("strip").textContent=(st.text||"(no telemetry)")+(st.policy?"  ·  policy "+st.policy+(st.kappa!=null?" κ="+st.kappa:""):"");loadQC();loadPres();const rs=await fetch("/runs");const runs=await rs.json();const sel=$("runsel");sel.innerHTML="";runs.forEach(r=>{const o=document.createElement("option");o.value=r;o.textContent=r;sel.appendChild(o);});if(runs.length){sel.value=dir||runs[0];sel.style.display="";}else{sel.style.display="none";}}
$("runsel").onchange=e=>{location.search="?dir="+e.target.value;};
$("play").onclick=()=>{playing=!playing;$("play").textContent=playing?"pause":"play";if(playing){timer=setInterval(()=>{if(i>=R.length-1){i=0;}else{i++;}draw();},1000/Math.max(1,$("speed").value));}else{clearInterval(timer);}};
$("step").onclick=()=>{if(i<R.length-1)i++;draw();};
$("block").oninput=e=>{i=+e.target.value;draw();};
load();
</script></body></html>"""


class DashboardHandler(BaseHTTPRequestHandler):
    directory = None
    telemetry = None      # path to a TelemetryEmitter JSONL (volume_qc events)
    presentation = None   # path to the PsychoPy plugin's presentation JSONL
    runs_root = None      # when set: ?dir=<subdir> selects a run under the root

    def _dir(self):
        import urllib.parse
        q = urllib.parse.urlparse(self.path).query
        params = urllib.parse.parse_qs(q)
        if self.runs_root:
            sub = params.get("dir", [None])[0]
            if sub:
                path = os.path.join(self.runs_root, os.path.basename(sub))
                return path if os.path.isdir(path) else self.runs_root
            subs = sorted(os.listdir(self.runs_root))
            return os.path.join(self.runs_root, subs[0]) if subs else self.runs_root
        return self.directory

    def _qc_events(self):
        if not self.telemetry:
            return []
        from .tailer import tail_jsonl
        out = []
        for e in tail_jsonl(self.telemetry):
            if e.get("type") == "volume_qc":
                out.append({"volume_idx": e.get("volume_idx"), "fd": e.get("fd"),
                            "dvars": e.get("dvars"), "preproc_ms": e.get("preproc_ms")})
        return out

    def do_GET(self):
        if self.path == "/":
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path.split("?")[0] == "/records":
            self._json(load_records(self._dir()))
        elif self.path.split("?")[0] == "/runs":
            if self.runs_root:
                self._json(sorted(os.listdir(self.runs_root)))
            else:
                self._json([])
        elif self.path == "/presentation":
            if not self.presentation:
                self._json({"events": [], "n_events": 0, "n_responses": 0})
            else:
                import sys
                sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
                    os.path.dirname(os.path.abspath(__file__)))), "autoneuro-psychopy"))
                try:
                    from autoneuro_psychopy.bridge import presentation_strip
                    self._json(presentation_strip(self.presentation))
                except ImportError:
                    self._json({"events": [], "n_events": 0, "n_responses": 0,
                                "error": "autoneuro-psychopy bridge not importable"})
        elif self.path == "/qc":
            self._json({"thresholds": {"fd_mm": 0.5, "dvars_pct": 0.5},
                        "events": self._qc_events()})
        elif self.path.split("?")[0] == "/state":
            records = load_records(self._dir())
            policy = None
            kappa = None
            for r in reversed(records):
                if r.get("selection_policy"):
                    policy = r["selection_policy"]
                    kappa = r.get("kappa")
                    break
            block_events = [{"type": "block", "block_idx": k,
                             "task": r.get("chosen_task_id"),
                             "selection_ms": _delta_ms(records, k)}
                            for k, r in enumerate(records)]
            self._json({"text": render_state(block_events),
                        "blocks": len(records),
                        "tasks": [r.get("chosen_task_id") for r in records],
                        "policy": policy, "kappa": kappa})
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


def _delta_ms(records, k):
    """Wall-time between record k and k-1 (the selection time), when present."""
    if k == 0 or "wall_clock" not in records[k] or "wall_clock" not in records[k - 1]:
        return None
    d = records[k].get("wall_clock") - records[k - 1].get("wall_clock")
    return round(float(d) * 1000, 1) if d is not None else None


def serve(directory, host="127.0.0.1", port=8055, telemetry=None, presentation=None,
          runs=False):
    """Start the dashboard server; returns (httpd, url). Call httpd.shutdown()
    to stop. The dashboard renders the decision records in `directory`, the
    per-volume QC telemetry at `telemetry` and the PsychoPy presentation log
    at `presentation` (both optional). With `runs=True`, `directory` is a ROOT
    of per-strategy run dirs and the page gains a run selector."""
    handler = type("Handler", (DashboardHandler,),
                   {"directory": directory, "telemetry": telemetry,
                    "presentation": presentation,
                    "runs_root": directory if runs else None})
    httpd = ThreadingHTTPServer((host, port), handler)
    return httpd, f"http://{host}:{port}"


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="AutoNeuro dashboard (offline web UI)")
    parser.add_argument("--replay", "--dir", dest="dir", required=True,
                        help="run directory with agent_decision_block*.json records")
    parser.add_argument("--port", type=int, default=8055)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--telemetry", default=None,
                        help="telemetry JSONL with volume_qc events (the QC panel)")
    parser.add_argument("--presentation", default=None,
                        help="PsychoPy plugin's presentation JSONL (the Presentation strip)")
    parser.add_argument("--no-browser", action="store_true",
                        help="do not open the browser automatically")
    parser.add_argument("--runs", action="store_true",
                        help="treat --replay as a ROOT of per-strategy run dirs "
                             "(selector in the page)")
    args = parser.parse_args(argv)
    httpd, url = serve(args.dir, host=args.host, port=args.port, telemetry=args.telemetry,
                       presentation=args.presentation, runs=args.runs)
    print(f"AutoNeuro dashboard: {url}  (replaying {args.dir}; Ctrl-C to stop)")
    if not args.no_browser:
        import threading
        import webbrowser
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        httpd.shutdown()
