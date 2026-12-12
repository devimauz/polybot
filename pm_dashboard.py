#!/usr/bin/env python3
"""pm_dashboard.py - web super-dashboard for the Polymarket paper bot.

Runs on the bot box (AWS EC2), reads ~/poly/latencylog/bot-*.jsonl directly,
serves one JSON endpoint + one embedded HTML page. Stdlib only.

  GET /            -> dashboard (needs ?t=<DASH_TOKEN>)
  GET /api/data    -> full snapshot JSON (cached ~10s)

Config: env DASH_TOKEN (required), DASH_PORT (default 8080),
        AMS_SERIES=/home/ec2-user/poly/ams_series.json (AMS-era equity, optional)
"""
import json, os, re, time, glob, collections, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

LOGDIR = os.path.expanduser("~/poly/latencylog")
AMS_SERIES = os.path.expanduser("~/poly/ams_series.json")
AMS_SLIP = os.path.expanduser("~/poly/ams_slip.json")
AMS_BANDS = os.path.expanduser("~/poly/ams_bands.json")
AMS_DAILY = os.path.expanduser("~/poly/ams_daily.json")
TOKEN = os.environ.get("DASH_TOKEN", "")
PORT = int(os.environ.get("DASH_PORT", "8080"))
AWS_ERA = 1796612067
FEE = lambda sh, px: sh * 0.07 * px * (1 - px)

_cache = {"t": 0.0, "data": None}
_lock = threading.Lock()

def _files():
    return sorted(glob.glob(os.path.join(LOGDIR, "bot-*.jsonl")))

def load():
    orders = {}      # ws -> [order rows]
    setw = {}        # ws -> settle row
    for fp in _files():
        try:
            with open(fp) as fh:
                for L in fh:
                    if '"src":"paper_order"' in L:
                        r = json.loads(L)
                        ws = int(r["t_ns"] / 1e9 // 300 * 300)
                        orders.setdefault(ws, []).append(r)
                    elif '"src":"settle"' in L:
                        r = json.loads(L)
                        setw[r["ws"]] = r
        except Exception:
            pass
    return orders, setw

def slip_series(orders, setw):
    """cumulative pnl at 1/2/3/4c worst-case slip (fees incl), downsampled."""
    slips = [0.01, 0.02, 0.03, 0.04]
    # per-trade history for chart
    hist = [[] for _ in range(4)]
    c2 = [0.0] * 4
    for ws in sorted(orders):
        w = setw.get(ws)
        if not w:
            continue
        for o in orders[ws]:
            a = o["ask"]
            if not (0.10 <= a <= 0.90):
                continue
            sh = min(int(5 / a), 700)
            if sh < 5:
                continue
            win = 1.0 if o["aligned"] == w.get("winner") else 0.0
            for i, s in enumerate(slips):
                pay = min(a + s, 0.99)
                c2[i] += sh * win - sh * pay - FEE(sh, pay)
                hist[i].append((ws, round(c2[i], 1)))
    out = []
    for i, s in enumerate(slips):
        arr = hist[i]
        step = max(1, len(arr) // 400)
        out.append({"slip": int(s * 100), "final": round(c2[i], 0),
                    "pts": arr[::step][-400:]})
    # stitch AMS-era history (dead VPS, logs shipped as ams_slip.json)
    try:
        with open(AMS_SLIP) as fh:
            ams = json.load(fh)
        for i, s in enumerate(slips):
            a = ams[i]
            merged_pts = [list(p) for p in a["pts"]] + \
                [[t, round(a["final"] + v, 1)] for t, v in out[i]["pts"]]
            out[i] = {"slip": int(s * 100),
                      "final": round(a["final"] + out[i]["final"], 0),
                      "pts": merged_pts}
    except Exception:
        pass
    return out

def build():
    now = time.time()
    orders, setw = load()
    settled = sorted(k for k in setw if k >= AWS_ERA)
    vals = [setw[k].get("pnl", 0) for k in settled]
    cum = sum(vals)
    peak = run = dd = 0.0
    for v in vals:
        run += v
        peak = max(peak, run)
        dd = max(dd, peak - run)
    h24 = [k for k in settled if now - k < 86400]
    n24 = [setw[k].get("pnl", 0) for k in h24]
    wins24 = sum(1 for v in n24 if v > 0)
    # streaks (windows)
    st_w = st_l = cur_w = cur_l = 0
    for v in vals:
        if v > 0: cur_w += 1; cur_l = 0
        elif v < 0: cur_l += 1; cur_w = 0
        st_w = max(st_w, cur_w); st_l = max(st_l, cur_l)
    # open trades: orders without settle, last 12 windows
    open_rows = []
    for ws in sorted(orders, reverse=True)[:12]:
        if ws in setw:
            continue
        for o in orders[ws]:
            open_rows.append({
                "ws": ws, "side": o["aligned"], "ask": o["ask"],
                "shares": o.get("shares"), "cost": round((o.get("shares") or 0) * o["ask"], 2),
                "payoff": round(o.get("shares") or 0, 2),
                "settles_in": int(ws + 300 - now)})
    # last trades
    last = []
    for ws in settled[-30:][::-1]:
        o = orders.get(ws, [{}])[0]
        w = setw[ws]
        last.append({"ws": ws, "side": w.get("winner"), "ask": o.get("ask"),
                     "pnl": round(w.get("pnl", 0), 2)})
    # bands: net per entry band over 24h / 1w / 1m (AMS history + AWS live)
    win_rows = []
    try:
        win_rows += [(r[0], r[1], r[2]) for r in json.load(open(AMS_BANDS))]
    except Exception:
        pass
    for ws in settled:
        a = orders.get(ws, [{}])[0].get("ask")
        win_rows.append((ws, a, setw[ws].get("pnl", 0)))
    bandsets = {}
    for rng, secs in (("24h", 86400), ("1w", 604800), ("1m", 2592000)):
        bb = collections.OrderedDict()
        for i in range(10):
            bb["%.1f-%.1f" % (0.1 * i, 0.1 * (i + 1))] = {"n": 0, "pnl": 0.0}
        for ws, a, p in win_rows:
            if a is None or now - ws > secs:
                continue
            key = "%.1f-%.1f" % (0.1 * min(int(a * 10), 9),
                                 0.1 * min(int(a * 10), 9) + 0.1)
            bb[key]["n"] += 1
            bb[key]["pnl"] = round(bb[key]["pnl"] + p, 2)
        bandsets[rng] = bb
    # daily P&L calendar: AMS history + AWS live (UTC days)
    daily = {}
    try:
        daily.update(json.load(open(AMS_DAILY)))
    except Exception:
        pass
    aws_daily = {}
    for ws in settled:
        d = time.strftime("%Y-%m-%d", time.gmtime(ws))
        v = aws_daily.setdefault(d, [0.0, 0])
        v[0] += setw[ws].get("pnl", 0)
        v[1] += 1
    for d, v in aws_daily.items():
        daily[d] = ([round(daily[d][0] + v[0], 2), daily[d][1] + v[1]]
                    if d in daily else [round(v[0], 2), v[1]])
    # equity: AMS static + AWS live
    eq = []
    try:
        for k, v in json.load(open(AMS_SERIES)):
            eq.append([k, v])
    except Exception:
        pass
    c = eq[-1][1] if eq else 0.0
    for k in settled:
        c += setw[k].get("pnl", 0)
        eq.append([k, round(c, 1)])
    step = max(1, len(eq) // 700)
    eq = eq[::step]
    # feed health
    hb = skips = 0
    for fp in _files()[-40:]:
        with open(fp) as fh:
            for L in fh:
                if '"src":"hb"' in L: hb += 1
                elif '"src":"skip_repriced"' in L: skips += 1
    return {
        "updated": int(now),
        "stats": {"trades": len(settled), "net": round(cum, 2),
                  "mean": round(cum / len(vals), 3) if vals else 0,
                  "maxdd": round(dd, 2),
                  "d24_n": len(h24), "d24_net": round(sum(n24), 2),
                  "d24_win": round(100 * wins24 / len(n24), 1) if n24 else 0,
                  "streak_w": st_w, "streak_l": st_l,
                  "open": len(open_rows), "hb40": hb, "skip": skips},
        "open": open_rows, "last": last, "bands": bandsets, "daily": daily,
        "equity": eq, "slip": slip_series(orders, setw),
    }

def snapshot():
    with _lock:
        if time.time() - _cache["t"] > 10:
            try:
                _cache["data"] = build()
                _cache["t"] = time.time()
            except Exception as e:
                if _cache["data"] is None:
                    return {"error": str(e)}
        return _cache["data"]

class H(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.path and u.query or "")
        if TOKEN and (q.get("t") or [""])[0] != TOKEN:
            return self._send(403, b"bad token", "text/plain")
        if u.path == "/api/data":
            return self._send(200, json.dumps(snapshot()))
        if u.path in ("/", "/index.html"):
            tok = (q.get("t") or [""])[0]
            return self._send(200, HTML.replace("__TOK__", tok), "text/html")
        return self._send(404, b"nope", "text/plain")

HTML = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>POLY PAPER - live</title><script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
:root{--bg:#0d1017;--card:#161a24;--tx:#e8eaf0;--mut:#8b93a5;--grn:#3ddc97;--red:#ff5d5d;--amb:#ffb454;--blu:#5aa7ff;--vio:#b48cff;--org:#ff8c5a}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:14px/1.45 ui-monospace,Menlo,Consolas,monospace}
.wrap{max-width:1280px;margin:0 auto;padding:16px}h1{font-size:17px;margin:2px 0 12px;letter-spacing:1px}
h1 b{color:var(--grn)}.sub{color:var(--mut);font-size:11px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:8px;margin-bottom:12px}
.t{background:var(--card);border:1px solid #232936;border-radius:10px;padding:10px 12px}
.t .k{color:var(--mut);font-size:10.5px;text-transform:uppercase;letter-spacing:.7px}
.t .v{font-size:21px;font-weight:700;margin-top:2px}.t .s{font-size:11px;color:var(--mut)}
.pos{color:var(--grn)}.neg{color:var(--red)}.amb{color:var(--amb)}
.cols{display:grid;grid-template-columns:1.4fr 1fr;gap:12px}
@media(max-width:900px){.cols{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid #232936;border-radius:10px;padding:12px;margin-bottom:12px}
.card h2{font-size:12px;color:var(--mut);margin:0 0 8px;text-transform:uppercase;letter-spacing:.8px}
.br{background:#1a1f2b;border:1px solid #2a3140;color:var(--mut);border-radius:6px;font-size:10px;padding:1px 8px;cursor:pointer;font-weight:700;margin-left:4px;text-transform:none}
.br.on{color:var(--tx);border-color:var(--grn)}
.cal{display:grid;grid-template-columns:repeat(7,1fr);gap:4px}
.cal .wd{color:var(--mut);font-size:9px;text-align:center;text-transform:uppercase;letter-spacing:.5px}
.day{border:1px solid #232936;border-radius:6px;min-height:46px;padding:2px 5px;font-size:11px;background:#12151d}
.day .dn{color:#5a6172;font-size:9px}
.day .dp{font-weight:700;margin-top:5px;font-size:11.5px}
.day.today{border-color:var(--blu)}
table{width:100%;border-collapse:collapse;font-size:12.5px}
th{color:var(--mut);text-align:left;font-weight:400;padding:3px 6px;border-bottom:1px solid #232936}
td{padding:4px 6px;border-bottom:1px solid #1a1f2b}
.pill{display:inline-block;padding:1px 7px;border-radius:99px;font-size:11px;font-weight:700}
.pUp{background:#12351f;color:var(--grn)}.pDown{background:#3a1518;color:var(--red)}
canvas{max-height:none}.chartbox{position:relative;height:270px}#foot{color:var(--mut);font-size:11px;margin:8px 2px 20px}
</style></head><body><div class="wrap">
<h1><b>●</b> POLYMARKET 5m LATENCY BOT — PAPER <span class="sub" id="upd"></span></h1>
<div class="tiles" id="tiles"></div>
<div class="cols"><div>
<div class="card"><h2>Equity — AMS era + AWS era (lifetime, $5 tickets)</h2><div class="chartbox"><canvas id="eqc"></canvas></div></div>
<div class="card"><h2>Slip ladder — every fill forced to pay 1/2/3/4¢ (fees incl)</h2><div class="chartbox"><canvas id="slc"></canvas></div></div>
<div class="card"><h2>Net per entry band — <span id="brtxt">last 24h</span><span style="float:right"><button class="br on" data-r="24h">24h</button><button class="br" data-r="1w">1w</button><button class="br" data-r="1m">1m</button></span></h2><div class="chartbox"><canvas id="bdc"></canvas></div></div>
<div class="card"><h2><b style="color:var(--tx)">Daily P&amp;L calendar</b><span style="float:right"><button class="br" id="cp">‹</button><span class="br" id="cmt" style="cursor:default"></span><button class="br" id="cn">›</button></span></h2><div class="cal" id="cal"></div></div>
</div><div>
<div class="card"><h2>Open trades (unsettled)</h2><table id="opt"></table></div>
<div class="card"><h2>Last trades</h2><table id="lt"></table></div>
</div></div>
<div id="foot"></div></div>
<script>
const TOK="__TOK__";const Q=TOK?("?t="+TOK):"";
const $=id=>document.getElementById(id);
const fmt=n=>(n>=0?"+":"")+Number(n).toLocaleString(undefined,{maximumFractionDigits:0});
const usd=n=>(n>=0?"+$":"-$")+Math.abs(n).toLocaleString(undefined,{maximumFractionDigits:0});
const ago=t=>{const s=Math.max(0,Math.floor(Date.now()/1000-t));const m=Math.floor(s/60);return m<60?m+"m":Math.floor(m/60)+"h"+(m%60)+"m"};
let eq,sl,bd;const CH={};
function tile(k,v,s,cls){return `<div class="t"><div class="k">${k}</div><div class="v ${cls||''}">${v}</div><div class="s">${s||''}</div></div>`}
function render(d){
 const s=d.stats;
 $("tiles").innerHTML=
  tile("net 24h",usd(s.d24_net),s.d24_n+" trades",s.d24_net>=0?"pos":"neg")+
  tile("AWS-era net",usd(s.net),s.trades+" trades · mean "+fmt(s.mean),s.net>=0?"pos":"neg")+
  tile("win% 24h",s.d24_win+"%","streaks W"+s.streak_w+"/L"+s.streak_l)+
  tile("max drawdown","$"+s.maxdd,"since migration","amb")+
  tile("open now",s.open,"unsettled tickets",s.open>0?"amb":"")+
  tile("slip-4c net",usd(d.slip[3].final),"paranoia floor",d.slip[3].final>=0?"pos":"neg")+
  tile("feed","hb "+s.hb40,"skips "+s.skip,s.hb40>30?"pos":"neg");
 $("upd").textContent="updated "+ago(d.updated)+" ago · "+new Date(d.updated*1000).toISOString().slice(5,16).replace("T"," ")+"Z";
 $("foot").textContent="paper-only · $5 stakes · θ≥8 · band 0.10-0.90 · chase≤3 · Stockholm EC2 · refresh 15s";
 // open trades
 let h="<tr><th>side</th><th>ask</th><th>shares</th><th>cost</th><th>win pays</th><th>settles</th></tr>";
 for(const o of d.open)h+=`<tr><td><span class="pill p${o.side}">${o.side}</span></td><td>${o.ask.toFixed(2)}</td><td>${o.shares}</td><td>$${o.cost}</td><td class="pos">$${o.payoff}</td><td>${o.settles_in>0?o.settles_in+"s":"now"}</td></tr>`;
 $("opt").innerHTML=h+(d.open.length?"":'<tr><td colspan="6" class="sub">none — windows settle every 5 min</td></tr>');
 // last trades
 h="<tr><th>when</th><th>winner</th><th>entry</th><th>pnl</th></tr>";
 for(const t of d.last)h+=`<tr><td class="sub">${ago(t.ws)}</td><td><span class="pill p${t.side}">${t.side}</span></td><td>${t.ask!=null?t.ask.toFixed(2):"-"}</td><td class="${t.pnl>=0?'pos':'neg'}">${usd(t.pnl)}</td></tr>`;
 $("lt").innerHTML=h;
 draw(d);
}
function mk(id,cols,labels){if(!CH[id]){CH[id]=new Chart($(id),{type:"line",data:{labels:labels,datasets:cols},options:{animation:false,responsive:true,maintainAspectRatio:false,plugins:{legend:{labels:{color:"#8b93a5",boxWidth:10,font:{size:10}}}},scales:{x:{display:false},y:{ticks:{color:"#8b93a5",font:{size:10}},grid:{color:"#1a1f2b"}}}}});}
CH[id].data={labels:labels,datasets:cols};CH[id].update("none");}
function draw(d){
 const C=["#5aa7ff","#b48cff","#ff8c5a","#ffb454"];
 mk("eqc",[{label:"equity",borderColor:"#3ddc97",backgroundColor:"rgba(61,220,151,.08)",fill:true,pointRadius:0,borderWidth:1.5,data:d.equity.map(p=>p[1])}],d.equity.map(p=>new Date(p[0]*1000).toISOString().slice(5,10)));
 const labs=d.slip[0].pts.map(p=>new Date(p[0]*1000).toISOString().slice(5,10));
 mk("slc",d.slip.map((s,i)=>({label:s.slip+"¢ → "+usd(s.final),borderColor:C[i],pointRadius:0,borderWidth:1.5,data:s.pts.map(p=>p[1])})),labs);
 drawBands(d);
 renderCal(d);
}
let CY,CM;{const n=new Date();CY=n.getUTCFullYear();CM=n.getUTCMonth();}
const MN=["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
function renderCal(d){
 const days=d.daily||{},el=$("cal");
 const off=(new Date(Date.UTC(CY,CM,1)).getUTCDay()+6)%7,dim=new Date(Date.UTC(CY,CM+1,0)).getUTCDate();
 let mx=1,tot=0,up=0,dn=0;
 for(const k in days){const t=k.split("-");if(+t[0]==CY&&+t[1]==CM+1){mx=Math.max(mx,Math.abs(days[k][0]));tot+=days[k][0];if(days[k][0]>0)up++;else if(days[k][0]<0)dn++;}}
 let h=["Mo","Tu","We","Th","Fr","Sa","Su"].map(w=>`<div class="wd">${w}</div>`).join("");
 for(let i=0;i<off;i++)h+='<div class="day" style="opacity:.22"></div>';
 const todayS=new Date().toISOString().slice(0,10);
 for(let dd=1;dd<=dim;dd++){
  const key=`${CY}-${String(CM+1).padStart(2,"0")}-${String(dd).padStart(2,"0")}`,v=days[key];
  let bg="",col="",txt="";
  if(v){const a=(0.12+0.55*Math.abs(v[0])/mx).toFixed(2);
   bg=v[0]>=0?`background:rgba(61,220,151,${a})`:`background:rgba(255,93,93,${a})`;
   col=v[0]>=0?"var(--grn)":"var(--red)";
   txt=Math.abs(v[0])>=1000?(v[0]/1000).toFixed(1)+"k":(v[0]>0?"+":"")+v[0].toFixed(0);}
  h+=`<div class="day${key==todayS?" today":""}" style="${bg}" title="${key}: ${v?"$"+v[0].toFixed(2)+", "+v[1]+" windows":"no trades"}"><div class="dn">${dd}</div><div class="dp" style="color:${col}">${txt}</div></div>`;}
 el.innerHTML=h;
 $("cmt").textContent=MN[CM]+" "+CY+" · "+usd(tot)+" · "+up+"↑ "+dn+"↓";
}
$("cp").onclick=()=>{if(--CM<0){CM=11;CY--}if(LAST)renderCal(LAST)};
$("cn").onclick=()=>{if(++CM>11){CM=0;CY++}if(LAST)renderCal(LAST)};
let BR="24h",LAST=null;
function drawBands(d){LAST=d;const b=d.bands[BR],bk=Object.keys(b);
 if(window.bdcw)window.bdcw.destroy();
 window.bdcw=new Chart($("bdc"),{type:"bar",data:{labels:bk,datasets:[{label:"net $",data:bk.map(k=>b[k].pnl),backgroundColor:bk.map(k=>b[k].pnl>=0?"#3ddc97":"#ff5d5d")},{label:"trades",data:bk.map(k=>b[k].n),backgroundColor:"#2a3140",yAxisID:"y1"}]},options:{animation:false,maintainAspectRatio:false,plugins:{legend:{labels:{color:"#8b93a5",boxWidth:10,font:{size:10}}}},scales:{x:{ticks:{color:"#8b93a5",font:{size:9}},grid:{display:false}},y:{ticks:{color:"#8b93a5",font:{size:10}},grid:{color:"#1a1f2b"}},y1:{position:"right",ticks:{color:"#5a6172",font:{size:9}},grid:{display:false}}}}});}
document.querySelectorAll(".br[data-r]").forEach(x=>x.onclick=()=>{BR=x.dataset.r;document.querySelectorAll(".br[data-r]").forEach(y=>y.classList.toggle("on",y==x));$("brtxt").textContent=BR=="24h"?"last 24h":BR=="1w"?"last week":"last month";if(LAST)drawBands(LAST)});
async function tick(){try{const r=await fetch("/api/data"+(Q?Q+"&":"?")+"x=1");const d=await r.json();if(d.error){$("foot").textContent="ERR "+d.error;return}render(d)}catch(e){$("foot").textContent="fetch failed: "+e}}
tick();setInterval(tick,15000);
</script></body></html>"""

if __name__ == "__main__":
    if not TOKEN:
        raise SystemExit("set DASH_TOKEN env")
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
