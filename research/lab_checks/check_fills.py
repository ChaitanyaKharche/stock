"""Check one day of the lab's record against public one-minute bars. Read-only.

    python research/lab_checks/check_fills.py REPO_ROOT BARS_DIR 2026-12-18

BARS_DIR is what fetch_bars.py wrote. For every shares fill and every underlying price on an
options row: is the recorded price inside that minute's public high-to-low range (or a
neighbouring minute's), within 6 hundredths of a percent? Then each trade's profit is
recomputed from its own prices. Also prints, for options held to the close, the exit bid
against intrinsic value, and for the day's biggest shares winners whether price ever went
through the recorded stop. Used on most days reviewed between 2026-11-20 and 2026-12-21.
"""
import sys, json, collections, glob, os
repo, bars_dir, day = sys.argv[1], sys.argv[2], sys.argv[3]
def rows(p):
    out=[]
    for l in open(p, encoding="utf-8"):
        l=l.strip()
        if l:
            try: out.append(json.loads(l))
            except Exception: pass
    return out
bars={}
for p in glob.glob(os.path.join(bars_dir, f"*_{day}_1m.json")):
    j=json.load(open(p)); bars[j["symbol"]]={b[0]:b for b in j["bars"]}
def mins(hhmm, k):
    h,m=int(hhmm[:2]),int(hhmm[3:5]); t=h*60+m+k; return f"{t//60:02d}:{t%60:02d}"
def inside(sym, ts, px, tol_bp=6.0, slack=(0,-1,1)):
    """is px inside the bar range of the minute ts (or a neighbour), within tol?"""
    best=None
    for k in slack:
        b=bars[sym].get(mins(ts[11:16], k))
        if not b: continue
        lo,hi=b[3],b[2]; tol=px*tol_bp/1e4
        gap=0.0 if lo-tol<=px<=hi+tol else min(abs(px-lo),abs(px-hi))/px*1e4
        best=gap if best is None else min(best,gap)
    return best
sh=[t for t in rows(f"{repo}/live_lab_data/shares/trades.jsonl") if t.get("entry_ts","")[:10]==day and t.get("pnl_net") is not None]
bad=[]; worst=0.0; n=0
for t in sh:
    for which,ts,px in (("entry",t["entry_ts"],t["entry_px"]),("exit",t["exit_ts"],t["exit_px"])):
        g=inside(t["symbol"], ts, px); n+=1
        if g is None: bad.append((t["symbol"],which,ts[11:19],px,"no bar")); continue
        worst=max(worst,g)
        if g>0: bad.append((t["symbol"],which,ts[11:19],px,f"{g:.1f} bp outside"))
print(f"SHARES: {n} fills checked against the public minute bar (same minute or one either side, 6 bp tolerance): {n-len(bad)} inside, {len(bad)} outside; worst miss {worst:.1f} bp")
for b in bad[:12]: print("   ", b)
# recompute P&L of each shares trade from its own prices
err=0.0
for t in sh:
    sign=1 if t["direction"]=="long" else -1
    calc=sign*(t["exit_px"]-t["entry_px"])*t["shares"]
    err=max(err, abs(calc-t["pnl_net"]))
print(f"SHARES: P&L recomputed from entry, exit and share count; largest difference from the recorded figure ${err:.2f}")
op=[t for t in rows(f"{repo}/live_lab_data/trades.jsonl") if t.get("entry_ts","")[:10]==day and t.get("pnl_net") is not None]
bad=[]; n=0; worst=0.0
for t in op:
    for which,ts,px in (("entry",t["entry_ts"],t["entry_underlying"]),("exit",t["exit_ts"],t["exit_underlying"])):
        g=inside(t["symbol"], ts, px); n+=1
        if g is None or g>0: bad.append((t["symbol"],t["arm"],which,ts[11:19],round(px,2),g))
        if g: worst=max(worst,g)
print(f"OPTIONS: {n} underlying prints checked: {n-len(bad)} inside, {len(bad)} outside; worst {worst:.1f} bp")
for b in bad[:8]: print("   ", b)
err=0.0
for t in op:
    calc=(t["exit_bid"]-t["entry_ask"])*100*t.get("contracts",1)-2*t["fee_per_contract_side"]*t.get("contracts",1)
    err=max(err, abs(calc-t["pnl_net"]))
print(f"OPTIONS: P&L recomputed as (exit bid - entry ask) x 100 less fees; largest difference ${err:.2f}")
# intrinsic value check at the close for options held to the end of day
print("OPTIONS held to the close: exit bid vs intrinsic value at the recorded underlying")
for t in sorted((t for t in op if t["exit_reason"]=="eod"), key=lambda t:-t["pnl_net"]):
    intr=max(0.0, (t["strike"]-t["exit_underlying"]) if t["right"]=="put" else (t["exit_underlying"]-t["strike"]))
    print(f"   {t['arm']:<6}{t['symbol']} {t['right']} {t['strike']:.0f}: exit bid {t['exit_bid']:.2f}, intrinsic {intr:.2f}, bid - intrinsic {t['exit_bid']-intr:+.2f}, pnl {t['pnl_net']:+.0f}")
# stops: were the held winners ever through their stop?
fills={}
for r in rows(f"{repo}/live_lab_data/shares/signals.jsonl"):
    if r.get("phase")=="FILL" and r.get("status")=="FILLED": fills[r["signal_id"]]=r
print("SHARES top 12 winners: recorded stop vs the highest/lowest public price while the trade was open")
for t in sorted(sh, key=lambda t:-t["pnl_net"])[:12]:
    f=fills.get(t["signal_id"],{}); stop=f.get("stop"); target=f.get("target")
    seg=[b for k,b in sorted(bars[t["symbol"]].items()) if t["entry_ts"][11:16]<k<=t["exit_ts"][11:16]]
    hi=max(b[2] for b in seg); lo=min(b[3] for b in seg); hic=max(b[4] for b in seg); loc=min(b[4] for b in seg)
    if stop is None: verdict="no stop level recorded"
    elif t["direction"]=="short": verdict=f"stop {stop:.2f}, highest high {hi:.2f}, highest close {hic:.2f} -> {'THROUGH STOP' if hi>=stop else 'never reached'}"
    else: verdict=f"stop {stop:.2f}, lowest low {lo:.2f} -> {'THROUGH STOP' if lo<=stop else 'never reached'}"
    print(f"   {t['pnl_net']:>+8.0f} {t['symbol']:<5}{t['direction']:<6}{t['setup_id']:<24}{t['entry_ts'][11:16]}-{t['exit_ts'][11:16]} entry {t['entry_px']:.2f} | {verdict} | target {target}")
