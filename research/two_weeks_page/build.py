"""The two-week page: where the lab's paper profit and loss sat over the last N trading days.

    python research/two_weeks_page/build.py OUT.html [N]        # run from the repo root

Reads the lab's own trade files and the ledger, fetches public QQQ bars from Yahoo (context
only), and writes one self-contained HTML page from template.html. Descriptive: it says
where the result sat by side, day, setup, exit and time. It recommends nothing.

Published copy: https://claude.ai/artifact/UFWrycxHyQaLns5G33ussU (republish to that URL).
The Space's "Last two weeks" tab shows the same splits and refreshes by itself.
"""
import json, sys, datetime as dt, collections, urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo
sys.path.insert(0, ".")
from trade_analysis.bulk_download.trading_days import is_trading_day

OUT, N = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 10
HERE = Path(__file__).resolve().parent
ET = ZoneInfo("America/New_York")
def rows(p):
    out = []
    for l in Path(p).read_text(encoding="utf-8").splitlines():
        try: out.append(json.loads(l))
        except Exception: pass
    return out
def mins(ts): return int(ts[11:13]) * 60 + int(ts[14:16])
def reason(r):
    r = str(r).split("_after_close")[0].split("_stale")[0].split("_estimate")[0]
    return {"trail_imb": "trail"}.get(r, r)
def yahoo(sym, interval, d1, d2):
    p1 = int(dt.datetime.combine(d1, dt.time(4, 0), ET).timestamp()); p2 = int(dt.datetime.combine(d2, dt.time(20, 0), ET).timestamp())
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?interval={interval}&period1={p1}&period2={p2}&includePrePost=false"
    j = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=30).read())
    r = j["chart"]["result"][0]; q = r["indicators"]["quote"][0]
    return [(dt.datetime.fromtimestamp(ts, ET), q["open"][i], q["high"][i], q["low"][i], q["close"][i]) for i, ts in enumerate(r.get("timestamp") or []) if q["close"][i] is not None]

op_all = [t for t in rows("live_lab_data/trades.jsonl") if t.get("arm") == "ATM" and "exit_ts" in t]
sh_all = [t for t in rows("live_lab_data/shares/trades.jsonl") if "exit_ts" in t]
last = max(t["entry_ts"][:10] for t in op_all + sh_all)
DAYS, d = [], dt.date.fromisoformat(last)
while len(DAYS) < N:
    if is_trading_day(d): DAYS.append(d.isoformat())
    d -= dt.timedelta(days=1)
DAYS = DAYS[::-1]
first = dt.date.fromisoformat(DAYS[0])

# QQQ: daily for the whole record (context chart, prior closes), 5-minute for the window
daily = {t.date().isoformat(): (o, c) for t, o, h, l, c in yahoo("QQQ", "1d", dt.date(2026, 8, 20), dt.date.fromisoformat(last))}
five, five_open = collections.defaultdict(list), {}
for t, o, h, l, c in yahoo("QQQ", "5m", first, dt.date.fromisoformat(last)):
    if dt.time(9, 30) <= t.time() < dt.time(16, 0):
        five[t.date().isoformat()].append((t.hour * 60 + t.minute, h, l, c))
        five_open.setdefault(t.date().isoformat(), o)
# The public daily bar for the newest session can arrive with no close for hours after the
# bell. Build that day from its 5-minute bars and say so, never drop it.
for d in sorted(five):
    if d not in daily and len(five[d]) >= 40:
        daily[d] = (five_open[d], five[d][-1][3])
        print(f"   note: no daily bar for QQQ on {d} yet, built from {len(five[d])} five-minute bars")

status, rank = {}, {"COLLECTED": 5, "PARTIAL": 4, "INTERRUPTED": 3, "ABORTED": 2, "OPENED": 1}
for r in rows("live_lab_data/session_ledger.jsonl"):
    if r.get("date") in DAYS and rank.get(r.get("outcome"), 0) >= rank.get(status.get(r["date"]), 0):
        status[r["date"]] = r["outcome"]

setups, syms, exits = [], [], ["stop", "trail", "failed", "target", "time", "bars", "eod"]
def idx(lst, v):
    if v not in lst: lst.append(v)
    return lst.index(v)
trades, cost = [], [0.0, 0.0]
for arm, src in ((0, op_all), (1, sh_all)):
    for t in src:
        d = t["entry_ts"][:10]
        if d not in DAYS: continue
        trades.append([DAYS.index(d), arm, idx(setups, t["setup_id"]), idx(syms, t["symbol"]), 1 if t["direction"] == "short" else 0,
                       exits.index(reason(t["exit_reason"])), mins(t["entry_ts"]), mins(t["exit_ts"]), round(t["pnl_net"], 2)])
        if arm == 0:
            cost[0] += (t["entry_ask"] - t["entry_bid"]) * 100 * t.get("contracts", 1) + 2 * t.get("fee_per_contract_side", 0) * t.get("contracts", 1)
        else:
            cost[1] += t.get("entry_spread_bp", 0) * t.get("notional", 10000) / 1e4
ran = {DAYS[t[0]] for t in trades}
keys = sorted(daily)
days = []
for d in DAYS:
    prev = daily[[k for k in keys if k < d][-1]][1]
    o, c = daily[d]
    b = five.get(d, [])
    dd = dt.date.fromisoformat(d)
    days.append({"date": d, "label": dd.strftime("%a %-d %b"), "short": dd.strftime("%a %-d"), "ran": d in ran, "status": status.get(d),
                 "prev": round(prev, 2), "open": round(o, 2), "close": round(c, 2), "gap": round(100 * (o / prev - 1), 2), "oc": round(100 * (c / o - 1), 2),
                 "hi": round(max([x[1] for x in b] + [o, c]), 2), "lo": round(min([x[2] for x in b] + [o, c]), 2),
                 "px": [[m, round(c5, 3)] for m, h, l, c5 in b]})
sess = sorted({t["entry_ts"][:10] for t in op_all + sh_all} | set(DAYS))
ctx = []
for d in sess:
    if d not in daily:
        print(f"   WARNING: {d} left out of the whole-record chart, no QQQ price for it")
        continue
    v = [0.0, 0.0, 0.0, 0.0]
    for arm, src in ((0, op_all), (1, sh_all)):
        for t in src:
            if t["entry_ts"][:10] == d:
                v[arm * 2 + (0 if t["direction"] == "short" else 1)] += t["pnl_net"]
    ctx.append([d, round(daily[d][1], 2)] + [round(x, 2) for x in v])
replay = {}
B = Path("live_lab_backfill/lost_2026-11-30")
if "2026-11-30" in DAYS and B.exists():
    ro = [t for t in rows(B / "options" / "trades.jsonl") if t["arm"] == "ATM"]; rs = rows(B / "shares" / "trades.jsonl")
    replay["2026-11-30"] = {"opt": round(sum(t["pnl_net"] for t in ro), 2), "sh": round(sum(t["pnl_net"] for t in rs), 2)}
data = {"days": days, "setups": setups, "syms": syms, "exits": exits, "trades": trades, "ctx": ctx, "replay": replay, "first": DAYS[0],
        "as_of": last, "cost": [round(cost[0]), round(cost[1])], "artifact_1127": 3885 if "2026-11-27" in DAYS else 0,
        "built": dt.datetime.now(ET).strftime("%-d %b %Y %H:%M ET")}
tpl = (HERE / "template.html").read_text(encoding="utf-8")
assert tpl.count("/*DATA*/") == 1, "template.html lost its data marker"
OUT.write_text(tpl.replace("/*DATA*/", json.dumps(data, separators=(",", ":"))), encoding="utf-8")
tot = collections.defaultdict(float)
for t in trades: tot[(t[1], t[4])] += t[8]
print("window", DAYS[0], "->", DAYS[-1], "| ran", sum(x["ran"] for x in days), "of", len(days), "| status", status)
for x in days: print("  ", x["date"], x["status"], "ran" if x["ran"] else "NOT RUN", "QQQ", x["prev"], "->", x["open"], "->", x["close"], f"gap {x['gap']:+.2f}% oc {x['oc']:+.2f}%", "bars", len(x["px"]))
print("trades", len(trades), "bytes", len(json.dumps(data, separators=(",", ":"))), "| est cost opt/sh", data["cost"])
print("opt long/short", round(tot[(0,0)],2), round(tot[(0,1)],2), "| sh long/short", round(tot[(1,0)],2), round(tot[(1,1)],2), "| total", round(sum(tot.values()),2))
per = collections.defaultdict(lambda: [0.0, 0.0])
for t in trades: per[DAYS[t[0]]][t[1]] += t[8]
for d in DAYS: print("  ", d, "options", round(per[d][0]), "shares", round(per[d][1]), "net", round(sum(per[d])))
