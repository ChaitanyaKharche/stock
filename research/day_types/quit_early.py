"""Would quitting early have helped the lab? Descriptive, read after the fact, not audited.

    python research/day_types/quit_early.py

The lab's running total on the pages is BOOKED: a trade counts when it closes. Winners
close late, so the booked line hides a morning peak. Here the shares arm is MARKED:
open positions are priced at public 5-minute closes. Open options cannot be priced
(no option quotes outside the laptop), so an option counts when it closes.

A "quit" rule here means: shares are closed at the 5-minute mark (half the entry spread
charged), options take no new entry and the open ones run to their normal exit.

Public 5-minute bars reach back 60 days only, so the bars used on 2026-12-12 are saved
next to this file (bars_5m.json.gz, 2026-10-16 to 2026-12-11, 38 sessions).
"""
import bisect
import collections
import datetime as dt
import gzip
import json
import statistics as st
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ET = ZoneInfo("America/New_York")
BARS = HERE / "bars_5m.json.gz"
FIRST, LAST = dt.date(2026, 10, 15), dt.date(2026, 12, 11)
SYMBOLS = ["SPY", "QQQ", "IWM", "DIA", "XLK", "XLY", "XLI", "XLV", "XLP", "XLE", "XLF",
           "NVDA", "AAPL", "GOOGL", "WMT"]


def rows(path):
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def minute(ts):
    return int(ts[11:13]) * 60 + int(ts[14:16]) + int(ts[17:19]) / 60


def hm(m):
    return f"{int(m) // 60:02d}:{int(m) % 60:02d}"


def fetch(symbol):
    p1 = int(dt.datetime.combine(FIRST, dt.time(4, 0), ET).timestamp())
    p2 = int(dt.datetime.combine(LAST, dt.time(20, 0), ET).timestamp())
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
           f"?interval=5m&period1={p1}&period2={p2}&includePrePost=false")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    res = json.loads(urllib.request.urlopen(req, timeout=30).read())["chart"]["result"][0]
    close = res["indicators"]["quote"][0]["close"]
    out = collections.defaultdict(list)
    for i, ts in enumerate(res.get("timestamp") or []):
        t = dt.datetime.fromtimestamp(ts, ET)
        if close[i] is not None and dt.time(9, 30) <= t.time() < dt.time(16, 0):
            out[t.date().isoformat()].append([t.hour * 60 + t.minute + 5, round(close[i], 4)])   # time the bar closed
    return out


def bars():
    if BARS.exists():
        return json.loads(gzip.decompress(BARS.read_bytes()))
    data = {s: fetch(s) for s in SYMBOLS}
    BARS.write_bytes(gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0))
    return data


def rank(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0] * len(v)
    for k, i in enumerate(order):
        r[i] = k
    return r


def corr(x, y):
    mx, my = st.mean(x), st.mean(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (
        sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)) ** 0.5


def main():
    px = bars()
    lab = ROOT / "live_lab_data"
    shares = [t for t in rows(lab / "shares" / "trades.jsonl") if "exit_ts" in t]
    options = [t for t in rows(lab / "trades.jsonl") if t.get("arm") == "ATM" and "exit_ts" in t]
    days = [d for d in sorted(px["SPY"]) if any(t["entry_ts"][:10] == d for t in shares)]

    def closed_at(t, d):
        return minute(t["exit_ts"]) if t["exit_ts"][:10] == d else 960.0

    def mark(t, d, m):
        b = px[t["symbol"]].get(d) or []
        k = bisect.bisect_right([q[0] for q in b], m) - 1
        if k < 0:
            return 0.0
        return t["shares"] * (b[k][1] - t["entry_px"]) * (1 if t["direction"] == "long" else -1)

    S = {d: [t for t in shares if t["entry_ts"][:10] == d] for d in days}
    O = {d: [t for t in options if t["entry_ts"][:10] == d] for d in days}
    hold = {d: sum(t["pnl_net"] for t in S[d] + O[d]) for d in days}
    curve = {}
    for d in days:
        c = []
        for m, _ in px["SPY"][d]:
            eq = sum(t["pnl_net"] for t in O[d] if closed_at(t, d) <= m)
            for t in S[d]:
                if closed_at(t, d) <= m:
                    eq += t["pnl_net"]
                elif minute(t["entry_ts"]) <= m:
                    eq += mark(t, d, m)
            c.append((m, eq))
        curve[d] = c

    def quit_at(d, m):
        tot = sum(t["pnl_net"] for t in O[d] if minute(t["entry_ts"]) <= m)
        for t in S[d]:
            if closed_at(t, d) <= m:
                tot += t["pnl_net"]
            elif minute(t["entry_ts"]) <= m:
                tot += mark(t, d, m) - t["notional"] * t.get("entry_spread_bp", 0) / 2e4
        return tot

    top3 = sorted(days, key=lambda d: -hold[d])[:3]
    print(f"{len(days)} sessions, {days[0]} to {days[-1]}. Shares marked every 5 minutes, options booked.")
    print("\n1. up at some point, then where the day ended")
    for x in (500, 1000, 2000):
        g = [d for d in days if max(e for _, e in curve[d]) >= x]
        print(f"  up ${x:,}+ at some point on {len(g)} days: finished down on {sum(hold[d] < 0 for d in g)}, "
              f"below -$1,000 on {sum(hold[d] < -1000 for d in g)}; those days ended at {sum(hold[d] for d in g):+,.0f} in total")
    for d in days:
        m, e = max(curve[d], key=lambda c: c[1])
        if e >= 1000 and hold[d] < 0:
            print(f"    {d}  peak {e:+7,.0f} at {hm(m)}  finished {hold[d]:+7,.0f}")

    print("\n2. quit rules against holding")
    print(f"  {'hold (what the lab does)':30s} total {sum(hold.values()):+9,.0f}  up {sum(v > 0 for v in hold.values()):2d}/{len(days)}"
          f"  median day {st.median(hold.values()):+7,.0f}  without the 3 biggest days {sum(hold[d] for d in days if d not in top3):+9,.0f}")
    rules = [(f"quit the first time up ${x:,}", (lambda c, x=x: next((m for m, e in c if e >= x), None))) for x in (500, 1000, 2000, 3000)]
    rules += [(f"quit at {hm(m)}", (lambda c, m=m: m)) for m in (660, 720, 780)]
    for name, trig in rules:
        v, better, worse = {}, 0, 0
        for d in days:
            m = trig(curve[d])
            v[d] = hold[d] if m is None else quit_at(d, m)
            better += v[d] > hold[d] + 1
            worse += v[d] < hold[d] - 1
        print(f"  {name:30s} total {sum(v.values()):+9,.0f}  up {sum(x > 0 for x in v.values()):2d}/{len(days)}"
              f"  median day {st.median(v.values()):+7,.0f}  without the 3 biggest days {sum(v[d] for d in days if d not in top3):+9,.0f}"
              f"  better on {better}, worse on {worse}; the 3 biggest give {sum(v[d] for d in top3):+8,.0f} not {sum(hold[d] for d in top3):+8,.0f}")

    print("\n3. does being ahead in the morning say anything about the rest of the day?")
    for m in (600, 660, 720):
        at = [dict(curve[d]).get(m, 0.0) for d in days]
        rest = [hold[d] - a for d, a in zip(days, at)]
        up = [r for a, r in zip(at, rest) if a > 0]
        dn = [r for a, r in zip(at, rest) if a <= 0]
        print(f"  {hm(m)}: ahead on {len(up)} days, rest of day median {st.median(up):+7,.0f}, better on {sum(r > 0 for r in up)}; "
              f"behind on {len(dn)}, rest of day median {st.median(dn):+7,.0f}, better on {sum(r > 0 for r in dn)}; "
              f"rank correlation {corr(rank(at), rank(rest)):+.2f} (noise at {len(days)} days is about {1 / (len(days) - 1) ** 0.5:.2f})")
    print("\n4. the three biggest days through the morning")
    for d in top3:
        c = dict(curve[d])
        print(f"  {d}  10:00 {c.get(600, 0):+8,.0f}  11:00 {c.get(660, 0):+8,.0f}  12:00 {c.get(720, 0):+8,.0f}  finished {hold[d]:+8,.0f}")


if __name__ == "__main__":
    main()
