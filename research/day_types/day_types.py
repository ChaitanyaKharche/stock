"""What kind of day pays the lab. Descriptive, read after the fact, not audited.

    python research/day_types/day_types.py

For every session in the lab's record: the day's paper result (both arms, options
main strike) next to how straight the day was. "Straight" is, for each of the 15
symbols the shares arm trades, |close - open| / (high - low) from public daily bars,
then the median across the 15. Near 1: prices went one way and closed at the far
end. Near 0: they travelled and came back.

This number is only known at the close. It describes the book. It is not a filter.
"""
import collections
import datetime as dt
import json
import statistics as st
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
ET = ZoneInfo("America/New_York")
SYMBOLS = ["SPY", "QQQ", "IWM", "DIA", "XLK", "XLY", "XLI", "XLV", "XLP", "XLE", "XLF",
           "NVDA", "AAPL", "GOOGL", "WMT"]
CUT = 0.45          # chosen on 2026-11-25..12-11, then read on the 60 sessions before


def rows(path):
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def chart(symbol, interval, first, last):
    p1 = int(dt.datetime.combine(first, dt.time(4, 0), ET).timestamp())
    p2 = int(dt.datetime.combine(last, dt.time(20, 0), ET).timestamp())
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
           f"?interval={interval}&period1={p1}&period2={p2}&includePrePost=false")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    res = json.loads(urllib.request.urlopen(req, timeout=30).read())["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    return [(dt.datetime.fromtimestamp(ts, ET), q["open"][i], q["high"][i], q["low"][i], q["close"][i])
            for i, ts in enumerate(res.get("timestamp") or [])]


def daily_bars(symbol, first, last):
    return {t.date().isoformat(): (o, h, l, c) for t, o, h, l, c in chart(symbol, "1d", first, last)
            if None not in (o, h, l, c)}


def bar_from_5m(symbol, day):
    """The day's open, high, low, close from 5-minute bars, or None. The public daily bar for
    the newest session can sit with no close for hours after the bell."""
    d = dt.date.fromisoformat(day)
    b = [x for x in chart(symbol, "5m", d, d)
         if dt.time(9, 30) <= x[0].time() < dt.time(16, 0) and None not in x[1:]]
    if len(b) < 40:
        return None
    return b[0][1], max(x[2] for x in b), min(x[3] for x in b), b[-1][4]


def sessions():
    net = collections.defaultdict(lambda: [0.0, 0.0])
    lab = ROOT / "live_lab_data"
    for t in rows(lab / "trades.jsonl"):
        if t.get("arm") == "ATM" and "exit_ts" in t:
            net[t["entry_ts"][:10]][0] += t["pnl_net"]
    for t in rows(lab / "shares" / "trades.jsonl"):
        if "exit_ts" in t:
            net[t["entry_ts"][:10]][1] += t["pnl_net"]
    days = sorted(net)
    first, last = dt.date.fromisoformat(days[0]), dt.date.fromisoformat(days[-1])
    bars = {s: daily_bars(s, first - dt.timedelta(days=5), last) for s in SYMBOLS}
    out = []
    for d in days:
        eff, move, up = [], [], 0
        missing = [s for s in SYMBOLS if d not in bars[s]]
        if missing and (last - dt.date.fromisoformat(d)).days < 55:     # 5-minute bars reach back 60 days
            for s in missing:
                b = bar_from_5m(s, d)
                if b:
                    bars[s][d] = b
            print(f"note: {d} had no daily bar for {len(missing)} symbols; built from 5-minute bars "
                  f"for {sum(d in bars[s] for s in missing)}")
        for s in SYMBOLS:
            if d not in bars[s]:
                continue
            o, h, l, c = bars[s][d]
            if h > l:
                eff.append(abs(c - o) / (h - l))
                move.append(abs(100 * (c / o - 1)))
                up += c > o
        if len(eff) < 12:
            print(f"WARNING: {d} DROPPED, prices for only {len(eff)} of 15 symbols")
            continue
        out.append({"date": d, "options": net[d][0], "shares": net[d][1], "net": sum(net[d]),
                    "straight": st.median(eff), "move": st.median(move), "same_way": max(up, len(eff) - up)})
    return out


def line(name, group):
    if not group:
        return
    n = [r["net"] for r in group]
    print(f"  {name:34s} {len(group):3d} days  {sum(x > 0 for x in n):2d} up  total {sum(n):+10,.0f}"
          f"  median {st.median(n):+8,.0f}  options {sum(r['options'] for r in group):+9,.0f}"
          f"  shares {sum(r['shares'] for r in group):+9,.0f}")


def main():
    R = sessions()
    print(f"{len(R)} sessions, {R[0]['date']} to {R[-1]['date']}; {sum(r['net'] > 0 for r in R)} up, "
          f"total {sum(r['net'] for r in R):+,.0f}")
    for label, group in (("whole record", R),
                         ("before 2026-11-25 (cut not chosen on these)", [r for r in R if r["date"] < "2026-11-25"]),
                         ("2026-11-25 on", [r for r in R if r["date"] >= "2026-11-25"])):
        print(label)
        line(f"straight (>= {CUT})", [r for r in group if r["straight"] >= CUT])
        line(f"back and forth (< {CUT})", [r for r in group if r["straight"] < CUT])
        s = sorted(r["straight"] for r in group)
        a, b = s[len(s) // 3], s[2 * len(s) // 3]
        line(f"least straight third (< {a:.2f})", [r for r in group if r["straight"] < a])
        line("middle third", [r for r in group if a <= r["straight"] < b])
        line(f"straightest third (>= {b:.2f})", [r for r in group if r["straight"] >= b])
    print("other cuts, whole record:")
    for cut in (0.35, 0.40, 0.50, 0.55):
        lo = [r["net"] for r in R if r["straight"] < cut]
        hi = [r["net"] for r in R if r["straight"] >= cut]
        print(f"  {cut:.2f}: below {sum(x > 0 for x in lo)}/{len(lo)} up, {sum(lo):+,.0f}"
              f"   at or above {sum(x > 0 for x in hi)}/{len(hi)} up, {sum(hi):+,.0f}")
    print("last 12 sessions:")
    for r in R[-12:]:
        print(f"  {r['date']}  net {r['net']:+8,.0f}  straight {r['straight']:.2f}  "
              f"median move {r['move']:.2f}%  {r['same_way']} of 15 the same way")


if __name__ == "__main__":
    main()
