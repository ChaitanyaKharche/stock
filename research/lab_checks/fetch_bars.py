"""Fetch public one-minute bars for one trading day, for check_fills.py.

    python research/lab_checks/fetch_bars.py OUT_DIR 2026-12-18 SPY,QQQ,IWM,DIA,XLK,XLY,XLI,XLV,XLP,XLE,XLF,NVDA,AAPL,GOOGL,WMT

Writes OUT_DIR/SYMBOL_DAY_1m.json. The source serves one-minute bars for about 30 days only,
so a day has to be checked within that time. OUT_DIR must exist; keep it outside the repo.
"""
import sys, json, time, datetime as dt, urllib.request, urllib.parse, os
from zoneinfo import ZoneInfo
out_dir, day = sys.argv[1], sys.argv[2]
symbols = sys.argv[3].split(",")
ET = ZoneInfo("America/New_York")
d = dt.date.fromisoformat(day)
p1 = int(dt.datetime.combine(d, dt.time(9, 30), ET).timestamp())
p2 = int(dt.datetime.combine(d, dt.time(16, 0), ET).timestamp())
ctx = None
for sym in symbols:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(sym)}?interval=1m&period1={p1}&period2={p2}&includePrePost=false"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            raw = urllib.request.urlopen(req, timeout=25).read()
            j = json.loads(raw)
            r = j["chart"]["result"][0]
            q = r["indicators"]["quote"][0]
            bars = []
            for i, ts in enumerate(r.get("timestamp") or []):
                o, h, l, c, v = (q[k][i] for k in ("open", "high", "low", "close", "volume"))
                if None in (o, h, l, c):
                    continue
                t = dt.datetime.fromtimestamp(ts, ET)
                if t.date() != d:
                    continue
                bars.append([t.strftime("%H:%M"), round(o, 4), round(h, 4), round(l, 4), round(c, 4), int(v or 0)])
            json.dump({"symbol": sym, "day": day, "source": "Yahoo Finance chart API, 1-minute bars", "bars": bars},
                      open(os.path.join(out_dir, f"{sym}_{day}_1m.json"), "w"))
            print(sym, len(bars), bars[0][:5] if bars else None, bars[-1][:5] if bars else None)
            break
        except Exception as e:
            print(sym, "attempt", attempt, repr(e)[:120]); time.sleep(1.5 * (attempt + 1))
    time.sleep(0.4)
