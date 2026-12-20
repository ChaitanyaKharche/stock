"""The last two weeks of the paper lab, read from its public record at view time.

The lab commits its trade files to the public GitHub repository at the end of every session.
This module downloads those two files (11 MB of JSON lines, about 1.7 MB on the wire because
the host compresses them), keeps the last ten trading days, and works out where the money
went. Nothing is uploaded to this Space each day and nothing runs on the trading machine
for it: the lab's own push is the update.

A byte-range request for only the end of each file was tried first and dropped: the host
applies ranges to the COMPRESSED file, so the "size" it reports (758 KB for a 5.6 MB file)
is not a position in the text. Measured 2026-12-06. The whole file is small enough.

No Streamlit in here, and the network call is passed in, so every number can be tested
offline (trade_analysis/space_feed_test.py). It shares no code with the lab.

What it will and will not say. It DESCRIBES: which side, which hour, which kind of exit
the profit or loss sat in. It never recommends anything, and it says so on the page: ten
sessions cannot judge a setup, and the forward test it describes is frozen.
"""
from __future__ import annotations

import datetime as dt
import json

RAW = "https://raw.githubusercontent.com/ChaitanyaKharche/stock/main/live_lab_data/"
FILES = {"options": "trades.jsonl", "shares": "shares/trades.jsonl"}
LEDGER = "session_ledger.jsonl"
N_SESSIONS = 10                     # two trading weeks
STOP_EXITS = ("stop", "trail", "failed")
EXIT_LABEL = {"stop": "Stopped out", "trail": "Trailing stop", "failed": "Break failed (six lines)",
              "target": "Hit its target", "time": "Time limit", "bars": "Bar limit",
              "eod": "Held to the close"}


class FeedError(RuntimeError):
    """The record could not be read. The page shows this instead of a stale or empty chart."""


# ------------------------------------------------------------------ reading the record

def _default_get(url: str):
    import requests
    r = requests.get(url, timeout=45)           # gzip on the wire, decoded here
    return r.status_code, r.content


def fetch_rows(url: str, get=_default_get) -> list[dict]:
    """Every parseable row of a JSONL file. A torn or half-written line is skipped."""
    status, body = get(url)
    if status != 200:
        raise FeedError(f"{url} answered HTTP {status}")
    rows = []
    for line in body.split(b"\n"):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def _minute(ts: str) -> int:
    return int(ts[11:13]) * 60 + int(ts[14:16])


def _why(reason) -> str:
    r = str(reason).split("_after_close")[0].split("_stale")[0].split("_estimate")[0]
    return {"trail_imb": "trail"}.get(r, r)


def normalise(arm: str, t: dict) -> dict | None:
    """One trade row -> the few fields the page uses. Options: the main strike only."""
    if "entry_ts" not in t or "exit_ts" not in t or t.get("pnl_net") is None:
        return None
    if arm == "options" and t.get("arm") != "ATM":
        return None
    return {"day": t["entry_ts"][:10], "arm": arm, "setup": t.get("setup_id") or "?",
            "symbol": t.get("symbol") or "?", "side": "short" if t.get("direction") == "short" else "long",
            "entry_min": _minute(t["entry_ts"]), "exit_min": _minute(t["exit_ts"]),
            "pnl": float(t["pnl_net"]), "why": _why(t.get("exit_reason"))}


def _weekday_session(d: dt.date) -> bool:
    return d.weekday() < 5


def window(last: dt.date, n: int, is_session=_weekday_session) -> list[str]:
    """The `n` trading days ending at `last`, oldest first. A day the lab did not run is
    still in the window: a hole in the record is shown, not skipped."""
    out, d, guard = [], last, 0
    while len(out) < n and guard < 60:
        if is_session(d):
            out.append(d.isoformat())
        d -= dt.timedelta(days=1)
        guard += 1
    return out[::-1]


def load(n_sessions: int = N_SESSIONS, get=_default_get, is_session=_weekday_session,
         base: str = RAW) -> dict:
    """-> {"days", "rows" (the window), "all" (every trade), "status" (window days),
    "ledger" (every day the lab's own ledger labels), "as_of"}."""
    every = []
    for arm, name in FILES.items():
        for t in fetch_rows(base + name, get):
            r = normalise(arm, t)
            if r:
                every.append(r)
    if not every:
        raise FeedError("the record has no trades in it")
    last = max(r["day"] for r in every)
    days = window(dt.date.fromisoformat(last), n_sessions, is_session)
    rows = sorted((r for r in every if r["day"] in days), key=lambda r: (r["day"], r["exit_min"]))
    ledger = {}
    try:
        rank = {"COLLECTED": 5, "PARTIAL": 4, "INTERRUPTED": 3, "ABORTED": 2, "OPENED": 1}
        for r in fetch_rows(base + LEDGER, get):
            d, o = r.get("date"), r.get("outcome")
            if d and o in rank and rank[o] >= rank.get(ledger.get(d), 0):
                ledger[d] = o
    except FeedError:
        pass                                    # the labels are a nicety; the trades are the page
    status = {d: o for d, o in ledger.items() if d in days}
    return {"days": days, "rows": rows, "all": every, "status": status, "ledger": ledger, "as_of": last}


def record(feed: dict) -> dict:
    """The whole record in a few counts, for the top of the page. A session is a day with at
    least one closed trade. The labels are the lab's own ledger's (its best state for the
    day); a day the ledger does not label is counted as unlabelled, never as a full day."""
    days = sorted({r["day"] for r in feed["all"]})
    led = feed.get("ledger") or {}
    label = [led.get(d) for d in days]
    return {"sessions": len(days), "trades": len(feed["all"]), "first": days[0], "last": days[-1],
            "full": label.count("COLLECTED"), "partial": label.count("PARTIAL"),
            "cut_short": label.count("INTERRUPTED"),
            "unlabelled": sum(x not in ("COLLECTED", "PARTIAL", "INTERRUPTED") for x in label),
            "last_status": led.get(days[-1]),
            "not_traded": sorted(d for d, o in led.items() if o == "ABORTED" and d not in set(days))}


# ------------------------------------------------------------------ where the money went

def split(rows) -> dict:
    o = {"short": 0.0, "long": 0.0, "n_short": 0, "n_long": 0, "w_short": 0, "w_long": 0}
    for r in rows:
        o[r["side"]] += r["pnl"]
        o["n_" + r["side"]] += 1
        o["w_" + r["side"]] += r["pnl"] > 0
    o["net"], o["n"] = o["short"] + o["long"], o["n_short"] + o["n_long"]
    return o


def pick(rows, arm: str = "both"):
    return rows if arm == "both" else [r for r in rows if r["arm"] == arm]


def by_day(feed: dict, arm: str = "both") -> list[dict]:
    rows = pick(feed["rows"], arm)
    out = []
    for d in feed["days"]:
        s = split([r for r in rows if r["day"] == d])
        out.append({"day": d, "ran": s["n"] > 0, "status": feed["status"].get(d), **s})
    return out


def breakdown(rows, dim: str) -> list[dict]:
    """Net by `dim` (setup, exit, time, symbol), each split into shorts and longs."""
    def key(r):
        if dim == "setup":
            return r["setup"]
        if dim == "symbol":
            return r["symbol"]
        if dim == "exit":
            return EXIT_LABEL.get(r["why"], r["why"])
        m = r["entry_min"] // 30 * 30
        return f"{m // 60:02d}:{m % 60:02d} to {(m + 30) // 60:02d}:{(m + 30) % 60:02d}"
    groups: dict[str, list] = {}
    for r in rows:
        groups.setdefault(key(r), []).append(r)
    out = [{"key": k, **split(v)} for k, v in groups.items()]
    out.sort(key=(lambda x: x["key"]) if dim == "time" else (lambda x: x["net"]))
    return out


def running(feed: dict, arm: str = "both", step: int = 5) -> list[dict]:
    """Banked profit and loss, added up as trades close, in `step`-minute slots across the
    whole window. slot = day index * slots per day + slot within the day."""
    rows, per = pick(feed["rows"], arm), 390 // step
    cum = {"short": 0.0, "long": 0.0}
    out = []
    for i, d in enumerate(feed["days"]):
        add = {"short": [0.0] * per, "long": [0.0] * per}
        for r in rows:
            if r["day"] == d:
                j = min(per - 1, max(0, (r["exit_min"] - 570) // step))
                add[r["side"]][j] += r["pnl"]
        for j in range(per):
            cum["short"] += add["short"][j]
            cum["long"] += add["long"][j]
            out.append({"slot": i * per + j + 1, "day": d, "minute": 570 + step * (j + 1),
                        "short": cum["short"], "long": cum["long"], "net": cum["short"] + cum["long"]})
    return out


def money(v: float) -> str:
    r = round(v)
    return "$0" if r == 0 else ("−$" if r < 0 else "+$") + f"{abs(r):,}"


def plain(v: float) -> str:
    return f"${abs(round(v)):,}"


def md(text: str) -> str:
    """Escape dollar signs for Streamlit markdown, which reads a pair of them as maths and
    garbles the words in between. Safe to apply twice."""
    return text.replace("\\$", "$").replace("$", "\\$")


def made_or_lost(v: float) -> str:
    return f"made {plain(v)}" if round(v) > 0 else f"lost {plain(v)}" if round(v) < 0 else "broke even"


def statements(feed: dict, arm: str = "both") -> list[str]:
    """Plain sentences built from fixed templates. Each one states a split of the same
    total; none of them is a reason on its own, and none recommends anything."""
    rows = pick(feed["rows"], arm)
    if not rows:
        return ["No trades in this window."]
    s, days = split(rows), [d for d in by_day(feed, arm) if d["ran"]]
    early = split([r for r in rows if r["entry_min"] < 600])
    late = split([r for r in rows if r["entry_min"] >= 600])
    stopped = [r for r in rows if r["why"] in STOP_EXITS]
    kept = [r for r in rows if r["why"] in ("target", "eod")]
    best, worst = max(days, key=lambda d: d["net"]), min(days, key=lambda d: d["net"])
    pct = lambda w, n: f"{round(100 * w / n)}%" if n else "none"                 # noqa: E731
    lab = lambda d: dt.date.fromisoformat(d).strftime("%a %-d %b")              # noqa: E731
    out = [
        f"**By side.** Shorts (bets that a price falls) {made_or_lost(s['short'])} on "
        f"{s['n_short']:,} trades, {pct(s['w_short'], s['n_short'])} of them winners. Longs "
        f"{made_or_lost(s['long'])} on {s['n_long']:,} trades, {pct(s['w_long'], s['n_long'])} winners.",
        f"**By time opened.** Trades opened before 10:00 {made_or_lost(early['net'])} "
        f"({early['n']:,} trades). Trades opened later {made_or_lost(late['net'])} ({late['n']:,}).",
        f"**By how they closed.** {len(stopped):,} trades ended on a stop, the price at which a "
        f"trade gives up: {money(sum(r['pnl'] for r in stopped))}. {len(kept):,} reached their "
        f"target or ran to the close: {money(sum(r['pnl'] for r in kept))}.",
        f"**By day.** Best session {lab(best['day'])} at {money(best['net'])}, worst "
        f"{lab(worst['day'])} at {money(worst['net'])}. {sum(d['net'] > 0 for d in days)} of "
        f"{len(days)} sessions finished up.",
    ]
    missing = [d["day"] for d in by_day(feed, arm) if not d["ran"]]
    if missing:
        out.append("**Not run.** " + ", ".join(lab(d) for d in missing) + ": no trades were "
                   "recorded. A hole in the record is shown, never skipped.")
    return out


def biggest_piece(feed: dict, arm: str = "both") -> str:
    """The single largest slice of the result among side x before/after 10:00. Stated as a
    size, not as a cause."""
    rows = pick(feed["rows"], arm)
    cells = {}
    for r in rows:
        k = (r["side"], "before 10:00" if r["entry_min"] < 600 else "after 10:00")
        cells[k] = cells.get(k, 0.0) + r["pnl"]
    if not cells:
        return ""
    (side, when), v = max(cells.items(), key=lambda kv: abs(kv[1]))
    return f"The largest single piece is {side}s opened {when}: {money(v)}."


def before_window(feed: dict, arm: str = "both") -> dict | None:
    """The same side split over every session BEFORE the window, so two weeks are never
    read on their own."""
    rows = [r for r in pick(feed["all"], arm) if r["day"] < feed["days"][0]]
    if not rows:
        return None
    s = split(rows)
    s["sessions"], s["first"] = len({r["day"] for r in rows}), min(r["day"] for r in rows)
    return s
