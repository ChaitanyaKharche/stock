"""Record the 15-minute BTC market: one poll every few seconds, append-only files.

    python -m trade_analysis.btc15.recorder                # until Ctrl+C
    python -m trade_analysis.btc15.recorder --minutes 60
    python -m trade_analysis.btc15.recorder --status       # what was recorded and what is missing

Files, under `btc15_data/` unless --out says otherwise:
    quotes-YYYY-MM-DD.jsonl   one row per open market per poll (UTC date)
    settlements.jsonl         one row per market: target, final value, result
    events.jsonl              start, stop, gap, resumed, clock_skew, error ...

WHAT THIS IS BUILT AROUND: a recorder that fails quietly produces a clean-looking file that
measured nothing. So a network failure writes a `gap` row and the return writes how long it
lasted; a bad quote is kept and flagged; a restart asks again for every result it does not
have; and `--status` counts what SHOULD be there from the clock, never from what was seen.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
import uuid
from pathlib import Path

from . import feed

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "btc15_data"
WINDOW = 900                      # seconds; markets open on the quarter hour, UTC
MAX_SKEW = 5.0                    # seconds this clock may differ from the server's
SETTLE_GRACE = 10.0               # wait this long after the close before asking for a result
SETTLE_GIVE_UP = 24 * 3600.0
HOLE = 60.0                       # a window with a silence longer than this is not complete
SCHEDULE_EVERY = 300.0            # re-read the list of markets this often, and whenever none is open


def safe_out(out) -> Path:
    p = Path(out).resolve()
    if "live_lab_data" in p.parts:
        raise ValueError("refusing to write under live_lab_data: that is the frozen lab's record")
    return p


def hold_lock(out):
    """One recorder per folder. Returns an open handle to keep, or None if another process
    already holds it. Two recorders on one folder would double every row."""
    out = safe_out(out)
    out.mkdir(parents=True, exist_ok=True)
    fh = open(out / "recorder.lock", "a+", encoding="utf-8")
    try:
        if os.name == "nt":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return None
    return fh


def read_rows(path):
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue                       # a half-written last line
    except FileNotFoundError:
        return


class Recorder:
    def __init__(self, out=DEFAULT_OUT, every: float = 5.0, spot: bool = True,
                 fetch=feed.get_json, now=lambda: dt.datetime.now(feed.UTC)):
        self.out = safe_out(out)
        self.out.mkdir(parents=True, exist_ok=True)
        ignore = self.out / ".gitignore"
        if not ignore.exists():
            ignore.write_text("*\n", encoding="utf-8")
        self.every, self.spot, self.fetch, self.now = every, spot, fetch, now
        self.run_id = uuid.uuid4().hex[:8]
        self.gap_since = None
        self.state = {}                            # kind -> last value, so an event is written on change
        self.pending, self.next_try, self.settled = {}, {}, set()
        self.sched, self.sched_at = {}, None       # ticker -> market_meta, and when it was last read
        self.sched_retry = self.target_retry = dt.datetime.min.replace(tzinfo=feed.UTC)
        self._recover()

    # ---------------------------------------------------------------- writing

    def _append(self, name: str, row: dict) -> None:
        with open(self.out / name, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({**row, "run": self.run_id}, separators=(",", ":")) + "\n")

    def event(self, kind: str, **kw) -> None:
        self._append("events.jsonl", {"kind": kind, "ts": feed.stamp(self.now()), **kw})

    def _change(self, key: str, value, kind: str, **kw) -> None:
        if self.state.get(key) != value:
            self.state[key] = value
            self.event(kind, **kw)

    def _recover(self) -> None:
        """A restart must not lose a result: every recorded market without one is asked for again."""
        self.settled = {r.get("ticker") for r in read_rows(self.out / "settlements.jsonl")}
        cutoff = self.now() - dt.timedelta(seconds=SETTLE_GIVE_UP)
        for path in sorted(self.out.glob("quotes-*.jsonl"))[-3:]:
            for r in read_rows(path):
                closes = feed.parse_time(r.get("close"))
                if r.get("ticker") and closes and closes >= cutoff and r["ticker"] not in self.settled:
                    self.pending[r["ticker"]] = closes

    # ---------------------------------------------------------------- one poll

    def _open_market(self, now: dt.datetime):
        """The market whose quarter hour `now` is in. Reads the list only when it has to."""
        def find():
            return next((m for m in self.sched.values() if m["open"] <= now < m["close"]), None)
        cur = find()
        stale = self.sched_at is None or (now - self.sched_at).total_seconds() > SCHEDULE_EVERY
        if (cur is None or stale) and now >= self.sched_retry:
            self.sched_retry = now + dt.timedelta(seconds=10)
            try:
                body, _ = self.fetch(feed.schedule_url(now))
                metas = [feed.market_meta(m) for m in body["markets"]]
            except Exception:                      # noqa: BLE001
                if cur is None:
                    raise                          # no market known and no list: that is a gap
                return cur                         # a refresh that failed; the known market stands
            for meta in filter(None, metas):
                old = self.sched.get(meta["ticker"])
                if old and meta["target"] is None:
                    meta["target"] = old["target"]
                self.sched[meta["ticker"]] = meta
            self.sched = {t: m for t, m in self.sched.items()
                          if (now - m["close"]).total_seconds() < 3600}
            self.sched_at = now
            cur = find()
        return cur

    def _target(self, cur: dict, now: dt.datetime) -> None:
        """The target price is published a few seconds after the open. Ask until it is there."""
        if now < self.target_retry:
            return
        self.target_retry = now + dt.timedelta(seconds=5)
        try:
            body, _ = self.fetch(feed.market_url(cur["ticker"]))
            cur["target"] = feed.num(body["market"].get("floor_strike"))
        except Exception:                          # noqa: BLE001 -- the row is flagged no_target
            pass

    def step(self) -> int:
        """One poll. Returns the number of quote rows written. Never raises on a bad network."""
        started = self.now()
        try:
            cur = self._open_market(started)
            if cur is not None:
                body, headers = self.fetch(feed.book_url(cur["ticker"]))
                book = body["orderbook_fp"]        # a changed reply shape must be loud, not empty
                if not isinstance(book, dict):
                    raise ValueError("the order book reply has changed shape")
        except Exception as exc:                   # noqa: BLE001
            if self.gap_since is None:
                self.gap_since = started
                self.event("gap", error=repr(exc)[:300])
            return 0
        fetched = self.now()
        if self.gap_since is not None:
            self.event("resumed", gap_seconds=round((fetched - self.gap_since).total_seconds(), 1))
            self.gap_since = None
        self._change("empty", cur is None, "no_open_market" if cur is None else "market_open")
        if cur is None:
            self._settle(fetched)
            return 0
        skew = feed.skew_seconds(fetched, headers)
        if skew is not None:
            bad = abs(skew) > MAX_SKEW
            self._change("skew", bad, "clock_skew" if bad else "clock_ok", skew_seconds=skew)
        if cur["target"] is None:
            self._target(cur, fetched)
        row = feed.quote_row(cur, book, fetched, headers)
        row["skew_s"] = skew
        if self.spot:
            row.update(self._spot())
            if row.get("spot_bid") is None:
                row["flags"].append("no_spot")
        self._append(f"quotes-{fetched:%Y-%m-%d}.jsonl", row)
        if cur["ticker"] not in self.settled:
            self.pending[cur["ticker"]] = cur["close"]
        self._settle(fetched)
        return 1

    def _spot(self) -> dict:
        try:
            body, _ = self.fetch(feed.SPOT_URL)
        except Exception:                          # noqa: BLE001 -- the row is flagged no_spot
            body = None
        return feed.spot_fields(body)

    def _settle(self, now: dt.datetime) -> None:
        asked = 0
        for ticker, closes in sorted(self.pending.items(), key=lambda kv: kv[1]):
            age = (now - closes).total_seconds()
            if age < SETTLE_GRACE or now < self.next_try.get(ticker, now) or asked >= 2:
                continue
            if age > SETTLE_GIVE_UP:
                self.event("settlement_missing", ticker=ticker)
                del self.pending[ticker]
                continue
            asked += 1
            try:
                body, _ = self.fetch(feed.market_url(ticker))
                row = feed.settlement_row(body["market"], self.now())
            except Exception:                      # noqa: BLE001 -- asked again later
                row = None
            if row is None:
                wait = 15 if age < 120 else 60 if age < 3600 else 600
                self.next_try[ticker] = now + dt.timedelta(seconds=wait)
                continue
            self._append("settlements.jsonl", row)
            self.settled.add(ticker)
            del self.pending[ticker]

    # ---------------------------------------------------------------- the loop

    def run(self, minutes: float | None = None, sleep=time.sleep) -> None:
        self.event("start", every=self.every, series=feed.SERIES,
                   spot=feed.SPOT_SOURCE if self.spot else None, pending_results=len(self.pending))
        end = None if minutes is None else time.monotonic() + minutes * 60.0
        try:
            while end is None or time.monotonic() < end:
                try:
                    self.step()
                    self._change("error", None, "error_cleared")
                except OSError:
                    raise                          # cannot write: nothing can be recorded, stop loudly
                except Exception as exc:           # noqa: BLE001 -- a bug must not end the record
                    self._change("error", repr(exc)[:300], "error", error=repr(exc)[:300])
                sleep(self.every - (time.time() % self.every))
        except KeyboardInterrupt:
            pass
        finally:
            self.event("stop")


# -------------------------------------------------------------------- what was recorded

def status(out=DEFAULT_OUT) -> dict:
    """Coverage, counted from the clock. A window nobody saw is MISSING, not absent."""
    out = Path(out)
    by_open, first, last = {}, None, None
    for path in sorted(out.glob("quotes-*.jsonl")):
        for r in read_rows(path):
            ts, opened = feed.parse_time(r.get("ts")), feed.parse_time(r.get("open"))
            if ts is None or opened is None:
                continue
            first = ts if first is None or ts < first else first
            last = ts if last is None or ts > last else last
            if opened <= ts < opened + dt.timedelta(seconds=WINDOW):
                by_open.setdefault(int(opened.timestamp()), []).append(ts.timestamp())
    settled = {}
    for r in read_rows(out / "settlements.jsonl"):
        opened = feed.parse_time(r.get("open"))
        if opened is not None:
            settled[int(opened.timestamp())] = r
    events = list(read_rows(out / "events.jsonl"))
    res = {"first": first, "last": last, "expected": 0, "complete": 0, "holed": [], "missing": [],
           "no_result": [], "results": len(settled), "polls": sum(len(v) for v in by_open.values()),
           "gaps": sum(e.get("kind") == "gap" for e in events),
           "gap_seconds": round(sum(e.get("gap_seconds") or 0 for e in events), 1),
           "errors": sum(e.get("kind") == "error" for e in events),
           "skew_events": sum(e.get("kind") == "clock_skew" for e in events),
           "flagged": {}}
    for path in sorted(out.glob("quotes-*.jsonl")):
        for r in read_rows(path):
            for f in r.get("flags") or []:
                res["flagged"][f] = res["flagged"].get(f, 0) + 1
    if first is None:
        return res
    # every quarter hour that lies wholly between the first and the last poll should be there
    k = -(-int(first.timestamp()) // WINDOW) * WINDOW
    while k + WINDOW <= last.timestamp():
        res["expected"] += 1
        label = feed.stamp(dt.datetime.fromtimestamp(k, feed.UTC))[:16] + "Z"
        polls = sorted(by_open.get(k, []))
        if not polls:
            res["missing"].append(label)
        else:
            edges = [k] + polls + [k + WINDOW]
            if max(b - a for a, b in zip(edges, edges[1:])) > HOLE:
                res["holed"].append(label)
            else:
                res["complete"] += 1
        if k not in settled and last.timestamp() - (k + WINDOW) > 120:
            res["no_result"].append(label)
        k += WINDOW
    return res


def print_status(out=DEFAULT_OUT) -> None:
    s = status(out)
    if s["first"] is None:
        print(f"nothing recorded in {out}")
        return
    print(f"recorded {feed.stamp(s['first'])[:19]}Z to {feed.stamp(s['last'])[:19]}Z, {s['polls']} polls")
    print(f"15-minute windows that should be there: {s['expected']}")
    print(f"  complete: {s['complete']}   with a silence over {HOLE:.0f} s: {len(s['holed'])}"
          f"   not seen at all: {len(s['missing'])}")
    print(f"  results recorded: {s['results']}   closed windows with no result yet: {len(s['no_result'])}")
    print(f"network gaps: {s['gaps']} ({s['gap_seconds']} s)   errors: {s['errors']}"
          f"   clock warnings: {s['skew_events']}")
    print(f"flagged quote rows: {s['flagged'] or 'none'}")
    for name in ("missing", "holed", "no_result"):
        if s[name]:
            print(f"  {name}: {', '.join(s[name][:12])}{' ...' if len(s[name]) > 12 else ''}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Record the 15-minute BTC up/down market (read-only).")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--every", type=float, default=5.0, help="seconds between polls")
    ap.add_argument("--minutes", type=float, default=None, help="stop after this long")
    ap.add_argument("--no-spot", action="store_true", help="do not fetch the BTC spot proxy")
    ap.add_argument("--status", action="store_true", help="print what was recorded and exit")
    a = ap.parse_args(argv)
    if a.status:
        print_status(a.out)
        return 0
    lock = hold_lock(a.out)
    if lock is None:
        print(f"[btc15] another recorder is already writing to {a.out}; not starting a second")
        return 3
    rec = Recorder(a.out, every=a.every, spot=not a.no_spot)
    print(f"[btc15] recording to {rec.out} every {a.every:g} s. Ctrl+C to stop.", flush=True)
    rec.run(a.minutes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
