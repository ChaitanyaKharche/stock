"""LIVE SCREEN -- a local, read-only view of the lab while it trades.

    python -m trade_analysis.live_lab.live_screen             # then open http://127.0.0.1:8765
    python -m trade_analysis.live_lab.live_screen --check     # prove reading cannot block the lab
    python -m trade_analysis.live_lab.live_screen --no-prices # no outside requests at all

It draws today's session from the lab's own files: closed trades, open positions, the
running profit and loss, the last sessions. Any recorded day can be replayed.

THE ONE WAY THIS COULD HURT THE LAB, AND WHY IT CANNOT
-----------------------------------------------------
Both arms rewrite `positions_open.json` after every tick and `signals.jsonl` at start, with
`os.replace`. On Windows a file that another process holds open the ordinary way cannot be
replaced: the lab's `os.replace` would raise PermissionError, outside the tick's try/except,
and the arm would die. A dashboard that crashes the frozen forward test it is watching
would be the worst bug in this project.

So nothing here opens a lab file the ordinary way. `open_shared` asks Windows for a handle
that shares read, write AND delete, which is what lets another process replace the file
underneath it. `self_check` proves that on the machine it runs on, with a throwaway file in
the system temp folder, and the server refuses to start if the proof fails. It also never
reads `positions_open.json` at all: open positions are worked out from the append-only
files instead.

Everything else it promises:
  * READ ONLY. It never writes, creates or deletes anything under the lab directory, never
    builds a LabStore, never takes a lock.
  * It never talks to the Theta Terminal. The lab has four concurrent requests and needs
    all of them. The price line comes from public minute bars, clearly labelled, and is
    off with --no-prices.
  * It listens on 127.0.0.1 only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from zoneinfo import ZoneInfo

from .clock import eod_flat, now_et, session_close

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LAB = ROOT / "live_lab_data"
PAGE = Path(__file__).with_name("live_screen.html")
ET = ZoneInfo("America/New_York")
PRICE_SYMBOLS = ("QQQ", "SPY")
PRICE_TTL_SEC = 60.0
RANK = {"COLLECTED": 5, "PARTIAL": 4, "INTERRUPTED": 3, "ABORTED": 2, "OPENED": 1}


# ------------------------------------------------------------------ reading without blocking

def open_shared(path):
    """Open `path` for reading in a way that lets another process replace or delete it."""
    if os.name != "nt":
        return open(path, "rb")          # POSIX: an open file never blocks a rename
    import ctypes
    import msvcrt
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    k32.CreateFileW.restype = wintypes.HANDLE
    GENERIC_READ, OPEN_EXISTING, NORMAL = 0x80000000, 3, 0x80
    SHARE_READ_WRITE_DELETE = 0x1 | 0x2 | 0x4
    h = k32.CreateFileW(str(path), GENERIC_READ, SHARE_READ_WRITE_DELETE, None, OPEN_EXISTING,
                        NORMAL, None)
    if h is None or h == ctypes.c_void_p(-1).value:
        err = ctypes.get_last_error()
        if err in (2, 3):
            raise FileNotFoundError(str(path))
        raise OSError(err, f"CreateFileW failed for {path}")
    try:
        fd = msvcrt.open_osfhandle(h, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    except Exception:
        k32.CloseHandle(wintypes.HANDLE(h))
        raise
    return os.fdopen(fd, "rb")


def self_check() -> tuple[bool, str]:
    """Hold a file open with `open_shared`, then do to it what the lab does to its own.

    Runs in the system temp folder, never in the lab directory. True only if a replace AND
    an append both succeed while the reading handle is still open.
    """
    d = tempfile.mkdtemp(prefix="live_screen_check_")
    target, other = os.path.join(d, "positions_open.json"), os.path.join(d, "new.tmp")
    try:
        for p, text in ((target, "old\n"), (other, "new\n")):
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(text)
        fh = open_shared(target)
        try:
            fh.read()
            try:
                os.replace(other, target)                    # save_open_positions, roll_signals
            except OSError as exc:
                return False, f"a held file could NOT be replaced: {exc!r}"
            try:
                with open(target, "a", encoding="utf-8") as ap:   # store._append
                    ap.write("appended\n")
            except OSError as exc:
                return False, f"a held file could NOT be appended to: {exc!r}"
        finally:
            fh.close()
        with open(target, encoding="utf-8") as chk:
            if chk.read() != "new\nappended\n":
                return False, "the replace or the append did not land"
        return True, "a file held open by this reader was replaced and appended to"
    except Exception as exc:                                     # noqa: BLE001
        return False, f"self-check could not run: {exc!r}"
    finally:
        for p in (target, other):
            try:
                os.unlink(p)
            except OSError:
                pass
        try:
            os.rmdir(d)
        except OSError:
            pass


class Tail:
    """Follow an append-only JSONL file. Each poll reads only what was added.

    A last line with no newline yet is a row the lab is still writing; it is left for the
    next poll. A file that got SHORTER was rolled or replaced, so it is read again from 0.
    """

    def __init__(self, path, keep=None):
        self.path, self.keep = Path(path), keep
        self.offset, self.rows, self._part = 0, [], b""

    def poll(self) -> list:
        try:
            size = os.stat(self.path).st_size
        except OSError:
            return self.rows
        if size < self.offset:
            self.offset, self.rows, self._part = 0, [], b""
        if size == self.offset:
            return self.rows
        try:
            with open_shared(self.path) as fh:
                fh.seek(self.offset)
                chunk = fh.read()
        except OSError:
            return self.rows
        self.offset += len(chunk)
        lines = (self._part + chunk).split(b"\n")
        self._part = lines.pop()
        for line in lines:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            row = self.keep(row) if self.keep else row
            if row is not None:
                self.rows.append(row)
        return self.rows


# ------------------------------------------------------------------ the lab's files -> one day

def _minute(ts: str) -> float:
    return int(ts[11:13]) * 60 + int(ts[14:16]) + (int(ts[17:19]) / 60.0 if len(ts) >= 19 else 0.0)


def _reason(r: str) -> str:
    return str(r).split("_after_close")[0].split("_stale")[0].split("_estimate")[0]


def _keep_option_trade(t):
    if t.get("arm") != "ATM" or "entry_ts" not in t:
        return None
    return {"d": t["entry_ts"][:10], "id": t.get("signal_id"), "sym": t.get("symbol"), "setup": t.get("setup_id"),
            "dir": t.get("direction"), "in": _minute(t["entry_ts"]), "out": _minute(t["exit_ts"]),
            "pnl": round(float(t.get("pnl_net") or 0.0), 2), "why": _reason(t.get("exit_reason")),
            "note": f"{t.get('right')} {t.get('strike'):g}" if t.get("strike") is not None else ""}


def _keep_share_trade(t):
    if "entry_ts" not in t:
        return None
    return {"d": t["entry_ts"][:10], "id": t.get("signal_id"), "sym": t.get("symbol"), "setup": t.get("setup_id"),
            "dir": t.get("direction"), "in": _minute(t["entry_ts"]), "out": _minute(t["exit_ts"]),
            "pnl": round(float(t.get("pnl_net") or 0.0), 2), "why": _reason(t.get("exit_reason")),
            "note": f"{t.get('entry_px'):g}" if t.get("entry_px") is not None else ""}


def _keep_signal(r):
    ph = r.get("phase")
    if ph == "SKIP":
        return {"p": "S", "d": str(r.get("ts", ""))[:10]}
    if ph == "DECISION":
        return {"p": "D", "d": str(r.get("ts", ""))[:10], "id": r.get("signal_id"), "sym": r.get("symbol"),
                "setup": r.get("setup_id"), "dir": r.get("direction")}
    if ph == "FILL" and r.get("status") in ("OPEN", "FILLED"):
        note = r.get("atm_strike") if r.get("atm_strike") is not None else r.get("price")
        return {"p": "F", "d": str(r.get("ts", ""))[:10], "id": r.get("signal_id"), "in": _minute(r["ts"]),
                "note": f"{note:g}" if isinstance(note, (int, float)) else ""}
    return None


class Lab:
    """Every file the screen follows. One instance per server; `refresh` is cheap."""

    def __init__(self, lab_dir=DEFAULT_LAB):
        self.dir = Path(lab_dir)
        o, s = self.dir, self.dir / "shares"
        self.trades = {"options": Tail(o / "trades.jsonl", _keep_option_trade),
                       "shares": Tail(s / "trades.jsonl", _keep_share_trade)}
        self.signals = {"options": Tail(o / "signals.jsonl", _keep_signal),
                        "shares": Tail(s / "signals.jsonl", _keep_signal)}
        self.ledger = Tail(o / "session_ledger.jsonl")
        self.lock = threading.Lock()

    def refresh(self):
        for t in list(self.trades.values()) + list(self.signals.values()) + [self.ledger]:
            t.poll()

    def _age(self, arm):
        best = None
        for name in ("signals.jsonl", "trades.jsonl", "positions_open.json"):
            p = (self.dir if arm == "options" else self.dir / "shares") / name
            try:
                m = os.stat(p).st_mtime            # stat only: no handle is opened
            except OSError:
                continue
            best = m if best is None else max(best, m)
        return None if best is None else max(0.0, time.time() - best)

    def days(self) -> list[str]:
        seen = {t["d"] for arm in self.trades.values() for t in arm.rows}
        seen |= {r.get("date") for r in self.ledger.rows if RANK.get(r.get("outcome"), 0) >= 2}
        return sorted(d for d in seen if d)

    def snapshot(self, day: str | None = None, now: dt.datetime | None = None) -> dict:
        with self.lock:
            self.refresh()
            now = now or now_et()
            today = now.date().isoformat()
            days = self.days()
            if day is None:
                day = today if (today in days or self._has_signals(today)) else (days[-1] if days else today)
            d = dt.date.fromisoformat(day)
            pos = []
            for ai, arm in enumerate(("options", "shares")):
                closed = [t for t in self.trades[arm].rows if t["d"] == day]
                done = {t["id"] for t in closed}
                for t in closed:
                    pos.append([ai, t["sym"], t["setup"], 1 if t["dir"] == "short" else 0,
                                round(t["in"], 2), round(t["out"], 2), t["pnl"], t["why"], t["note"]])
                if day == today:                       # still open: filled today, no trade row yet
                    dec = {r["id"]: r for r in self.signals[arm].rows if r["p"] == "D" and r["d"] == day}
                    for f in self.signals[arm].rows:
                        if f["p"] == "F" and f["d"] == day and f["id"] not in done and f["id"] in dec:
                            q = dec[f["id"]]
                            pos.append([ai, q["sym"], q["setup"], 1 if q["dir"] == "short" else 0,
                                        round(f["in"], 2), None, None, None, f["note"]])
            pos.sort(key=lambda p: p[4])
            sig = {}
            for arm in ("options", "shares"):
                rows = [r for r in self.signals[arm].rows if r["d"] == day]
                if rows:
                    sig[arm] = {"taken": sum(r["p"] == "D" for r in rows), "skipped": sum(r["p"] == "S" for r in rows)}
            is_today = day == today
            close_m = session_close(d).hour * 60 + session_close(d).minute
            flat_m = eod_flat(d).hour * 60 + eod_flat(d).minute
            now_m = now.hour * 60 + now.minute + now.second / 60.0
            weekday = d.weekday() < 5
            state = ("past" if not is_today else "closed" if not weekday or now_m >= close_m
                     else "pre" if now_m < 570 else "live")
            return {
                "day": day, "today": today, "now": now.isoformat(timespec="seconds"), "now_min": round(now_m, 2),
                "state": state, "close_min": close_m, "flat_min": flat_m, "days": days[-30:],
                "pos": pos, "signals": sig,
                "age": {a: self._age(a) for a in ("options", "shares")} if is_today else {},
                "ledger": self._ledger(days[-14:]), "totals": self._totals(),
            }

    def _has_signals(self, day):
        return any(r["d"] == day for arm in self.signals.values() for r in arm.rows)

    def _ledger(self, days):
        best = {}
        for r in self.ledger.rows:
            k = RANK.get(r.get("outcome"), 0)
            if k and k >= best.get(r.get("date"), (0, ""))[0]:
                best[r["date"]] = (k, r["outcome"])
        out = []
        for d in days:
            o = sum(t["pnl"] for t in self.trades["options"].rows if t["d"] == d)
            s = sum(t["pnl"] for t in self.trades["shares"].rows if t["d"] == d)
            out.append([d, best.get(d, (0, "NO RECORD"))[1], round(o, 2), round(s, 2)])
        return out

    def _totals(self):
        o, s = self.trades["options"].rows, self.trades["shares"].rows
        per = {}
        for t in o:
            per[t["setup"]] = per.get(t["setup"], 0) + 1
        return {"options_net": round(sum(t["pnl"] for t in o), 2), "shares_net": round(sum(t["pnl"] for t in s), 2),
                "options_n": len(o), "shares_n": len(s), "sessions": len({t["d"] for t in o + s}),
                "first": min((t["d"] for t in o + s), default=None),
                "setups": sorted(per.items(), key=lambda kv: -kv[1])}


# ------------------------------------------------------------------ the price line (public, optional)

_px_cache: dict = {}


def prices(day: str, symbols=PRICE_SYMBOLS, fetch=None, now: float | None = None) -> dict:
    """Public minute bars for `day`, [[minute of day, close], ...] per symbol. NOT the lab's
    feed: that is the Theta Terminal, and this process must never use it. Cached 60 s, and a
    failure is cached too, so a dead network costs one request a minute, not one a poll."""
    now = time.time() if now is None else now
    out = {}
    for sym in symbols:
        hit = _px_cache.get((sym, day))
        final = hit and hit[2]
        if hit and (final or now - hit[0] < PRICE_TTL_SEC):
            out[sym] = hit[1]
            continue
        try:
            bars = (fetch or _fetch_public)(sym, day)
        except Exception:                                    # noqa: BLE001
            bars = hit[1] if hit else []
        d = dt.date.fromisoformat(day)
        over = dt.datetime.now(ET).date() > d                # a finished day never changes
        _px_cache[(sym, day)] = (now, bars, bool(over and bars))
        out[sym] = bars
    return out


def _fetch_public(sym: str, day: str) -> list:
    d = dt.date.fromisoformat(day)
    p1 = int(dt.datetime.combine(d, dt.time(9, 30), ET).timestamp())
    p2 = int(dt.datetime.combine(d, dt.time(16, 1), ET).timestamp())
    interval = "1m" if (dt.datetime.now(ET).date() - d).days <= 6 else "5m"
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(sym)}"
           f"?interval={interval}&period1={p1}&period2={p2}&includePrePost=false")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    j = json.loads(urllib.request.urlopen(req, timeout=6).read())
    r = j["chart"]["result"][0]
    closes = r["indicators"]["quote"][0]["close"]
    step = 1 if interval == "1m" else 5
    out = []
    for i, ts in enumerate(r.get("timestamp") or []):
        if closes[i] is None:
            continue
        t = dt.datetime.fromtimestamp(ts, ET)
        if t.date() == d and dt.time(9, 30) <= t.time() < dt.time(16, 0):
            out.append([t.hour * 60 + t.minute + step, round(closes[i], 3)])
    return out


# ------------------------------------------------------------------ the page and the server

SKELETON = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">'
            '<style>body{margin:0}[hidden]{display:none!important}</style></head><body>%s</body></html>')


def page(baked: dict | None = None, standalone: bool = True) -> str:
    """The page. `baked` freezes it onto recorded days (no server needed): that is how a
    preview is published. `standalone=False` returns the bare fragment."""
    html = PAGE.read_text(encoding="utf-8")
    marker = "/*BAKED*/null"
    assert html.count(marker) == 1, "live_screen.html lost its data marker"
    html = html.replace(marker, json.dumps(baked, separators=(",", ":")) if baked else "null")
    return SKELETON % html if standalone else html


def bake(lab: Lab, days: list[str], with_prices: bool = True) -> dict:
    """Snapshots of finished days, for a page that runs with no server behind it."""
    out = {}
    for d in days:
        snap = lab.snapshot(d)
        snap["state"] = "past"
        snap["px"] = prices(d) if with_prices else {}
        out[d] = snap
    return {"days": out, "order": days}


def make_handler(lab: Lab, with_prices: bool):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):                           # noqa: D102 -- quiet
            pass

        def _send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):                                    # noqa: N802
            u = urllib.parse.urlparse(self.path)
            try:
                if u.path == "/":
                    return self._send(200, page().encode("utf-8"), "text/html; charset=utf-8")
                if u.path == "/api/state":
                    q = urllib.parse.parse_qs(u.query)
                    day = (q.get("day") or [None])[0]
                    if day is not None:
                        dt.date.fromisoformat(day)
                    snap = lab.snapshot(day)
                    snap["px"] = prices(snap["day"]) if with_prices else {}
                    return self._send(200, json.dumps(snap, separators=(",", ":")).encode("utf-8"),
                                      "application/json")
                return self._send(404, b"not found", "text/plain")
            except Exception as exc:                         # noqa: BLE001
                return self._send(500, repr(exc).encode("utf-8"), "text/plain")
    return Handler


def make_server(lab: Lab, port: int, with_prices: bool) -> ThreadingHTTPServer:
    """This machine only. The lab's feed was once found reachable from the LAN; a screen
    over the trade record does not get to repeat that."""
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(lab, with_prices))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Local read-only live screen for the lab.")
    ap.add_argument("--lab-dir", default=str(DEFAULT_LAB))
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-prices", action="store_true", help="no outside requests; no price line")
    ap.add_argument("--check", action="store_true", help="run the safety self-check and exit")
    ap.add_argument("--bake", nargs="+", metavar="DAY", help="write a frozen page of these days and exit")
    ap.add_argument("--out", default="live_screen_preview.html")
    a = ap.parse_args(argv)

    ok, detail = self_check()
    print(f"[live screen] safety self-check: {'OK' if ok else 'FAILED'} -- {detail}", flush=True)
    if a.check:
        return 0 if ok else 1
    if not ok:
        print("[live screen] REFUSING TO START: reading the lab's files from this process could "
              "block the lab. Nothing was opened.", flush=True)
        return 1
    lab = Lab(a.lab_dir)
    if a.bake:
        Path(a.out).write_text(page(bake(lab, a.bake, not a.no_prices), standalone=False), encoding="utf-8")
        print(f"[live screen] wrote {a.out}")
        return 0
    srv = make_server(lab, a.port, not a.no_prices)
    print(f"[live screen] reading {a.lab_dir} (read only). Open http://127.0.0.1:{a.port}  Ctrl+C stops it.",
          flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
