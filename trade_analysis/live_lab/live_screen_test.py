"""The live screen must be unable to hurt the lab it watches.

Both arms replace `positions_open.json` every tick and `signals.jsonl` at start. On Windows
an ordinary open handle on either file makes that `os.replace` raise, outside the tick's
try/except, and the arm dies. So the tests that matter here are about what the screen does
NOT do: open a lab file the ordinary way, read the positions file, write anything, reach the
Theta Terminal, or listen beyond this machine.
"""
from __future__ import annotations

import builtins
import datetime as dt
import json
import os
import threading
import urllib.request

import pytest

from . import live_screen as L

DAY = "2026-12-03"
NOW = dt.datetime(2026, 12, 3, 11, 0, 0)


def _w(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _lab(tmp_path):
    """Two closed trades and one still-open fill per arm, as the lab's files hold them."""
    o, s = tmp_path, tmp_path / "shares"
    _w(o / "trades.jsonl", [
        {"arm": "ATM", "signal_id": "o1", "symbol": "QQQ", "setup_id": "ORB_5min", "direction": "long", "right": "call",
         "strike": 665.0, "entry_ts": f"{DAY}T09:45:10", "exit_ts": f"{DAY}T10:05:00", "pnl_net": 120.5, "exit_reason": "target"},
        {"arm": "ATM+1", "signal_id": "o1", "symbol": "QQQ", "setup_id": "ORB_5min", "direction": "long", "right": "call",
         "strike": 666.0, "entry_ts": f"{DAY}T09:45:10", "exit_ts": f"{DAY}T10:05:00", "pnl_net": 999.0, "exit_reason": "target"},
        {"arm": "ATM", "signal_id": "old", "symbol": "SPY", "setup_id": "Gap_Fade", "direction": "short", "right": "put",
         "strike": 730.0, "entry_ts": "2026-12-02T10:00:00", "exit_ts": "2026-12-02T10:30:00", "pnl_net": -80.0, "exit_reason": "stop"}])
    _w(s / "trades.jsonl", [
        {"signal_id": "s1", "symbol": "NVDA", "setup_id": "Crabel_Stretch", "direction": "short", "entry_px": 150.0,
         "entry_ts": f"{DAY}T09:32:00", "exit_ts": f"{DAY}T09:58:00", "pnl_net": -64.25, "exit_reason": "stop"}])
    _w(o / "signals.jsonl", [
        {"phase": "DECISION", "ts": f"{DAY}T09:45:09", "signal_id": "o1", "symbol": "QQQ", "setup_id": "ORB_5min", "direction": "long"},
        {"phase": "FILL", "ts": f"{DAY}T09:45:10", "signal_id": "o1", "status": "OPEN", "atm_strike": 665.0},
        {"phase": "DECISION", "ts": f"{DAY}T10:40:00", "signal_id": "o2", "symbol": "SPY", "setup_id": "VWAP_Reclaim", "direction": "short"},
        {"phase": "FILL", "ts": f"{DAY}T10:40:01", "signal_id": "o2", "status": "OPEN", "atm_strike": 735.0},
        {"phase": "SKIP", "ts": f"{DAY}T10:41:00", "signal_id": "x", "skip_reason": "max_per_day"}])
    _w(s / "signals.jsonl", [
        {"phase": "DECISION", "ts": f"{DAY}T09:31:59", "signal_id": "s1", "symbol": "NVDA", "setup_id": "Crabel_Stretch", "direction": "short"},
        {"phase": "FILL", "ts": f"{DAY}T09:32:00", "signal_id": "s1", "status": "FILLED", "price": 150.0},
        {"phase": "DECISION", "ts": f"{DAY}T10:50:00", "signal_id": "s2", "symbol": "XLE", "setup_id": "MOMO_CHASE", "direction": "long"},
        {"phase": "FILL", "ts": f"{DAY}T10:50:01", "signal_id": "s2", "status": "FILLED", "price": 63.5},
        {"phase": "FILL", "ts": f"{DAY}T10:51:01", "signal_id": "s3", "status": "SKIPPED"}])
    _w(o / "session_ledger.jsonl", [{"date": "2026-12-02", "outcome": "OPENED"}, {"date": "2026-12-02", "outcome": "PARTIAL"},
                                     {"date": DAY, "outcome": "OPENED"}])
    (o / "positions_open.json").write_text('{"positions": []}', encoding="utf-8")
    (s / "positions_open.json").write_text('{"positions": []}', encoding="utf-8")
    return tmp_path


def _listing(root):
    return sorted((str(p.relative_to(root)), p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*"))


# ------------------------------------------------------------------ what it must not do

def test_the_self_check_passes_on_this_machine():
    """On Windows this is the real proof: a file held by `open_shared` is replaced and
    appended to, exactly as the lab does to its own files."""
    ok, detail = L.self_check()
    assert ok, detail


def test_no_lab_file_is_opened_the_ordinary_way_and_the_positions_file_is_never_read(tmp_path, monkeypatch):
    lab_dir, real_open, opened, inside = _lab(tmp_path), builtins.open, [], {"shared": False}

    def shared(path):
        opened.append(str(path))
        inside["shared"] = True
        try:
            return real_open(path, "rb")
        finally:
            inside["shared"] = False

    def guarded(path, *a, **k):
        if str(path).startswith(str(lab_dir)) and not inside["shared"]:
            raise AssertionError(f"ordinary open() on a lab file: {path}")
        return real_open(path, *a, **k)

    monkeypatch.setattr(L, "open_shared", shared)
    monkeypatch.setattr(builtins, "open", guarded)
    snap = L.Lab(lab_dir).snapshot(now=NOW)
    assert snap["pos"], "the screen read nothing"
    assert opened and not [p for p in opened if p.endswith("positions_open.json")]


def test_it_writes_nothing_under_the_lab_directory(tmp_path):
    lab_dir = _lab(tmp_path)
    before = _listing(lab_dir)
    lab = L.Lab(lab_dir)
    lab.snapshot(now=NOW)
    lab.snapshot("2026-12-02", now=NOW)
    L.bake(lab, [DAY], with_prices=False)
    L.page(standalone=True)
    assert _listing(lab_dir) == before


def test_it_has_no_way_to_reach_the_theta_terminal():
    src = (L.ROOT / "trade_analysis" / "live_lab" / "live_screen.py").read_text(encoding="utf-8")
    assert "25503" not in src and "from .feed" not in src and "ThetaLiveFeed" not in src
    assert "LabStore" not in src.split('"""', 2)[2], "a LabStore creates directories and takes locks"


def test_it_listens_on_this_machine_only_and_serves_without_outside_requests(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "_fetch_public", lambda *a: (_ for _ in ()).throw(AssertionError("went outside")))
    srv = L.make_server(L.Lab(_lab(tmp_path)), 0, with_prices=False)
    assert srv.server_address[0] == "127.0.0.1"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        snap = json.loads(urllib.request.urlopen(f"{base}/api/state?day={DAY}", timeout=5).read())
        assert snap["day"] == DAY and snap["px"] == {} and len(snap["pos"]) == 2
        html = urllib.request.urlopen(base + "/", timeout=5).read().decode("utf-8")
        assert html.startswith("<!doctype html>") and "Lab live screen" in html
        with pytest.raises(Exception):
            urllib.request.urlopen(f"{base}/api/state?day=not-a-date", timeout=5)
    finally:
        srv.shutdown()
        srv.server_close()


# ------------------------------------------------------------------ what it shows

def test_a_live_session_shows_closed_trades_and_positions_still_open(tmp_path):
    snap = L.Lab(_lab(tmp_path)).snapshot(now=NOW)
    assert (snap["day"], snap["state"], snap["close_min"], snap["flat_min"]) == (DAY, "live", 960, 955)
    closed = [p for p in snap["pos"] if p[5] is not None]
    still = [p for p in snap["pos"] if p[5] is None]
    # main strike only for options: the ATM+1 row with pnl 999 must not be counted
    assert sorted(p[6] for p in closed) == [-64.25, 120.5]
    assert sorted((p[0], p[1], p[2], p[3]) for p in still) == [(0, "SPY", "VWAP_Reclaim", 1), (1, "XLE", "MOMO_CHASE", 0)]
    assert snap["signals"] == {"options": {"taken": 2, "skipped": 1}, "shares": {"taken": 2, "skipped": 0}}
    assert snap["ledger"][-2][:2] == ["2026-12-02", "PARTIAL"]


def test_a_past_day_has_no_open_positions_and_a_half_day_ends_at_1300(tmp_path):
    lab = L.Lab(_lab(tmp_path))
    past = lab.snapshot("2026-12-02", now=NOW)
    assert past["state"] == "past" and [p[5] is not None for p in past["pos"]] == [True]
    half = lab.snapshot("2026-12-24", now=NOW)
    assert (half["close_min"], half["flat_min"]) == (780, 775)


def test_a_row_still_being_written_waits_and_a_rolled_file_is_read_again(tmp_path):
    f = tmp_path / "x.jsonl"
    f.write_bytes(b'{"a":1}\n{"a":2')                       # the lab is mid-write on row 2
    t = L.Tail(f)
    assert [r["a"] for r in t.poll()] == [1]
    with open(f, "ab") as fh:
        fh.write(b'}\n{"a":3}\nnot json\n')
    assert [r["a"] for r in t.poll()] == [1, 2, 3]
    f.write_bytes(b'{"a":9}\n')                              # roll_signals replaced it, shorter
    assert [r["a"] for r in t.poll()] == [9]
    assert L.Tail(tmp_path / "missing.jsonl").poll() == []


def test_a_dead_price_source_costs_one_request_a_minute_and_never_raises():
    L._px_cache.clear()
    calls = []

    def boom(sym, day):
        calls.append(sym)
        raise OSError("no network")

    assert L.prices("2026-12-03", ("QQQ",), fetch=boom, now=1000.0) == {"QQQ": []}
    assert L.prices("2026-12-03", ("QQQ",), fetch=boom, now=1030.0) == {"QQQ": []}
    assert calls == ["QQQ"]
    L.prices("2026-12-03", ("QQQ",), fetch=boom, now=1061.0)
    assert calls == ["QQQ", "QQQ"]
    L._px_cache.clear()


def test_the_page_carries_baked_days_and_is_a_bare_fragment_for_publishing(tmp_path):
    baked = L.bake(L.Lab(_lab(tmp_path)), [DAY], with_prices=False)
    frag = L.page(baked, standalone=False)
    assert "/*BAKED*/null" not in frag and f'"order":["{DAY}"]' in frag
    assert "<html" not in frag and "<body" not in frag and frag.lstrip().startswith("<title>")
    assert "/*BAKED*/null" not in L.page() and "const BAKED = null;" in L.page()
