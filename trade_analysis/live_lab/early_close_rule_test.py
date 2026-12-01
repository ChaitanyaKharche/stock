"""Amendment 2026-11-30: on a scheduled 13:00 close the session ends at 13:00.

Before it, both arms held 16:00 and 15:55 as constants. 2026-11-27, the first half day in
the lab's life, is what that cost: the shares arm opened 8 trades at 13:00:06 and flattened
26 positions at 13:13:12 on after-hours quotes, the options arm ran on over a dead tape,
and the supervisor restarted an arm whose only fault was that the market had shut.

Every test here that names the half day fails on the code as it stood on 2026-11-27. The
normal-day halves pin the other direction: nothing may move on a full session.
"""
from __future__ import annotations

import datetime as dt
import json
from types import SimpleNamespace

import pytest

from . import autostart as A
from . import clock as C
from . import gap_recovery as G
from . import runner as R
from . import shares_runner as SR
from .positions import Position

HALF = dt.date(2026, 12, 24)          # Thursday, the next scheduled 13:00 close
FULL = dt.date(2026, 12, 23)
BEFORE = dt.date(2026, 11, 27)        # a real half day that ran under the OLD rule


def _t(day, h, m, s=0):
    return dt.datetime.combine(day, dt.time(h, m, s))


class _NoFeed:
    calls = 0

    def stock_quote(self, sym):
        raise AssertionError("fetched a fresh quote after the bell")

    def close(self):
        pass


def _trades(path):
    f = path / "trades.jsonl"
    return [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []


def _skips(lab):
    f = lab.store.root / "signals.jsonl"
    return [r for r in map(json.loads, f.read_text().splitlines())
            if r.get("phase") == "SKIP"] if f.exists() else []


# ------------------------------------------------------------------ 1. the clock itself

def test_a_scheduled_half_day_closes_at_1300_and_flattens_at_1255():
    assert (C.session_close(HALF), C.eod_flat(HALF)) == (dt.time(13, 0), dt.time(12, 55))
    assert (C.session_close(FULL), C.eod_flat(FULL)) == (C.RTH_CLOSE, C.EOD_FLAT)
    # by rule, not by table: the day after Thanksgiving next year, never typed in anywhere
    assert C.session_close(dt.date(2027, 11, 26)) == dt.time(13, 0)
    # July 3 on a Friday is the observed holiday's eve only when the 4th is a weekday
    assert C.session_close(dt.date(2026, 7, 2)) == C.RTH_CLOSE


def test_the_rule_is_dated_and_does_not_reach_back():
    """2026-11-27 ran with 16:00. Recovery and the ledger must read it under that rule."""
    assert C.EARLY_CLOSE_RULE_FROM == dt.date(2026, 11, 30)
    assert (C.session_close(BEFORE), C.eod_flat(BEFORE)) == (C.RTH_CLOSE, C.EOD_FLAT)
    assert G._close(BEFORE) == _t(BEFORE, 16, 0)


# ------------------------------------------------------------------ 2. options arm

def _option(day):
    return Position(
        position_id="p", signal_id="s", config_hash="h", setup_id="Crabel_Stretch",
        setup_version="1", symbol="QQQ", arm="ATM", direction="long", right="call",
        strike=650.0, expiration=day.isoformat(), contracts=1.0,
        entry_ts=_t(day, 10, 0).isoformat(), entry_bar_ts=_t(day, 9, 59).isoformat(),
        entry_ask=1.5, entry_bid=1.49, entry_spread_pct=0.01, entry_underlying=650.0,
        iv_derived=None, delta_derived=None, open_interest=None, stop=None, target=None,
        time_exit_min=None, bar_exit=None, trailing=None, state={}, last_bid=1.20,
        last_underlying=649.0)


def test_an_option_position_is_flattened_at_1255_on_a_half_day_only():
    assert _option(HALF).check_clock_exit(_t(HALF, 12, 54, 59)) is None
    assert _option(HALF).check_clock_exit(_t(HALF, 12, 55)) == "eod"
    assert _option(FULL).check_clock_exit(_t(FULL, 12, 55)) is None
    assert _option(FULL).check_clock_exit(_t(FULL, 15, 54, 59)) is None
    assert _option(FULL).check_clock_exit(_t(FULL, 15, 55)) == "eod"


class _AlwaysSignals:
    id, timeframe, max_per_day, max_per_direction = "STUB_1m", "1m", 99, None

    def evaluate(self, ctx):
        return SimpleNamespace(direction="long", state={})


@pytest.fixture
def options_lab(tmp_path, monkeypatch):
    lab = R.LiveLab(["QQQ"], lab_dir=tmp_path)
    lab.feed.close()
    monkeypatch.setattr(R, "ALL_SETUPS", [_AlwaysSignals()])
    lab.opened = []
    lab._open = lambda setup, sig, sym, ctx, quote, now, bar_ts, day: \
        lab.opened.append(bar_ts)
    return lab


SESS = SimpleNamespace(context=lambda bar_ts, tf, quote: SimpleNamespace())


def test_the_options_arm_takes_no_entry_from_1255_on_a_half_day(options_lab):
    lab = options_lab
    lab._evaluate("QQQ", SESS, _t(HALF, 12, 53), "1m", {"mid": 1.0}, _t(HALF, 12, 54, 5), HALF)
    assert lab.opened == [_t(HALF, 12, 53)]
    lab._evaluate("QQQ", SESS, _t(HALF, 12, 54), "1m", {"mid": 1.0}, _t(HALF, 12, 55, 5), HALF)
    assert lab.opened == [_t(HALF, 12, 53)], "opened a 0DTE position five minutes before the bell"
    assert [s["skip_reason"] for s in _skips(lab)] == ["past_eod_flat"]


def test_the_options_arm_still_enters_at_1255_on_a_full_day(options_lab):
    lab = options_lab
    lab._evaluate("QQQ", SESS, _t(FULL, 12, 54), "1m", {"mid": 1.0}, _t(FULL, 12, 55, 5), FULL)
    lab._evaluate("QQQ", SESS, _t(FULL, 15, 54), "1m", {"mid": 1.0}, _t(FULL, 15, 55, 5), FULL)
    assert lab.opened == [_t(FULL, 12, 54)]
    assert [s["skip_reason"] for s in _skips(lab)] == ["past_eod_flat"]


def test_an_option_left_open_at_the_half_day_bell_is_marked_not_requoted(tmp_path):
    lab = R.LiveLab(["QQQ"], lab_dir=tmp_path)
    lab.feed.close()
    lab.feed = _NoFeed()
    lab.open_pos = [_option(HALF)]
    lab._flatten_all(_t(HALF, 13, 0, 6), reason="shutdown")
    (row,) = _trades(tmp_path)
    assert row["exit_bid"] == 1.20 and row["exit_reason"] == "shutdown_after_close_mark"


# ------------------------------------------------------------------ 3. shares arm

def _share(day):
    return SR.SharePos(
        setup_id="Crabel_Stretch", symbol="XLY", direction="long",
        entry_ts=_t(day, 10, 40).isoformat(), entry_bar_ts=_t(day, 10, 39).isoformat(),
        entry_px=119.60, shares=83.6, spread_bp=1.2, stop=None, target=None,
        time_exit_min=None, bar_exit=None, trailing=None, state={}, timeframe="1m",
        signal_id="x")


def _shares_lab(tmp_path, day):
    lab = SR.SharesLab(["XLY"], lab_dir=tmp_path)
    lab.feed.close()
    lab.feed = _NoFeed()
    lab.open_pos = [_share(day)]
    return lab


def _manage(lab, day, h, m):
    bar = {"ts": _t(day, h, m), "open": 119.9, "high": 120.0, "low": 119.8, "close": 119.95,
           "volume": 1}
    quote = {"ts": _t(day, h, m + 1), "bid": 119.94, "ask": 119.96, "mid": 119.95}
    lab._manage("XLY", SimpleNamespace(bars_1m=[bar]), bar, None, None, quote,
                _t(day, h, m + 1, 2))


def test_the_shares_arm_flattens_on_the_1255_bar_at_a_live_quote(tmp_path):
    """XLY on 2026-11-27: bought 119.60, closed 13:13:12 at 113.52 with the bell at 119.97."""
    lab = _shares_lab(tmp_path, HALF)
    _manage(lab, HALF, 12, 54)
    assert len(lab.open_pos) == 1
    _manage(lab, HALF, 12, 55)
    (row,) = _trades(tmp_path)
    assert lab.open_pos == [] and row["exit_reason"] == "eod"
    assert row["exit_px"] == 119.94 and row["exit_ts"] == _t(HALF, 12, 56, 2).isoformat()


def test_the_shares_arm_holds_through_1255_on_a_full_day(tmp_path):
    lab = _shares_lab(tmp_path, FULL)
    _manage(lab, FULL, 12, 55)
    assert len(lab.open_pos) == 1 and _trades(tmp_path) == []
    _manage(lab, FULL, 15, 55)
    assert lab.open_pos == [] and _trades(tmp_path)[0]["exit_reason"] == "eod"


def test_a_share_left_open_at_the_half_day_bell_gets_the_last_session_quote(tmp_path):
    lab = _shares_lab(tmp_path, HALF)
    lab._last_quote["XLY"] = {"ts": _t(HALF, 12, 59, 4), "bid": 119.95, "ask": 119.97,
                              "mid": 119.96}
    lab._flatten_all(_t(HALF, 13, 0, 6), "eod")
    (row,) = _trades(tmp_path)
    assert row["exit_px"] == 119.95 and row["exit_reason"] == "eod_after_close_mark"


# ------------------------------------------------------------------ 4. both loops stop at the bell

@pytest.mark.parametrize("mod, make", [
    (R, lambda d: R.LiveLab(["SPY"], lab_dir=d)),
    (SR, lambda d: SR.SharesLab(["SPY"], lab_dir=d)),
])
def test_neither_arm_ticks_after_1300_on_a_half_day(mod, make, tmp_path, monkeypatch):
    """The 8 entries of 2026-11-27 were taken on the tick at 13:00:06."""
    lab = make(tmp_path)
    ticks = []

    def tick(now, day):
        ticks.append(now)
        lab._stop = True                 # so the old code fails here instead of hanging

    lab.warmup, lab.recover, lab._tick = (lambda day: True), (lambda day=None: None), tick
    monkeypatch.setattr(mod, "now_et", lambda: _t(HALF, 13, 0, 6))
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    lab.run(HALF)
    assert ticks == []


@pytest.mark.parametrize("mod, make", [
    (R, lambda d: R.LiveLab(["SPY"], lab_dir=d)),
    (SR, lambda d: SR.SharesLab(["SPY"], lab_dir=d)),
])
def test_both_arms_still_tick_at_1300_on_a_full_day(mod, make, tmp_path, monkeypatch):
    lab = make(tmp_path)
    ticks = []

    def tick(now, day):
        ticks.append(now)
        lab._stop = True

    lab.warmup, lab.recover, lab._tick = (lambda day: True), (lambda day=None: None), tick
    monkeypatch.setattr(mod, "now_et", lambda: _t(FULL, 13, 0, 6))
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    lab.run(FULL)
    assert ticks == [_t(FULL, 13, 0, 6)]


# ------------------------------------------------------------------ 5. the supervisor

class _Exited:
    """An arm that has already exited cleanly, as both do just after the bell."""
    made: list = []

    def __init__(self, name, cmd, root):
        self.name, self.done, self.rc, self.restarts, self.started = name, False, None, 0, 0
        _Exited.made.append(self)

    def start(self):
        self.started += 1

    def poll(self):
        return 0

    def terminate(self):
        pass


def _supervise(monkeypatch, tmp_path, day):
    _Exited.made = []
    calls = {"n": 0}

    def now():                            # at the bell for a while, then past any backstop
        calls["n"] += 1
        return _t(day, 13, 0, 30) if calls["n"] <= 6 else _t(day, 16, 11)

    monkeypatch.setattr(A, "now_et", now)
    monkeypatch.setattr(A, "_sleep_watched", lambda lab_dir, sec: None)
    A.supervise(SimpleNamespace(lab_dir=str(tmp_path), start_terminal=False), day,
                specs=[("shares", ["x"])], child_cls=_Exited)
    return _Exited.made[0]


def test_an_arm_that_exits_at_the_half_day_bell_is_not_restarted(monkeypatch, tmp_path):
    assert _supervise(monkeypatch, tmp_path, HALF).restarts == 0
    assert A.session_end_times(HALF) == (dt.time(12, 55), dt.time(13, 10))


def test_an_arm_that_exits_at_1300_on_a_full_day_is_still_a_crash(monkeypatch, tmp_path):
    assert A.session_end_times(FULL) == (A.RUNNER_DONE_AFTER, A.HARD_STOP)
    assert _supervise(monkeypatch, tmp_path, FULL).restarts == 1


def test_a_late_invocation_on_a_half_day_does_not_start_the_arms(monkeypatch):
    """The task fires every 30 minutes. At 13:30 on a half day there is nothing to start."""
    monkeypatch.setattr(A, "log", lambda *a, **k: None)
    monkeypatch.setattr(A, "now_et", lambda: _t(HALF, 13, 30))
    assert A.wait_for_open(A.START_AT) is False
    monkeypatch.setattr(A, "now_et", lambda: _t(HALF, 12, 29))
    assert A.wait_for_open(A.START_AT) is True
    monkeypatch.setattr(A, "now_et", lambda: _t(FULL, 13, 30))
    assert A.wait_for_open(A.START_AT) is True
    monkeypatch.setattr(A, "now_et", lambda: _t(FULL, 15, 30))
    assert A.wait_for_open(A.START_AT) is False


def test_minutes_after_the_half_day_bell_are_not_a_session_gap(tmp_path):
    """2026-11-27 went into the ledger PARTIAL for 13:13-13:19, when there was no market."""
    (tmp_path / "shares").mkdir()
    for day in (HALF, FULL):
        (tmp_path / "events.jsonl").write_text(json.dumps({
            "kind": "caught_up", "since": _t(day, 13, 13).isoformat(),
            "until": _t(day, 13, 19).isoformat()}) + "\n", encoding="utf-8")
        gaps = A._session_gaps(day, tmp_path)
        assert gaps == ([] if day == HALF else [(_t(FULL, 13, 13), _t(FULL, 13, 19))])


# ------------------------------------------------------------------ 6. recovery replays the same day

def test_recovery_replays_a_half_day_to_1300_and_joins_by_1254():
    assert G._close(HALF) == _t(HALF, 13, 0) and G._last_join(HALF) == _t(HALF, 12, 54)
    assert G._close(FULL) == _t(FULL, 16, 0)
    assert G._last_join(FULL) == dt.datetime.combine(FULL, G.LAST_JOIN)
    late = {"entry_ts": _t(HALF, 10, 0).isoformat(), "exit_ts": _t(HALF, 13, 0, 6).isoformat(),
            "exit_reason": "eod"}
    assert G.affected([late], []) == {0: (_t(HALF, 13, 0, 6), _t(HALF, 13, 0, 6))}
    same_time_full_day = {**late, "entry_ts": _t(FULL, 10, 0).isoformat(),
                          "exit_ts": _t(FULL, 13, 0, 6).isoformat()}
    assert G.affected([same_time_full_day], []) == {}
