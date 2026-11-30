"""The warmup-bars gate must know how long each prior session was.

2026-11-30 was lost to this gate. The session before it, Friday 2026-11-27, closed at
13:00, so its history is 211 one-minute bars and that is all of them. The gate wanted 300
from each of the three prior sessions, printed 'thin prior sessions [211, 390, 390]' for all
fifteen symbols, and autostart aborted both arms at 09:07 ET.

The first two tests drive `preflight.main()` end to end, so they run against the old inline
gate as well as the new one, and they fail on the old one.
"""
from __future__ import annotations

import datetime as dt

import pytest

from . import preflight as P
from .autostart import _fatal_lines
from .session import build_warmup

SYMBOLS = ["QQQ", "SPY", "NVDA"]
THANKSGIVING = dt.date(2026, 11, 26)
HALF_DAY = dt.date(2026, 11, 27)
FULL, HALF = 390, 211


def _bars(day: dt.date, n: int) -> list[dict]:
    t0 = dt.datetime.combine(day, dt.time(9, 30))
    return [{"ts": t0 + dt.timedelta(minutes=i), "open": 100.0 + day.day, "high": 101.0 + day.day,
             "low": 99.0 + day.day, "close": 100.5 + day.day, "volume": 1000.0}
            for i in range(n)]


class _Feed:
    """History only. `short` maps a date to the bar count the vendor returns for it."""

    def __init__(self, short=None):
        self.short = {HALF_DAY: HALF, **(short or {})}

    def minute_bars(self, symbol, day, now=None):
        if day.weekday() >= 5 or day == THANKSGIVING:
            return []
        return _bars(day, self.short.get(day, FULL))

    def stats(self):
        return {}

    def close(self):
        pass


def _run_preflight(monkeypatch, capsys, day: dt.date, feed: _Feed) -> tuple[int, str]:
    """`preflight.main()` at 08:00 ET on `day`, every check but the warmup one stubbed OK."""
    monkeypatch.setattr(P, "now_et", lambda: dt.datetime.combine(day, dt.time(8, 0)))
    monkeypatch.setattr(P, "ThetaLiveFeed", lambda: feed)
    monkeypatch.setattr(P, "check_exposure", lambda: [])
    monkeypatch.setattr(P, "check_clock", lambda: [])
    monkeypatch.setattr(P, "check_freshness", lambda f, s, now: [f"{P.OK} {s}: stubbed"])
    monkeypatch.setattr(P, "check_options", lambda f, s, d, now: [f"{P.OK} {s}: stubbed"])
    rc = P.main(["--ignore-exposure", "--symbols", *SYMBOLS])
    return rc, capsys.readouterr().out


@pytest.mark.parametrize("day", [dt.date(2026, 11, 30), dt.date(2026, 12, 1), dt.date(2026, 12, 2)])
def test_a_13_00_close_among_the_prior_sessions_does_not_abort_the_lab(monkeypatch, capsys, day):
    """The three sessions that have 2026-11-27 in their lookback. All three aborted, or
    would have, on a history that was complete."""
    rc, out = _run_preflight(monkeypatch, capsys, day, _Feed())
    assert rc == 0, out
    assert _fatal_lines(out) == [], out          # what autostart's abort gate reads
    assert str(HALF) in out                      # and the half day really was in the window


def test_a_full_day_served_short_still_aborts(monkeypatch, capsys):
    """The case the gate exists for: a full session the vendor returned 211 bars of."""
    feed = _Feed(short={dt.date(2026, 11, 25): 211})
    rc, out = _run_preflight(monkeypatch, capsys, dt.date(2026, 11, 30), feed)
    assert rc == 1
    assert len(_fatal_lines(out)) == len(SYMBOLS)
    assert all("thin prior sessions" in l for l in _fatal_lines(out))


def test_a_half_day_served_short_still_aborts(monkeypatch, capsys):
    """The lower floor is a floor, not an exemption."""
    rc, out = _run_preflight(monkeypatch, capsys, dt.date(2026, 11, 30), _Feed(short={HALF_DAY: 90}))
    assert rc == 1 and len(_fatal_lines(out)) == len(SYMBOLS)


def test_the_floor_is_the_same_share_of_either_session_length():
    assert P.min_bars(HALF_DAY) == P.EARLY_CLOSE_MIN_BARS < HALF
    assert P.min_bars(dt.date(2026, 11, 25)) == P.FULL_DAY_MIN_BARS == 300
    assert P.min_bars(dt.date(2026, 12, 24)) == P.EARLY_CLOSE_MIN_BARS      # the next one
    assert abs(P.EARLY_CLOSE_MIN_BARS / 210 - P.FULL_DAY_MIN_BARS / 390) < 0.01


def test_the_lookback_is_sessions_newest_first_and_skips_thanksgiving():
    assert P.prior_sessions(dt.date(2026, 11, 30)) == [
        HALF_DAY, dt.date(2026, 11, 25), dt.date(2026, 11, 24)]
    # The Labor Day case this loop was first fixed for.
    assert dt.date(2026, 9, 7) not in P.prior_sessions(dt.date(2026, 9, 8))


def test_the_log_names_the_day_the_levels_come_from_and_the_arms_agree():
    """The note describes `build_warmup`, so it is checked against `build_warmup`. If the
    arms ever start using a half day, this fails and the note has to change with them."""
    day = dt.date(2026, 11, 30)
    prior = P.prior_sessions(day)
    note = P.early_close_note(prior)
    assert len(note) == 1 and note[0].startswith(P.WARN)
    assert "2026-11-27" in note[0] and "2026-11-25" in note[0]
    assert _fatal_lines(note[0]) == []

    weekdays = [day - dt.timedelta(days=i) for i in range(1, 36)]
    weekdays = sorted(d for d in weekdays if d.weekday() < 5)
    warm = build_warmup(_Feed(), "QQQ", day, weekdays)
    assert warm["prior_day"]["date"] == dt.date(2026, 11, 25)

    # No note once the half day is no longer the session immediately before.
    assert P.early_close_note(P.prior_sessions(dt.date(2026, 12, 1))) == []
    assert P.early_close_note(P.prior_sessions(dt.date(2026, 11, 25))) == []
