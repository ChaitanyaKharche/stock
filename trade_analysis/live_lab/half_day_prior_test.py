"""Amendment 2026-12-01: the morning after a scheduled half day, the half day is yesterday.

`session.build_warmup` and `levels_live` kept only sessions with 300 one-minute bars. A
half day has 210, so the morning after it both arms reached back one session further and
nothing said so. Measured on the replay of 2026-11-30: the lab read QQQ as gapping +3.44%
when the real gap from Friday's close was +0.74%, and all 13 Gap_Fade trades aimed at
Wednesday's close.

The tests that name 2026-12-28 fail on the code as it stood before this amendment. The
rest pin what must NOT move: the multi-day baselines, a short half day, a full day served
short, and every date before the rule (2026-11-27 is never used).
"""
from __future__ import annotations

import datetime as dt

from . import preflight as P
from .levels_live import LevelsLoader
from .session import build_warmup
from .six_lines import build_six

HALF = dt.date(2026, 12, 24)          # Thursday, 13:00 close
AFTER = dt.date(2026, 12, 28)         # Monday: 12-25 is the holiday
FULL_BEFORE = dt.date(2026, 12, 23)
CLOSED = {dt.date(2026, 11, 26), dt.date(2026, 12, 25)}
OLD_HALF = dt.date(2026, 11, 27)      # ran before the rule; must never be used


def _bar(day, h, m, o, hi, lo, c, v=1000.0):
    return {"ts": dt.datetime.combine(day, dt.time(h, m)), "open": o, "high": hi, "low": lo,
            "close": c, "volume": v}


def _full(day):
    base = 100.0 + day.day
    return [_bar(day, 9 + (30 + i) // 60, (30 + i) % 60, base, base + 1, base - 1, base + 0.5)
            for i in range(390)]


def _half(day, n=210):
    """`n` regular minutes from 09:30 at 300, then the 13:00 closing print and one
    after-hours bar that must never be read as part of the session."""
    reg = [_bar(day, 9 + (30 + i) // 60, (30 + i) % 60, 300.0, 301.0, 299.0, 300.5)
           for i in range(n)]
    reg[-1] = {**reg[-1], "close": 300.7}                       # the last regular minute
    return reg + [_bar(day, 13, 0, 305.0, 305.0, 305.0, 305.0),  # closing auction print
                  _bar(day, 14, 30, 300.0, 330.0, 270.0, 310.0)]  # after hours


class _Feed:
    """`short` maps a date to how many regular bars the vendor returns for it."""

    def __init__(self, short=None, drop=()):
        self.short, self.drop = short or {}, set(drop)

    def _rth(self, day):
        if day.weekday() >= 5 or day in CLOSED or day in self.drop:
            return []
        if day in (HALF, OLD_HALF):
            return _half(day, self.short.get(day, 210))
        return _full(day)[:self.short.get(day, 390)]

    def minute_bars(self, symbol, day, now=None):
        return self._rth(day)

    def extended_bars(self, symbol, day, start, end):
        pre = [_bar(day, 4 + i // 60, i % 60, 90.0, 95.0, 85.0, 90.0) for i in range(330)]
        return [b for b in pre + self._rth(day) if start <= b["ts"].time() < end]


class _Store:
    def __init__(self):
        self.outages = []

    def outage(self, kind, detail, **f):
        self.outages.append(kind)


def _weekdays(day, n=35):
    return sorted(d for d in (day - dt.timedelta(days=i) for i in range(1, n + 1))
                  if d.weekday() < 5)


def _warm(day, feed=None):
    return build_warmup(feed or _Feed(), "QQQ", day, _weekdays(day))


# ------------------------------------------------------------------ 1. prior-day levels

def test_the_morning_after_a_half_day_reads_the_half_day_as_yesterday():
    prior = _warm(AFTER)["prior_day"]
    assert prior["date"] == HALF, "reached back past the half day for yesterday's levels"
    assert prior["open"] == 300.0
    # the last REGULAR minute, as on a full day: not the 13:00 print, not after hours
    assert prior["close"] == 300.7
    assert (prior["high"], prior["low"]) == (301.0, 299.0), "an after-hours bar set the range"


def test_the_indicators_are_seeded_from_the_half_day_and_nothing_after_its_bell():
    warm = _warm(AFTER)
    last = warm["prefix_1m"][-1]["ts"]
    assert last == dt.datetime.combine(HALF, dt.time(12, 59))
    assert {b["ts"].date() for b in warm["prefix_1m"]} == {FULL_BEFORE, HALF}
    assert not [b for b in warm["prefix_1m"] if b["ts"].date() == HALF
                and b["ts"].time() >= dt.time(13, 0)]
    assert warm["prefix_5m"][-1]["ts"] == dt.datetime.combine(HALF, dt.time(13, 0))


# ------------------------------------------------------------------ 2. what must not move

def test_the_multi_day_baselines_still_come_from_full_sessions_only():
    """Relative volume, the IMB sigma, the Crabel stretch and the 60-minute range average
    are averages over full sessions. A half day's thin holiday tape stays out of them."""
    with_half, without = _warm(AFTER), _warm(AFTER, _Feed(drop={HALF}))
    for key in ("rvol_cum_by_minute", "imb_sigma_by_minute", "crabel_stretch",
                "or60_avg_20d", "sessions_used"):
        assert with_half[key] == without[key], key
    assert without["prior_day"]["date"] == FULL_BEFORE


def test_a_half_day_the_vendor_served_short_is_not_yesterday():
    assert _warm(AFTER, _Feed(short={HALF: 90}))["prior_day"]["date"] == FULL_BEFORE


def test_a_full_day_served_211_bars_is_still_skipped():
    """The lower floor belongs to scheduled half days only."""
    prior = _warm(HALF, _Feed(short={FULL_BEFORE: 211}))["prior_day"]
    assert prior["date"] == dt.date(2026, 12, 22)


def test_the_rule_does_not_reach_back_to_2026_11_27():
    """11-30, 12-01 and 12-02 read 11-25, as they did or would have. A replay of those
    days must reproduce the day that ran."""
    assert _warm(dt.date(2026, 11, 30))["prior_day"]["date"] == dt.date(2026, 11, 25)
    dates = {b["ts"].date() for b in _warm(dt.date(2026, 12, 1))["prefix_1m"]}
    assert dates == {dt.date(2026, 11, 25), dt.date(2026, 11, 30)}


# ------------------------------------------------------------------ 3. the six lines

def test_the_six_lines_take_yesterday_from_the_half_day_without_its_after_hours():
    ld, feed = LevelsLoader(_Store()), _Feed()
    assert ld.at_warmup(feed, "QQQ", _weekdays(AFTER))
    assert ld.yday_date["QQQ"] == HALF
    assert max(b["ts"].time() for b in ld.yday["QQQ"]) == dt.time(12, 59)
    today_pre = feed.extended_bars("QQQ", AFTER, dt.time(4, 0), dt.time(9, 30))
    lines = {l.source: l.price for l in build_six(ld.yday["QQQ"], today_pre)}
    assert (lines["yday market high"], lines["yday market low"]) == (301.0, 299.0)
    assert (lines["yday premarket high"], lines["yday premarket low"]) == (95.0, 85.0)


def test_the_six_lines_skip_a_short_half_day_and_ignore_the_old_one():
    ld = LevelsLoader(_Store())
    assert ld.at_warmup(_Feed(short={HALF: 90}), "QQQ", _weekdays(AFTER))
    assert ld.yday_date["QQQ"] == FULL_BEFORE
    ld = LevelsLoader(_Store())
    assert ld.at_warmup(_Feed(), "QQQ", _weekdays(dt.date(2026, 11, 30)))
    assert ld.yday_date["QQQ"] == dt.date(2026, 11, 25)


# ------------------------------------------------------------------ 4. the log tells the truth

def test_preflight_names_the_half_day_and_the_arms_agree():
    prior = P.prior_sessions(AFTER)
    assert prior[0] == HALF
    (note,) = P.early_close_note(prior)
    assert note.startswith(P.OK) and str(HALF) in note and str(FULL_BEFORE) not in note
    assert _warm(AFTER)["prior_day"]["date"] == prior[0]
    assert P.min_bars(HALF) == P.EARLY_CLOSE_MIN_BARS == 160
