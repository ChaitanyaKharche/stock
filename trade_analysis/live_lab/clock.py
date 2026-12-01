"""The lab's single source of "now".

ThetaData stamps every timestamp in **Exchange Time (ET)**. The machine running the lab
need not be in ET -- the development machine is MST, two hours behind -- so calling
`datetime.now()` and treating the result as ET silently shifts every clock decision:
bar-completeness admission, the 09:30/15:55 session boundaries, and time-based exits.

At a 2-hour offset the runner would admit bars two hours late and keep trading past the
close. This module exists so that mistake cannot recur: nothing in the lab may call
`datetime.now()` directly.

All lab timestamps are **naive ET**, matching the feed.
"""
from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

from .nyse_calendar import early_close as _early_close

ET = ZoneInfo("America/New_York")

RTH_OPEN = dt.time(9, 30)
RTH_LAST_BAR = dt.time(15, 59)
RTH_CLOSE = dt.time(16, 0)
EOD_FLAT = dt.time(15, 55)
# Amendment 2026-11-30 (research/forward_test_preregistration.md). On a scheduled 13:00
# close the session is three hours shorter and every rule tied to the close moves with it.
EARLY_CLOSE = dt.time(13, 0)
EARLY_EOD_FLAT = dt.time(12, 55)
# Dated, not retroactive: 2026-11-27 ran under the old rule, and anything that replays or
# re-reads that day (gap_recovery, stranded, the ledger label) must see the rule it ran under.
EARLY_CLOSE_RULE_FROM = dt.date(2026, 11, 30)


# One-minute bars before 13:00 that a half day must have to count as complete: 77% of its
# 210, the same share as 300 of a full session's 390.
EARLY_CLOSE_MIN_BARS = 160


def half_day(day: dt.date) -> bool:
    """A scheduled 13:00 close that the lab runs under the amended clock (2026-11-30 on)."""
    return day >= EARLY_CLOSE_RULE_FROM and _early_close(day)


def half_day_bars(bars):
    """A completed half day's bars before 13:00, or None if there are too few to be all of it.

    Amendment 2026-12-01. A full session needs 300 one-minute bars, as it always has. A
    half day used to fail that test with 211, so the morning after it both arms reached
    back a further session: the replay of 2026-11-30 read QQQ as gapping +3.44% when the
    real gap from Friday's close was +0.74%, and aimed all 13 Gap_Fade trades at
    Wednesday's close. A half day now counts on its bars BEFORE 13:00 only, so its close is
    the last regular minute, as a full day's is, and nothing printed after the bell can
    become yesterday's high or low.
    """
    reg = [b for b in bars if b["ts"].time() < EARLY_CLOSE]
    return reg if len(reg) >= EARLY_CLOSE_MIN_BARS else None


def session_close(day: dt.date) -> dt.time:
    """When the regular session ends on `day`: 13:00 on a scheduled half day, else 16:00.

    2026-11-27 was the first half day in the lab's life. Neither arm knew. The shares arm
    found out by noticing no bar for 12 minutes: it opened 8 trades at 13:00:06 and
    flattened 26 positions at 13:13:12 on after-hours quotes up to 5.4% from the close,
    which put about $3,885 into the day's record that no rule produced. The options arm
    ran on to 15:55 over a dead tape. Both arms now ask this function instead of holding
    16:00 as a constant.
    """
    return EARLY_CLOSE if half_day(day) else RTH_CLOSE


def eod_flat(day: dt.date) -> dt.time:
    """The end-of-day flatten on `day`: five minutes before `session_close(day)`."""
    return EARLY_EOD_FLAT if half_day(day) else EOD_FLAT


def now_et() -> dt.datetime:
    """Current exchange time, naive, matching the feed's stamps."""
    return dt.datetime.now(ET).replace(tzinfo=None)


def today_et() -> dt.date:
    return now_et().date()


def is_rth(when: dt.datetime | None = None) -> bool:
    w = when or now_et()
    return w.weekday() < 5 and RTH_OPEN <= w.time() <= RTH_CLOSE


def offset_hours() -> float:
    """Local clock minus exchange clock, in hours. 0.0 when the machine is on ET."""
    local = dt.datetime.now()
    return round((local - now_et()).total_seconds() / 3600.0, 2)
