"""Unattended daily launcher for the live lab.

Designed to be fired by Windows Task Scheduler well before the open and left alone.

What it handles that the bare runner does not:

  * **Timezone drift.** It sleeps until START_AT (09:05) *exchange* time, computed live. The machine
    is on MST (currently -3h from ET) and Arizona does not observe DST, so the local-time
    offset changes twice a year. Scheduling a fixed local time would silently drift; this
    does not.
  * **Weekends and market holidays.** Exits immediately rather than idling all day. A
    holiday is detected by the absence of bars shortly after the open, not by a hardcoded
    calendar that would go stale.
  * **Terminal not running.** Detects it, and with --start-terminal will launch it and
    wait for it to answer.
  * **Preflight gating.** Aborts on data-integrity failures (delayed quotes, missing
    warmup bars) because those silently corrupt the record. Does NOT abort on the LAN
    exposure finding -- that is a real security issue but it does not corrupt data, and
    blocking collection on it would just lose sessions.
  * **Supervision.** The runner exiting is not the same as the session being over. If it
    dies before 15:55 ET -- unhandled error, terminal restart, network reset, wake from
    sleep -- this restarts it with backoff, up to MAX_RESTARTS. Restarting is lossless:
    the runner checkpoints open positions after every tick and reloads them on start, so
    it resumes holding exactly what it was holding.
  * **Single instance.** Both the supervisor and the runner take an OS-level lock, so the
    scheduled task can repeat through the day (covering a late boot or a whole dead
    process tree) without ever producing two runners appending to the same files.
  * **Stale recovery refused.** positions_open.json is stamped with its session date. A
    process killed with positions open leaves that file behind; recovery on a LATER day
    archives it and starts flat instead of marking expired contracts against a new day.
  * **Logging.** Everything tee'd to live_lab_data/logs/<date>.log.

    python -m trade_analysis.live_lab.autostart
    python -m trade_analysis.live_lab.autostart --start-terminal --symbols QQQ SPY
    python -m trade_analysis.live_lab.autostart --now        (skip the wait; run at once)
"""
from __future__ import annotations

import argparse
import datetime as dt
import subprocess
import sys
import threading
import time
from pathlib import Path

from .clock import now_et, session_close
from .clockcheck import ClockWatch
from .feed import UPSTREAM_WAIT_SEC, FeedOutage, ThetaLiveFeed
from . import ledger
from .lock import SingleInstance

try:
    from ..bulk_download.trading_days import is_trading_day as _is_session
except Exception:                                        # pragma: no cover
    def _is_session(d):                                  # noqa: D103
        return d.weekday() < 5
from .preflight import EXPOSURE_TAG, OPTIONS_TAG

FAIL_MARK = "[FAIL]"
from .runner import EXIT_ALREADY_RUNNING
from .shares_runner import BROAD_UNIVERSE
from .store import DEFAULT_LAB_DIR

START_AT = dt.time(9, 5)           # exchange time; structural preflight runs here.
# Was 09:20. Moved 2026-09-24 because the runners now start straight after this preflight
# and must finish WARMUP before 09:30: the shares arm loads 24 prior sessions for each of
# 15 symbols, measured 09:35:18 -> ~09:41 on 2026-09-23. From 09:20 that would land at
# ~09:28 -- a two-minute margin on the one thing this change exists to protect. Both
# runners idle without calling the feed until RTH_OPEN, so starting earlier costs nothing.
FRESHNESS_AT = dt.time(9, 33)      # RTH freshness re-check -- MUST be after the open,
                                   # otherwise the delayed-feed gate can never fire.
# CORRECTED 2026-09-24. The comment here used to say the re-check "costs nothing: no setup
# can signal before 09:36 because the 09:30-09:35 opening range is not formed." That was
# false -- Crabel_Stretch trades from 09:31, PDH_PDL_Breakout and TTM_Squeeze from the
# 09:35 bucket -- and because the runners were held until the re-check PASSED (09:33-09:35),
# both arms were blind to the open on every session from 2026-08-31. The shares arm did
# not process a bar until ~09:41 and suppressed 09:30-09:38 as stale; Crabel_Stretch then
# fired on the first bar it could see (11 names at 09:41 on 2026-09-23), which is not the
# rule. See research/incident_2026-09-24_opening_window.md.
#
# The runners now start right after the STRUCTURAL preflight, warm up before the open and
# see 09:31 like the replay does. The re-check still runs at this time, while they are
# live, and can still stop them. That is safe only because both runners now refuse a stale
# quote at the point of use -- the underlying (STALE_QUOTE_SEC, both arms) and, since this
# change, the option chain (runner.OPTION_QUOTE_MAX_AGE_SEC) -- so a delayed feed produces
# SKIPs, never fills, in the minutes before the verdict.
GIVE_UP_AFTER = dt.time(15, 30)    # too late in the session to bother starting
HOLIDAY_CHECK_AT = dt.time(9, 45)
RUNNER_DONE_AFTER = dt.time(15, 55)  # an exit at/after this is a normal end of session,
                                     # not a crash to restart. NOT a kill time -- the
                                     # runners flatten at 15:55 and exit on their own at
                                     # 16:00, and terminating them at 15:55 destroyed the
                                     # EOD flatten and the daily summary for three straight
                                     # sessions (2026-09-01..03).
HARD_STOP = dt.time(16, 10)          # backstop only: by now a healthy runner has long since
                                     # exited, so anything still alive is wedged


def session_end_times(day: dt.date) -> tuple[dt.time, dt.time]:
    """(done_after, hard_stop) for `day`: RUNNER_DONE_AFTER and HARD_STOP on a full day,
    and the same two offsets from the 13:00 bell on a scheduled half day.

    On 2026-11-27 the supervisor still held 15:55. The shares arm exited at 13:13, which
    read as a crash 'before the close', so it was restarted and the day went into the
    ledger as PARTIAL for a gap that was the market being shut.
    """
    return _on_session_clock(day, RUNNER_DONE_AFTER), _on_session_clock(day, HARD_STOP)


def _on_session_clock(day: dt.date, t: dt.time) -> dt.time:
    """`t` as written for a full session, moved three hours earlier on a scheduled half day."""
    full = dt.time(16, 0)
    if session_close(day) == full:
        return t
    earlier = dt.datetime.combine(day, full) - dt.datetime.combine(day, session_close(day))
    return (dt.datetime.combine(day, t) - earlier).time()


# --- host suspend guard --------------------------------------------------------------
# 2026-09-10: the host idle-slept at 15:41:57 ET and woke at 17:35:47. The session lost
# its last 18 minutes, EOD_FLAT never ran, 32 positions were abandoned open and no daily
# summary was written -- while the log said rc=0 and the ledger said PARTIAL. Nothing in
# the lab could see it; the only evidence was a Windows Kernel-Power event id 42. Three
# guards follow: refuse to let the host idle-sleep, make any suspend that happens anyway
# LOUD in the durable record, and stop the backstop from killing a runner that is in the
# middle of recovering from one.
ES_CONTINUOUS        = 0x80000000
ES_SYSTEM_REQUIRED   = 0x00000001
ES_AWAYMODE_REQUIRED = 0x00000040
SUSPEND_JUMP_SEC    = 90     # unaccounted wall-clock gap that means "we were suspended"
HARD_STOP_GRACE_SEC = 240    # let a waking runner flatten and write before killing it

MAX_RESTARTS = 20
RESTART_BACKOFF = [5, 15, 30, 60, 120]   # seconds; holds at the last value

TERMINAL_PORT = 25503
TERMINAL_DIR = Path(r"C:\Users\chaitanyakharche\Documents\research_data\thetaterminal")
TERMINAL_CMD = [str(TERMINAL_DIR / "jdk21" / "jdk-21.0.12+8" / "bin" / "java.exe"),
                "-jar", str(TERMINAL_DIR / "ThetaTerminalv3.jar")]


def hold_system_awake() -> str:
    """Ask Windows not to idle-sleep while the lab is running; return a state for the log.

    This covers the IDLE timeout, which is what fired on 2026-09-10. It does NOT override
    closing the lid or an explicit sleep -- no user-space process can. `_sleep_watched`
    below is the backstop for those. The assertion is per-thread and is dropped when this
    process exits, so a crash cannot leave the machine pinned awake.
    """
    if sys.platform != "win32":
        return "not Windows; no suspend guard installed"
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        if k32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED
                                       | ES_AWAYMODE_REQUIRED):
            return "HELD (system-required + away-mode)"
        if k32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED):
            return "HELD (system-required; away-mode refused)"
        return "REFUSED BY THE OS -- the host may still idle-sleep"
    except Exception as exc:                                          # noqa: BLE001
        return f"UNAVAILABLE ({exc!r})"


def release_system_awake() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
    except Exception:                                                 # noqa: BLE001
        pass


def _record_suspend(lab_dir, gap: float, before, after) -> None:
    """Put a suspend in the DURABLE record, not only in the log.

    A gap that exists solely in a Windows event log is not evidence this project can use
    six months from now. Written to every arm's store so neither arm's outage series
    silently omits a window in which it was not running.
    """
    from .store import LabStore
    detail = (f"host suspended or clock stepped: {gap:.0f}s unaccounted between "
              f"{before:%H:%M:%S} and {after:%H:%M:%S} ET -- the lab was NOT running")
    for root in (Path(lab_dir), Path(lab_dir) / "shares"):
        if not root.exists():
            continue
        try:
            LabStore(str(root)).outage("host_suspend", detail,
                                       gap_sec=round(gap, 1),
                                       from_et=before.isoformat(),
                                       to_et=after.isoformat())
        except Exception:                                             # noqa: BLE001
            pass


def _sleep_watched(lab_dir, secs: float) -> None:
    """time.sleep, but shout if the wall clock jumped while we were not looking."""
    before = now_et()
    time.sleep(secs)
    after = now_et()
    gap = (after - before).total_seconds() - secs
    if gap >= SUSPEND_JUMP_SEC:
        log(f"!! HOST SUSPEND DETECTED: {gap:.0f}s of wall clock vanished during a "
            f"{secs:.0f}s sleep ({before:%H:%M:%S} -> {after:%H:%M:%S} ET). "
            f"The lab was NOT running during that window.")
        _record_suspend(lab_dir, gap, before, after)


class Tee:
    """stdout -> console AND the day's log file."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(path, "a", encoding="utf-8", buffering=1)
        self.stdout = sys.stdout
        self._lock = threading.Lock()      # two relay threads write here concurrently

    def write(self, s):
        with self._lock:
            self.stdout.write(s)
            self.fh.write(s)

    def flush(self):
        with self._lock:
            self.stdout.flush()
            self.fh.flush()


def log(msg: str) -> None:
    print(f"[autostart {now_et():%Y-%m-%d %H:%M:%S ET}] {msg}", flush=True)


def terminal_up(timeout=4.0) -> bool:
    try:
        import httpx
        r = httpx.get("http://127.0.0.1:25503/v3/stock/snapshot/quote",
                      params={"symbol": "QQQ"}, timeout=timeout)
        return r.status_code == 200
    except Exception:                                        # noqa: BLE001
        return False


def _evict_stale_terminal() -> bool:
    """Kill whatever holds 25503 when it is NOT serving. Returns True if it killed one.

    start_terminal() is only ever called after terminal_up() said no. If the port is
    nevertheless held, the holder is a terminal that is listening but not answering --
    and launching a second one on top of it cannot work: the new instance logs
    "Address 127.0.0.1:25503 already in use ... Shutting down terminal" and exits, so
    the 90s wait always times out and autostart aborts with 'no feed'.

    That is exactly what happened on 2026-09-08. A terminal started 2026-09-03 survived
    the weekend, lost its upstream, kept the socket, and every scheduled retry launched
    a doomed second copy. The session was lost from 09:20 until it was killed by hand.

    An open socket is not a working service. The repo already learned this once, in the
    LAN-exposure check, which was rewritten to ask Windows rather than self-connect.
    """
    try:
        import psutil
    except ImportError:
        log("cannot check for a stale terminal: psutil not installed")
        return False
    victims = set()
    try:
        for c in psutil.net_connections(kind='tcp'):
            if c.laddr and c.laddr.port == TERMINAL_PORT and c.status == 'LISTEN' and c.pid:
                victims.add(c.pid)
    except (psutil.AccessDenied, OSError) as exc:
        log(f'cannot enumerate listeners on {TERMINAL_PORT}: {exc!r}')
        return False
    if not victims:
        return False
    killed = False
    for pid in victims:
        try:
            p = psutil.Process(pid)
            # Only ever kill a terminal. Never something else that happens to hold it.
            if 'java' not in p.name().lower():
                log(f'{TERMINAL_PORT} held by {p.name()} (pid {pid}); refusing to kill it')
                continue
            age = time.time() - p.create_time()
            log(f'evicting unresponsive terminal pid {pid} (up {age/3600:.1f}h)')
            for child in p.children(recursive=True):
                child.kill()
            p.kill()
            p.wait(timeout=10)
            killed = True
        except psutil.NoSuchProcess:
            killed = True
        except (psutil.AccessDenied, psutil.TimeoutExpired) as exc:
            log(f'could not kill pid {pid}: {exc!r}')
    if killed:
        time.sleep(3)          # let the socket clear before the new one binds
    return killed


def _wait_for_history(wait_sec=45, lab_dir=None) -> bool:
    """The quote endpoint answers BEFORE the historical upstream is connected.

    Theta Terminal binds its HTTP server and serves live snapshot quotes as soon as it
    starts, but /stock/history/ohlc goes through MDDS, which connects a few seconds
    later. On 2026-09-08 the terminal answered at 10:30:29 and preflight ran at
    10:30:30 -- one second on -- so the first two symbols it asked for warmup bars,
    QQQ and SPY, both came back

        HTTP 503: Unable to resolve host mdds-01.thetadata.us

    while the other thirteen, queried seconds later, returned a full [390, 390, 390].
    Two FAILs, whole session aborted, purely because the readiness check asked the one
    endpoint that is ready first. It looked like a DNS fault and was a race.

    "The socket is open" was never the question. Neither is "a quote came back". The
    question is whether the data the session actually needs can be served yet.
    """
    day = now_et().date() - dt.timedelta(days=1)
    for _ in range(30):
        if _is_session(day):
            break
        day -= dt.timedelta(days=1)
    feed = ThetaLiveFeed()
    try:
        deadline = time.time() + wait_sec
        attempt = 0
        while time.time() < deadline:
            attempt += 1
            try:
                if feed.minute_bars('QQQ', day):
                    log(f'historical upstream ready (after {attempt} probe(s))')
                    return True
            except FeedOutage as exc:
                if attempt == 1:
                    log(f'waiting for the historical upstream: {str(exc)[:90]}')
            # _sleep_watched, not time.sleep. This wait used to be 45s and reachable
            # only from start_terminal(); it is now up to UPSTREAM_WAIT_SEC on EVERY
            # already-up path, which is long enough for the host to suspend inside it.
            # Neither branch was wrong alone -- the hole only exists once both land.
            if lab_dir is not None:
                _sleep_watched(lab_dir, 3)
            else:
                time.sleep(3)
    finally:
        feed.close()
    log(f'historical upstream still not serving after {wait_sec}s; preflight would fail on warmup')
    return False


def start_terminal(wait_sec=90) -> bool:
    if not Path(TERMINAL_CMD[0]).exists():
        log(f"cannot start terminal: {TERMINAL_CMD[0]} not found")
        return False
    # The port must be free before launching, or the new instance shuts itself down.
    _evict_stale_terminal()
    log("starting Theta Terminal ...")
    try:
        subprocess.Popen(TERMINAL_CMD, cwd=str(TERMINAL_DIR),
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    except OSError as exc:
        log(f"failed to launch terminal: {exc!r}")
        return False
    for _ in range(wait_sec // 3):
        time.sleep(3)
        if terminal_up():
            log("terminal is answering")
            return _wait_for_history(wait_sec=45)
    log(f"terminal did not answer within {wait_sec}s")
    return False


def wait_for_open(target: dt.time) -> bool:
    """Sleep until `target` exchange time today. False if that moment has passed."""
    while True:
        now = now_et()
        # 15:30, or 12:30 on a scheduled half day. Without this the 13:30 to 15:00
        # invocations on a half day would each start both arms on a shut market.
        cutoff = _on_session_clock(now.date(), GIVE_UP_AFTER)
        if now.time() >= cutoff:
            log(f"it is already {now:%H:%M} ET, past the {cutoff:%H:%M} cutoff")
            return False
        if now.time() >= target:
            return True
        remaining = (dt.datetime.combine(now.date(), target) - now).total_seconds()
        # log sparsely: hourly when far out, every 5 min in the last quarter hour
        if remaining > 900:
            if int(remaining // 60) % 60 < 6:
                log(f"waiting {remaining/60:.0f} min until {target:%H:%M} ET")
            time.sleep(min(remaining - 900, 1800))
        else:
            log(f"waiting {remaining/60:.0f} min until {target:%H:%M} ET")
            time.sleep(min(remaining, 300))


def is_holiday(feed, symbols, day) -> bool:
    """Detected from data, not a hardcoded calendar that would go stale."""
    if now_et().time() < HOLIDAY_CHECK_AT:
        return False
    for sym in symbols:
        try:
            if len(feed.minute_bars(sym, day)) >= 5:
                return False
        except FeedOutage:
            return False
    return True


def _preflight(symbols) -> str:
    pf = subprocess.run(
        [sys.executable, "-m", "trade_analysis.live_lab.preflight",
         "--ignore-exposure", "--symbols", *symbols],
        capture_output=True, text=True,
        cwd=str(Path(__file__).resolve().parents[2]))
    return pf.stdout or ""


def _all_symbols(args) -> list[str]:
    """Every symbol either arm will touch, in a stable order.

    Preflight checks warmup bars and quote freshness per symbol, so it has to see the
    UNION. Checking only the options universe would let the shares arm start on 13 names
    nothing had verified -- and a missing warmup session there does not fail loudly, it
    quietly produces a session whose prior-day levels are wrong.
    """
    seen, out = set(), []
    for s in list(args.symbols) + list(getattr(args, "share_symbols", []) or []):
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _fatal_lines(out: str) -> list[str]:
    """Preflight FAILs that must abort EVERY arm.

    LAN exposure is deliberately not one: it is a real security issue but it does not
    corrupt data, and blocking collection on it just loses sessions.

    Neither are OPTIONS_TAG failures. The shares arm never calls an option endpoint, so
    an options entitlement lapse says nothing about whether its data is sound. On
    2026-09-08 the ThetaData subscription dropped to Stock: STANDARD / Options: FREE;
    four 403s from the options chain aborted BOTH arms, even though all fifteen
    underlyings were REAL-TIME and thirteen had full warmup. A frozen forward test lost
    a whole session of shares data to a failure in a different arm.

    Keyed on tokens, never on prose -- the exposure guard was once written as a substring
    match against the check's wording and silently stopped matching when that was
    reworded, turning a warning into an abort.
    """
    return [l for l in out.splitlines()
            if FAIL_MARK in l and EXPOSURE_TAG not in l and OPTIONS_TAG not in l]


def _options_blocked(out: str) -> list[str]:
    """Failures that disable the OPTIONS arm but leave the shares arm sound."""
    return [l for l in out.splitlines() if FAIL_MARK in l and OPTIONS_TAG in l]


def _drop_foreign_options(out: str, option_symbols) -> tuple[str, list[str]]:
    """Remove OPTIONS-tagged lines about symbols the options arm does not trade.

    Preflight checks option chains for the union of both arms' symbols, but the options
    arm only trades `option_symbols` (QQQ, SPY). On Fridays the sector ETFs list a weekly
    that expires the same day, and their thin chains carry quotes minutes old because
    nobody re-quotes them -- not because the feed is delayed. On 2026-10-02 three
    mid-session restarts (13:30, 14:00, 14:30) were each ABORTED on "XLY options DELAYED
    by ~21 min" while every underlying and both traded chains were REAL-TIME, losing the
    last 2.5 hours of the shares arm to a chain neither arm trades.

    Returns (report without those lines, the lines removed). Nothing else is touched: a
    DELAYED on QQQ/SPY options, or on any underlying, still decides the session exactly
    as before.
    """
    syms = {s.upper() for s in option_symbols}
    keep, dropped = [], []
    for l in out.splitlines():
        if OPTIONS_TAG in l:
            rest = l.split(OPTIONS_TAG, 1)[1].strip()
            sym = rest.split()[0].rstrip(":").upper() if rest else ""
            if sym and sym not in syms:
                dropped.append(l)
                continue
        keep.append(l)
    return "\n".join(keep), dropped


RECOVERY_LOOKBACK_DAYS = 7
RECOVERY_TIMEOUT_SEC = 2400

# --- terminal watchdog ----------------------------------------------------------------
# restart_terminal.py names the gap: a terminal that wedges while both arms stay healthy is
# never restarted, because supervise() only checks it on the arm-restart path -- and the
# arms survive a dead feed on purpose. A network change (home WiFi -> hotspot -> work
# WiFi) is the likely cause. So the supervisor now checks it itself, every minute of RTH.
TERMINAL_CHECK_SEC = 60
TERMINAL_DOWN_CHECKS = 2       # not answering at all for ~2 minutes -> restart
UPSTREAM_STUCK_CHECKS = 3      # answering, internet reachable, history failing ~3 min -> restart
TERMINAL_MAX_RESTARTS = 6      # per outage episode; past this a human is needed, not a loop
# specs/004 (2026-10-19). The cap used to be per SESSION and permanent: on 2026-10-05 and
# 10-06 six restarts were spent offline inside ~20 minutes and the watchdog then gave up
# until the close. On a commute day that turns the first long gap into a lost afternoon,
# even after the laptop reaches the next network. So: the budget comes back once the
# terminal has served history again for HEALTHY_RESET_CHECKS minutes, and past the cap it
# still tries once every SLOW_RETRY_SEC instead of never.
HEALTHY_RESET_CHECKS = 10
SLOW_RETRY_SEC = 900
UPSTREAM_HOST = "mdds-01.thetadata.us"


def _internet_up(timeout: float = 4.0) -> bool:
    """Can this machine reach the vendor at all? DNS + a TCP connect, both bounded.

    The distinction that matters: when the network is DOWN (in a car, between networks)
    restarting the terminal cannot help and only adds a cold start to the recovery. When
    the network is UP and the terminal still cannot serve history, the terminal is wedged
    on its old connection and a restart is exactly what fixes it.
    """
    import concurrent.futures as cf
    import socket
    try:
        with cf.ThreadPoolExecutor(max_workers=1) as ex:
            info = ex.submit(socket.getaddrinfo, UPSTREAM_HOST, 443,
                             type=socket.SOCK_STREAM).result(timeout=timeout)
        with socket.create_connection(info[0][4][:2], timeout=timeout):
            return True
    except Exception:                                        # noqa: BLE001
        return False


def _upstream_serving(timeout: float = 10.0) -> bool:
    """Does the terminal serve HISTORY (which goes through MDDS), not just a snapshot?"""
    day = now_et().date() - dt.timedelta(days=1)
    for _ in range(10):
        if _is_session(day):
            break
        day -= dt.timedelta(days=1)
    try:
        import httpx
        r = httpx.get(f"http://127.0.0.1:{TERMINAL_PORT}/v3/stock/history/ohlc",
                      params={"symbol": "QQQ", "start_date": day.isoformat(),
                              "end_date": day.isoformat(), "interval": "1h"},
                      timeout=timeout)
        return r.status_code == 200 and r.text.count("\n") > 1
    except Exception:                                        # noqa: BLE001
        return False


def _mdds_status(timeout: float = 4.0) -> str:
    """The terminal's own view of its history link: CONNECTED / UNVERIFIED / DISCONNECTED /
    ERROR (thetadata.net/docs/System). Logged for diagnosis; the decision uses a real
    history request, because a status string is a claim and served data is evidence."""
    try:
        import httpx
        return httpx.get(f"http://127.0.0.1:{TERMINAL_PORT}/v3/terminal/mdds/status",
                         timeout=timeout).text.strip()[:40]
    except Exception as exc:                                 # noqa: BLE001
        return f"unreachable ({type(exc).__name__})"


def _graceful_shutdown(wait_sec: float = 15.0) -> bool:
    """Ask the terminal to exit via its own endpoint, then wait for the port to free."""
    try:
        import httpx
        httpx.get(f"http://127.0.0.1:{TERMINAL_PORT}/v3/terminal/shutdown", timeout=5.0)
    except Exception:                                        # noqa: BLE001
        pass
    deadline = time.time() + wait_sec
    while time.time() < deadline:
        if not terminal_up(timeout=2.0):
            return True
        time.sleep(1.0)
    return False


class TerminalWatchdog:
    """Restart the terminal when it is wedged, never when the network is merely down."""

    def __init__(self, enabled: bool, day: dt.date):
        self.enabled, self.day = enabled, day
        self.down = self.stuck = self.restarts = self.healthy = 0
        self._last = 0.0
        self._last_restart = 0.0          # monotonic time of the last restart attempt
        self._gave_up_logged = False

    def check(self, now: dt.datetime, probes=None) -> str:
        """Returns what it concluded; never raises. `probes` injects fakes in tests."""
        p = probes or {"answering": terminal_up, "serving": _upstream_serving,
                       "internet": _internet_up, "restart": self._restart}
        if not self.enabled or now.date() != self.day or \
                not (dt.time(9, 25) <= now.time() < dt.time(16, 0)):
            return "idle"
        if time.monotonic() - self._last < TERMINAL_CHECK_SEC:
            return "waiting"
        self._last = time.monotonic()
        try:
            if not p["answering"]():
                self.healthy = 0
                # Ask about the network BEFORE spending a restart (specs/004). This branch
                # used to restart unconditionally, so a terminal that stopped answering
                # because the WiFi was gone was restarted into a network that was still
                # gone -- six times on 2026-10-05, all failed, budget spent while offline.
                if not p["internet"]():
                    self.down = self.stuck = 0
                    return "offline"
                self.down, self.stuck = self.down + 1, 0
                if self.down >= TERMINAL_DOWN_CHECKS:
                    return p["restart"]("not answering on 127.0.0.1:25503")
                return "down"
            self.down = 0
            if p["serving"]():
                self.stuck = 0
                self.healthy += 1
                if self.restarts and self.healthy >= HEALTHY_RESET_CHECKS:
                    log(f"[watchdog] terminal has served history for {self.healthy} checks; "
                        f"restart budget restored ({self.restarts} used in the last episode)")
                    self.restarts, self._gave_up_logged = 0, False
                return "ok"
            self.healthy = 0
            if not p["internet"]():
                self.stuck = 0          # offline: nothing a restart can fix
                return "offline"
            self.stuck += 1
            if self.stuck >= UPSTREAM_STUCK_CHECKS:
                return p["restart"]("answering, internet reachable, but history not "
                                    "served -- wedged on a dead upstream connection")
            return "stuck"
        except Exception as exc:                             # noqa: BLE001
            log(f"[watchdog] check failed and was ignored: {exc!r}")
            return "error"

    def _restart(self, why: str) -> str:
        self.down = self.stuck = 0
        if self.restarts >= TERMINAL_MAX_RESTARTS:
            if time.monotonic() - self._last_restart < SLOW_RETRY_SEC:
                # Said once per episode. It used to be said every minute until the close
                # (41 lines on 2026-10-05, 93 on 10-06), which buried everything else.
                if not self._gave_up_logged:
                    log(f"[watchdog] terminal {why}, but it has been restarted "
                        f"{self.restarts} times since it last served history -- leaving it "
                        f"for a human; one slow retry every {SLOW_RETRY_SEC // 60} min "
                        f"until the close")
                    self._gave_up_logged = True
                return "gave_up"
            log(f"[watchdog] terminal {why} (mdds status: {_mdds_status()}); slow retry "
                f"({SLOW_RETRY_SEC // 60} min since the last attempt)")
        else:
            self.restarts += 1
            log(f"[watchdog] terminal {why} (mdds status: {_mdds_status()}); restarting it "
                f"({self.restarts}/{TERMINAL_MAX_RESTARTS}). The arms keep running: they "
                f"freeze while it is down and catch up from history after (catchup.py).")
        self._last_restart = time.monotonic()
        _graceful_shutdown()
        _evict_stale_terminal()      # only kills it if the graceful path did not
        ok = start_terminal()
        log(f"[watchdog] terminal {'back up' if ok else 'STILL DOWN after restart'}")
        return "restarted" if ok else "restart_failed"


def _arm_dirs(lab_dir) -> dict[str, Path]:
    return {"options": Path(lab_dir), "shares": Path(lab_dir) / "shares"}


def _session_gaps(day: dt.date, lab_dir) -> list:
    """Windows during RTH on `day` in which the lab was not deciding entries, from either
    arm: the supervisor's own host_suspend rows AND the runners' `caught_up` events.

    2026-11-09: the host slept 14:11 -> 15:30, both arms replayed ~80 minutes from history
    with entries frozen, and the ledger still said COLLECTED because the supervisor had
    written no host_suspend row that day. A runner that had to catch up is a runner that
    was not running; its own event is evidence enough.
    """
    from .gap_recovery import catchup_windows, find_gaps, RTH_OPEN
    open_ = dt.datetime.combine(day, RTH_OPEN)
    close = dt.datetime.combine(day, session_close(day))     # 13:00 on a half day
    out = []
    for d in _arm_dirs(lab_dir).values():
        out += find_gaps(d, day)
        out += [(a, b) for a, b in catchup_windows(d, day) if a < close and b > open_]
    return sorted(set(out))


def _needs_recovery(day: dt.date, lab_dir) -> bool:
    """A gap during RTH, or a position closed after the close / on a stale mark -- and no
    gap_recovery correction recorded for that day yet."""
    from .gap_recovery import _jsonl
    dirs = _arm_dirs(lab_dir).values()
    if any(c.get("day") == day.isoformat()
           for d in dirs for c in _jsonl(d / "trade_corrections.jsonl")):
        return False
    if _session_gaps(day, lab_dir):
        return True
    for d in dirs:
        for t in _jsonl(d / "trades.jsonl"):
            if str(t.get("entry_ts", "")).startswith(day.isoformat()) and (
                    str(t.get("exit_ts", ""))[11:16] >= f"{session_close(day):%H:%M}"
                    or "mark" in str(t.get("exit_reason"))):
                return True
    return False


def recover_session_gaps(day: dt.date, lab_dir) -> None:
    """Resolve exits that a host suspend or outage stole, from history. Never raises.

    Runs after the session, when the terminal is up and nothing is trading. Also retries
    the last RECOVERY_LOOKBACK_DAYS, so a day whose recovery failed (network still down at
    16:00) is completed on the next session's evening rather than left incomplete. In a
    SUBPROCESS: the replay patches the store's clock, which must never leak into this one.
    """
    root = str(Path(__file__).resolve().parents[2])
    for back in range(RECOVERY_LOOKBACK_DAYS, -1, -1):
        d = day - dt.timedelta(days=back)
        try:
            if not _needs_recovery(d, lab_dir):
                continue
            log(f"[recovery] {d}: positions outlived a gap -- resolving exits from history")
            pr = subprocess.run(
                [sys.executable, "-m", "trade_analysis.live_lab.gap_recovery",
                 "--day", d.isoformat(), "--write", "--lab-dir", str(lab_dir)],
                cwd=root, capture_output=True, text=True, timeout=RECOVERY_TIMEOUT_SEC)
            keep = [l for l in (pr.stdout or "").splitlines()
                    if any(k in l for k in ('"written"', '"refused"', '"rule_agreement"',
                                            '"original_net"', '"recovered_net"',
                                            '"affected"'))]
            for l in keep:
                log("[recovery]   " + l.strip())
            if pr.returncode != 0:
                tail = ((pr.stderr or "").strip().splitlines() or [""])[-1]
                log(f"[recovery] {d}: exit {pr.returncode}; will retry next session. {tail}")
        except Exception as exc:                             # noqa: BLE001
            log(f"[recovery] {d}: failed and was ignored, will retry next session: {exc!r}")


def _kill_terminals(since: float | None = None) -> int:
    """Kill Theta Terminal processes -- the launcher and its children -- whether or not
    they are listening yet, started at or after `since` (epoch seconds; None = all).
    Returns how many were killed.

    _evict_stale_terminal only finds a terminal that holds the port. One launched with the
    network down never binds it: on 2026-10-07 the 16:30 pass launched one, it did not
    answer within 90s, and it was left running. When the network came back at ~19:00 it
    came up on its own, and the next terminal started beside it got
    `HTTP 478: Invalid session ID ... more than one terminal is running`.

    `since` keeps it to the terminal the caller launched: one that was already running
    may be the one a runner is using (review of 1d295bc).
    """
    try:
        import psutil
    except ImportError:
        log("cannot clean up the terminal: psutil not installed")
        return 0
    jar = TERMINAL_CMD[-1].lower()
    n = 0
    for p in psutil.process_iter(["cmdline"]):
        try:
            if jar not in " ".join(p.info["cmdline"] or []).lower():
                continue
            if since is not None and p.create_time() < since - 2.0:
                continue
            for c in p.children(recursive=True):
                c.kill()
                n += 1
            p.kill()
            n += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return n


STRANDED_MARGIN = dt.timedelta(minutes=3)    # the morning replay must end this long before START_AT
STRANDED_MIN_SEC = 240                       # with less time than this left, do not start one


def _log_once(lab_dir, day: dt.date, msg: str) -> None:
    """log(msg) unless today's log already holds it. The task fires every 30 minutes; a
    message about an EARLIER session that is still true is news once a day, not 6-26 times."""
    try:
        p = Path(lab_dir) / "logs" / f"{day.isoformat()}.log"
        if p.exists() and msg in p.read_text(encoding="utf-8", errors="replace"):
            return
    except OSError:
        pass
    log(msg)


NEWS_SNAPSHOT_TIMEOUT_SEC = 60


def run_news_snapshot(lab_dir, log=None) -> bool:
    """specs/001: one Finlight snapshot in the pre-open idle window. Never raises, never
    blocks the session for more than NEWS_SNAPSHOT_TIMEOUT_SEC. Returns True on exit 0."""
    log = log or globals()["log"]
    try:
        root = str(Path(__file__).resolve().parents[2])
        pr = subprocess.run([sys.executable, "-m", "trade_analysis.live_lab.news_snapshot",
                             "--lab-dir", str(lab_dir)], cwd=root, capture_output=True,
                            text=True, timeout=NEWS_SNAPSHOT_TIMEOUT_SEC)
        tail = ((pr.stdout or "").strip().splitlines() or [""])[-1]
        log(f"[news] {tail or 'no output'} (rc={pr.returncode})")
        return pr.returncode == 0
    except subprocess.TimeoutExpired:
        log(f"[news] snapshot timed out after {NEWS_SNAPSHOT_TIMEOUT_SEC}s; session continues")
        return False
    except Exception as exc:                                 # noqa: BLE001
        log(f"[news] snapshot failed and was ignored: {exc!r}")
        return False


def resolve_stranded(day: dt.date, lab_dir, before: dt.date, deadline: dt.datetime | None = None,
                     may_start_terminal: bool = False) -> None:
    """Give positions an earlier session never closed their exits, from history. Never raises.

    2026-10-05 and 10-06 left 134 positions with no exit row: the hotspot died before the
    close and stayed down, so there was no catch-up, no flatten and no row, and
    recover_session_gaps cannot see a position without a row (stranded.py). This runs in
    the idle half hour before START_AT, after the close, and from the evening invocations
    -- never while a runner trades; stranded.pending also refuses today's book before
    SETTLED_AT. A terminal it LAUNCHED is shut again -- including one that never answered,
    which would otherwise come up later beside the next one (_kill_terminals) -- so the
    session that follows starts exactly as it always has. In a SUBPROCESS, like
    recover_session_gaps, because the replay patches the store's clock.
    """
    launched = None
    try:
        from .lock import held
        if held("runner", lab_dir) or held("shares_runner", Path(lab_dir) / "shares"):
            # A runner outlived its supervisor (Windows leaves children running). Its book is
            # live and it may be using the terminal: replay nothing, start and kill nothing.
            log("[stranded] a runner still holds its lock; leaving the terminal and book alone")
            return
        from .stranded import pending
        # Every status is settled now -- replayed, or closed at the flagged 15:55 estimate
        # (stranded.py, 2026-10-21). "Left for a human" left 09-08 and 09-10 open for six
        # weeks and printed them up to 26 times a day.
        todo = pending(lab_dir, before)
        if not todo:
            return
        timeout = float(RECOVERY_TIMEOUT_SEC)
        if deadline is not None:
            timeout = min(timeout, (deadline - now_et()).total_seconds())
            if timeout < STRANDED_MIN_SEC:
                log("[stranded] too close to the session to replay; retried after the close")
                return
        if not terminal_up():
            if not may_start_terminal:
                log("[stranded] terminal is down; retried at the next window")
                return
            _evict_stale_terminal()
            launched = time.time()
            if not start_terminal():
                log("[stranded] terminal would not start; retried at the next window")
                return
        names = ", ".join(i["arm"] + " " + i["session_date"] for i in todo)
        _log_once(lab_dir, day, f"[stranded] positions left without an exit ({names}); "
                                f"resolving from history")
        root = str(Path(__file__).resolve().parents[2])
        pr = subprocess.run(
            [sys.executable, "-m", "trade_analysis.live_lab.stranded",
             "--before", before.isoformat(), "--write", "--lab-dir", str(lab_dir)],
            cwd=root, capture_output=True, text=True, timeout=timeout)
        for l in (pr.stdout or "").splitlines():
            if l.startswith("[stranded]"):
                _log_once(lab_dir, day, l)
        if pr.returncode != 0:
            tail = ((pr.stderr or "").strip().splitlines() or [""])[-1]
            _log_once(lab_dir, day, f"[stranded] exit {pr.returncode}; retried at the next "
                                    f"window. {tail}")
    except subprocess.TimeoutExpired:
        log("[stranded] replay ran out of time; retried at the next window")
    except Exception as exc:                                 # noqa: BLE001
        log(f"[stranded] failed and was ignored, retried at the next window: {exc!r}")
    finally:
        if launched is not None:
            _graceful_shutdown()
            _kill_terminals(since=launched)


def _gate_verdict(out: str, options_only: bool = False) -> tuple[str, str] | None:
    """What a preflight report means for the session, in the order autostart always
    applied it: None = run; ("all", reason) = stop every arm; ("options", reason) = stop
    the options arm and keep shares.

    Extracted unchanged from main() so the pre-open check and the post-open re-check --
    which now runs while the runners are live -- cannot judge the same report differently.
    Note the precedence is inherited, not redesigned: ANY line saying DELAYED stops every
    arm, including an options-only delay, exactly as before 2026-09-24.
    """
    if any("DELAYED" in l for l in out.splitlines()):
        return ("all", "feed is DELAYED; prices would be stale")
    if _fatal_lines(out):
        return ("all", "preflight data failure(s)")
    if _options_blocked(out):
        if options_only:
            return ("all", "options is the only requested arm and it is blocked")
        return ("options", f"{len(_options_blocked(out))} OPTIONS-only failure(s)")
    return None


class _Child:
    """One supervised runner: its command, its process, its restart budget."""

    def __init__(self, name, cmd, root):
        self.name, self.cmd, self.root = name, cmd, root
        self.proc = None
        self.restarts = 0
        self.rc = 0
        self.done = False           # finished normally; do not restart
        self._thread = None

    def start(self):
        self.proc = subprocess.Popen(
            self.cmd, cwd=self.root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, encoding="utf-8", errors="replace")
        # Relay the child's output through THIS process's stdout, which is the Tee. Without
        # this the child inherits the console handle directly and every line exists only in
        # the terminal window -- lost the moment it is closed.
        self._thread = threading.Thread(target=self._relay, daemon=True)
        self._thread.start()

    def _relay(self):
        try:
            for line in self.proc.stdout:
                print(line.rstrip(), flush=True)
        except (ValueError, OSError):
            pass

    def poll(self):
        return None if self.proc is None else self.proc.poll()

    def terminate(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.terminate()
            except OSError:
                pass


def build_specs(args) -> list[tuple[str, list[str]]]:
    """The arms to supervise. Separated out so tests can inject fakes.

    The two arms take DIFFERENT universes, and must. `--symbols` used to be forwarded to
    both, which would now be actively wrong:

      * the OPTIONS arm cannot broaden at all. There is no single-name option entitlement
        on this subscription tier and no 0DTE listed on these names anyway, and `symbols`
        is inside its config hash -- widening it would fork 1f7247d7839d9950 and throw
        away the trades collected since 2026-08-28 in exchange for nothing.
      * the SHARES arm broadens to the 15 names the spread survey cleared, because its
        edge is 3.34 bp and spread comes straight off that.
    """
    specs = []
    if not getattr(args, "no_options", False):
        specs.append(("options", [sys.executable, "-m",
                                  "trade_analysis.live_lab.runner",
                                  "--symbols", *args.symbols,
                                  "--lab-dir", args.lab_dir,
                                  "--contracts", str(args.contracts)]))
    if not getattr(args, "no_shares", False):
        specs.append(("shares", [sys.executable, "-m",
                                 "trade_analysis.live_lab.shares_runner",
                                 "--symbols", *args.share_symbols,
                                 "--lab-dir",
                                 str(Path(args.lab_dir) / "shares")]))
    return specs


def supervise(args, day: dt.date, specs=None, child_cls=None, post_open=None) -> int:
    """Keep every arm alive until the close, restarting any that dies early.

    A runner exiting is NOT the same as the session being over. It can die on an unhandled
    error, a Theta Terminal restart, a network stack reset, or the machine waking from
    sleep -- and before this loop existed, any of those silently ended collection for the
    day while the log still said "runner exited rc=0".

    Restarting is lossless: each arm checkpoints its open positions after every tick and
    reloads them on start, so it resumes holding exactly what it was holding. The recovery
    file is stamped with its session date, so a restart on a LATER day refuses stale
    positions rather than marking expired contracts against a new day.

    Two arms run side by side and are supervised independently:
      options  the frozen 0DTE test          -> live_lab_data/
      shares   IntradayMomentumBoundary etc. -> live_lab_data/shares/
    They share nothing but the feed; neither can affect the other's counts.

    `post_open`, if given, is `(at: dt.time, check)`: once the clock passes `at`, `check()`
    runs ONCE and returns None, ("all", reason) or ("options", reason). The named arms are
    stopped and marked done so they are not restarted. This is how the freshness gate runs
    now that the runners start before the open instead of after it.
    """
    root = str(Path(__file__).resolve().parents[2])
    specs = build_specs(args) if specs is None else specs
    cls = child_cls or _Child
    children = [cls(n, c, root) for n, c in specs]
    for ch in children:
        log(f"starting {ch.name} arm")
        ch.start()

    pending = {}                    # name -> monotonic time at which to restart
    gate_pending = post_open is not None
    watchdog = TerminalWatchdog(bool(getattr(args, "start_terminal", False)), day)
    # specs/001: say so, loudly and at once, when this machine's clock is off. Measures
    # only; never sets the clock and never changes what the arms do. Same enable flag as
    # the watchdog, so tests and hand runs stay offline.
    clockwatch = ClockWatch(day, log=log, enabled=bool(getattr(args, "start_terminal", False)))
    done_after, hard_stop = session_end_times(day)
    while True:
        now = now_et()
        watchdog.check(now)
        clockwatch.check(now)
        if gate_pending and now.date() == day and now.time() >= post_open[0]:
            gate_pending = False
            verdict = post_open[1]()
            if verdict:
                scope, reason = verdict
                for ch in children:
                    if not ch.done and (scope == "all" or ch.name == scope):
                        log(f"stopping {ch.name} arm: {reason}")
                        ch.terminate()
                        ch.done = True
                        pending.pop(ch.name, None)
        alive = [ch for ch in children if not ch.done and ch.poll() is None]
        if all(ch.done for ch in children):
            log("every arm has finished; nothing left to supervise")
            break
        # Past RUNNER_DONE_AFTER we stop RESTARTING, but we do NOT kill: each runner still
        # has to flatten at 15:55, write its daily summary and exit at 16:00. Killing it
        # here loses every position that was open at the close, and the summary with it.
        if now.date() != day or now.time() >= hard_stop:
            if alive:
                # A runner that has just woken from a host suspend breaks its own loop
                # (now >= RTH_CLOSE), then flattens and writes its summary in seconds.
                # On 2026-09-10 this backstop fired ONE SECOND after the wake and killed
                # it mid-recovery -- costing the EOD flatten, 32 positions and the daily
                # summary. Killing a healthy shutdown is the more expensive mistake, so
                # wait for it before reaching for terminate().
                log(f"{now:%H:%M:%S} ET -- past the {hard_stop:%H:%M} backstop and "
                    f"{len(alive)} arm(s) are still alive; giving them "
                    f"{HARD_STOP_GRACE_SEC}s to flatten and write before terminating")
                deadline = time.monotonic() + HARD_STOP_GRACE_SEC
                while time.monotonic() < deadline:
                    if all(ch.poll() is not None for ch in alive):
                        log("all arms exited on their own inside the grace window")
                        break
                    time.sleep(2)
                still = [ch.name for ch in alive if ch.poll() is None]
                if still:
                    log(f"grace window expired; terminating: {', '.join(still)}")
            for ch in children:
                ch.terminate()
            break
        if now.time() >= done_after:
            if alive:
                _sleep_watched(args.lab_dir, 5)   # let them flatten and write the summary
                continue
            break

        for ch in children:
            if ch.done:
                continue
            rc = ch.poll()
            if rc is None:
                continue
            ch.rc = rc
            if rc == EXIT_ALREADY_RUNNING:
                log(f"{ch.name}: another instance holds the lock -- not restarting")
                ch.done = True
                continue
            if ch.name not in pending:
                ch.restarts += 1
                if ch.restarts > MAX_RESTARTS:
                    log(f"{ch.name}: exited rc={rc} but has already restarted "
                        f"{MAX_RESTARTS} times; giving up rather than thrashing")
                    ch.done = True
                    continue
                wait = RESTART_BACKOFF[min(ch.restarts - 1, len(RESTART_BACKOFF) - 1)]
                log(f"{ch.name}: exited rc={rc} at {now:%H:%M:%S} ET, before the close -- "
                    f"restart {ch.restarts}/{MAX_RESTARTS} in {wait}s")
                pending[ch.name] = time.monotonic() + wait
            elif time.monotonic() >= pending[ch.name]:
                del pending[ch.name]
                if not terminal_up():
                    log("Theta Terminal is down as well")
                    if args.start_terminal:
                        start_terminal()
                ch.start()
        _sleep_watched(args.lab_dir, 5)

    for ch in children:
        log(f"{ch.name} arm finished rc={ch.rc} after {ch.restarts} restart(s)")
    return max((ch.rc for ch in children), default=0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Unattended launcher for the live lab.")
    ap.add_argument("--symbols", nargs="+", default=["QQQ", "SPY"],
                    help="OPTIONS arm universe. Frozen: widening it forks the "
                         "config hash and discards the trades collected so far.")
    ap.add_argument("--share-symbols", nargs="+", default=list(BROAD_UNIVERSE),
                    help="SHARES arm universe; defaults to the 15 names the "
                         "spread survey cleared.")
    ap.add_argument("--lab-dir", default=str(DEFAULT_LAB_DIR))
    ap.add_argument("--start-terminal", action="store_true")
    ap.add_argument("--now", action="store_true", help="skip the wait and start immediately")
    ap.add_argument("--contracts", type=float, default=1.0)
    ap.add_argument("--no-options", action="store_true",
                    help="run only the shares arm (options entitlement lapsed, etc.)")
    ap.add_argument("--no-shares", action="store_true",
                    help="run only the frozen options arm")
    # Archiving is ON by default, and that is the point: the six-session hole on
    # 2026-09-09..16 happened because committing the record was a manual step that
    # someone had to remember. An opt-in safeguard is the safeguard that was already
    # failing.
    ap.add_argument("--no-archive", action="store_true",
                    help="do not commit live_lab_data at the end of the session")
    ap.add_argument("--no-push", action="store_true",
                    help="commit the session record but do not push it")
    args = ap.parse_args(argv)

    day = now_et().date()
    sys.stdout = Tee(Path(args.lab_dir) / "logs" / f"{day.isoformat()}.log")
    # stderr too. A traceback on stderr under Task Scheduler goes nowhere, which is
    # how a NameError that killed a whole session left no trace but a log that simply
    # stopped mid-sentence.
    sys.stderr = sys.stdout

    log("=" * 66)
    log(f"autostart invoked | local {dt.datetime.now():%H:%M:%S} | symbols {args.symbols}")

    if day.weekday() >= 5:
        log(f"{day} is a weekend; nothing to do")
        ledger.record(day, "NOT_A_SESSION", "weekend", args.lab_dir)
        return 0

    # The scheduled task repeats through the day so a machine that boots late, or a
    # supervisor that dies with its whole process tree, still gets the lab running. That
    # only works if a second invocation is a no-op while one is already alive.
    # Fill in the records the lab could not write for itself -- days the machine was
    # off, or a session that started and never recorded an end.
    for _w in ledger.reconcile(args.lab_dir):
        log("ledger backfill: " + _w["date"] + " -> " + _w["outcome"])

    guard = SingleInstance("autostart", args.lab_dir)
    if not guard.acquire():
        log(f"another autostart is already supervising ({guard.holder()}); exiting")
        return 0

    # Installed AFTER the lock so a duplicate invocation that exits immediately does not
    # leave a stray assertion behind.
    log(f"host suspend guard: {hold_system_awake()}")

    # The idle half hour before START_AT settles a previous session's stranded positions. A
    # late boot skips it; the after-close pass below and the evening invocations retry.
    morning_deadline = dt.datetime.combine(day, START_AT) - STRANDED_MARGIN
    if not args.now and now_et() < morning_deadline:
        resolve_stranded(day, args.lab_dir, before=day, deadline=morning_deadline,
                         may_start_terminal=args.start_terminal)
        run_news_snapshot(args.lab_dir)                     # specs/001; collection only

    if not args.now and not wait_for_open(START_AT):
        # The evening invocations (the task repeats until 16:30 ET) land here. On 2026-10-05
        # the network came back at 16:26, after the session's own pass had failed.
        resolve_stranded(day, args.lab_dir, before=day + dt.timedelta(days=1),
                         may_start_terminal=args.start_terminal)
        return 0

    if not terminal_up():
        log("Theta Terminal is not answering on 127.0.0.1:25503")
        if not args.start_terminal or not start_terminal():
            log("ABORT: no feed")
            ledger.record(day, "ABORTED", "no feed: Theta Terminal would not start", args.lab_dir)
            return 2
    elif not _wait_for_history(wait_sec=UPSTREAM_WAIT_SEC, lab_dir=args.lab_dir):
        # The terminal was ALREADY up, and until now that meant the historical upstream
        # was never checked -- `_wait_for_history` only ran off the back of
        # `start_terminal()`. But the common failure on this lab is not a dead terminal,
        # it is a live terminal whose MDDS link died when the machine moved between WiFi
        # and a phone hotspot. `terminal_up()` keeps returning 200 throughout, because it
        # asks `/stock/snapshot/quote`, which the terminal serves from its own process.
        #
        # So preflight went straight on to request history bars, collected
        # `HTTP 503: Unable to resolve host mdds-01.thetadata.us`, and aborted the
        # session on a condition that fixes itself in under a minute. 2026-08-28 lost a
        # session to exactly this, and 2026-09-01 logged 202 of those 503s.
        #
        # Waiting here costs minutes of a pre-open window that is otherwise idle, and
        # the ledger records the wait either way, so a genuinely dead upstream is still
        # an ABORT with its reason -- just not a premature one.
        log("ABORT: terminal is up but its historical upstream is not serving")
        ledger.record(day, "ABORTED",
                      f"upstream unreachable for {UPSTREAM_WAIT_SEC}s "
                      f"(terminal answering, MDDS not); network transition?",
                      args.lab_dir)
        return 2

    feed = ThetaLiveFeed()
    if is_holiday(feed, args.symbols, day):
        log(f"no bars for any symbol well after the open -- {day} looks like a market "
            f"holiday; exiting rather than idling")
        ledger.record(day, "NOT_A_SESSION", "no bars well after the open; market holiday", args.lab_dir)
        feed.close()
        return 0
    feed.close()

    # ---- structural preflight, pre-open ------------------------------------
    # Whether this run can judge freshness at all: before the open every quote is
    # "UNVERIFIABLE", so a delayed feed would sail through and the re-check below must run
    # once the market opens. A late boot that starts after the open gets a real verdict
    # from this one run and needs no re-check.
    pre_open = now_et().time() < FRESHNESS_AT
    log("running preflight (structural, pre-open) ...")
    out = _preflight(_all_symbols(args))
    for line in out.splitlines():
        log("  " + line)
    # The full report stays in the log above; the gate only judges the chains the
    # options arm can actually trade.
    out, foreign = _drop_foreign_options(out, args.symbols)
    if foreign:
        log(f"ignoring {len(foreign)} options check(s) on symbols the options arm does "
            f"not trade ({', '.join(sorted({l.split(OPTIONS_TAG, 1)[1].split()[0].rstrip(':') for l in foreign}))})")
    if _fatal_lines(out):
        log("ABORT: structural preflight failed")
        ledger.record(day, "ABORTED", "structural preflight failed", args.lab_dir)
        return 3

    blocked = _options_blocked(out)
    if blocked and not getattr(args, "no_options", False):
        log(f"{len(blocked)} OPTIONS-only failure(s); the options arm cannot run:")
        for l in blocked:
            log("   " + l.strip())
        if getattr(args, "no_shares", False):
            log("ABORT: options is the only requested arm and it is blocked")
            ledger.record(day, "ABORTED", "options is the only requested arm and it is blocked", args.lab_dir)
            return 3
        log("continuing with the SHARES arm alone -- it touches no option endpoint, and")
        log("losing its session to a failure in the other arm is a worse outcome.")
        args.no_options = True

    if any("DELAYED" in l for l in out.splitlines()):
        log("ABORT: the feed is DELAYED. Entries and exits would be priced off stale")
        ledger.record(day, "ABORTED", "feed is DELAYED; prices would be stale", args.lab_dir)
        log("       quotes, which corrupts the record rather than merely degrading it.")
        return 3
    if EXPOSURE_TAG in out:
        log("WARNING: the paid feed is exposed to the LAN. Not blocking the session --")
        log("         it is a security issue, not a data-integrity one -- but fix it.")

    # ---- freshness re-check, AFTER the open, WHILE the runners are live ------
    # Until 2026-09-24 the runners were held until this passed, at 09:33-09:35, which
    # blinded both arms to the open (see FRESHNESS_AT). It is still the gate that turns a
    # delayed feed into an ABORTED day; it just no longer delays the start. Run on the
    # OPTIONS symbols only: whether the feed is delayed is a property of the feed, not of
    # a symbol, and a two-symbol preflight keeps its load off the terminal during the very
    # minutes the runners need it. Per-symbol staleness on the shares universe is refused
    # at the point of use by shares_runner's own STALE_QUOTE_SEC.
    gate_state: dict = {}

    def _post_open_gate():
        log(f"re-running preflight for FEED FRESHNESS on {args.symbols} "
            f"(market now open, runners already live) ...")
        out2 = _preflight(list(args.symbols))
        for line in out2.splitlines():
            log("  " + line)
        verdict = _gate_verdict(out2, options_only=getattr(args, "no_shares", False))
        if verdict is None:
            log("freshness re-check clean")
        elif verdict[0] == "all":
            log(f"ABORT: {verdict[1]} -- stopping every arm")
            ledger.record(day, "ABORTED", verdict[1], args.lab_dir)
            gate_state["aborted"] = verdict[1]
        elif getattr(args, "no_options", False):
            verdict = None          # the options arm was never started
        else:
            log(f"{verdict[1]}; stopping the OPTIONS arm, shares continues")
        return verdict

    post_open = (FRESHNESS_AT, _post_open_gate) if pre_open and not args.now else None

    # ---- run, supervised --------------------------------------------------
    log("preflight clean; starting runner")
    # The ledger makes a gap in the record readable. Written locally, needing no feed
    # and no entitlement, so it survives exactly the failures it documents.
    #
    # ledger.record() never raises -- but on 2026-09-09 this line still killed the
    # session, because the ARGUMENT EXPRESSION was evaluated first and called a function
    # that does not exist (_arm_specs; the real name is build_specs). A NameError in an
    # argument list is outside the callee's protection, so 'never raises' bought nothing.
    # Anything computed for the ledger is therefore computed defensively, here, first.
    try:
        arm_names = [n for n, _ in build_specs(args)]
    except Exception as exc:                                 # noqa: BLE001
        log(f"could not list arms for the ledger: {exc!r}")
        arm_names = None
    try:
        ledger.note_opened(day, args.lab_dir, arms=arm_names)
    except Exception as exc:                                 # noqa: BLE001
        log(f"ledger note_opened failed, continuing anyway: {exc!r}")
    rc = supervise(args, day, post_open=post_open)
    if gate_state.get("aborted"):
        # ABORTED is already the day's record. note_finished would append COLLECTED after
        # it, and the ledger ranks a day by its BEST state -- the abort would vanish.
        rc = 3
    else:
        # 2026-09-25 read COLLECTED although the host slept 15:39 -> 16:19 and the 15:55
        # flatten never ran. A session that lost minutes to a suspend is PARTIAL, whatever
        # its start time was.
        try:
            gaps = _session_gaps(day, args.lab_dir)
        except Exception as exc:                             # noqa: BLE001
            gaps = []
            log(f"could not read suspend gaps: {exc!r}")
        try:
            if gaps:
                span = ", ".join(f"{a:%H:%M}-{b:%H:%M}" for a, b in gaps)
                ledger.record(day, "PARTIAL", f"lab not running during RTH ({span}): host suspend "
                              f"or dead feed, entries frozen; exits of positions open across it "
                              f"are recovered from history",
                              args.lab_dir, supervisor_rc=rc)
            else:
                ledger.note_finished(day, args.lab_dir, supervisor_rc=rc)
        except Exception as exc:                             # noqa: BLE001
            log(f"ledger note_finished failed: {exc!r}")

    # Complete the record before archiving it: any position that outlived a gap gets its
    # real exit from history, appended as a correction (never an edit).
    recover_session_gaps(day, args.lab_dir)
    # Positions with no row at all -- the network died before the close and stayed down.
    resolve_stranded(day, args.lab_dir, before=day + dt.timedelta(days=1))

    # Make the day durable off this disk. Runs AFTER note_finished so the ledger line it
    # commits is the terminal one, and after the runners have written their daily files.
    #
    # This is here because committing by hand was the plan and the plan produced a
    # six-session hole: on 2026-09-16 the repository stopped at 09-08 while six later
    # sessions existed only on this machine. See research/live_lab_coverage_audit.md.
    #
    # archive_session never raises and never returns non-zero into `rc` -- the session's
    # exit code reports the session, not the bookkeeping. A failed push is expected on a
    # bad network and is not a failure: the commit is already local and the next
    # successful push carries it.
    if not args.no_archive:
        try:
            from .archive import archive_session
            archive_session(day, args.lab_dir, push=not args.no_push, log=log)
        except Exception as exc:                             # noqa: BLE001
            log(f"archive failed and was ignored: {exc!r}")

    # Defined on the suspend-guard branch but never called. Not a leak -- the assertion
    # is per-thread and dies with the process, which is why nothing broke -- but the
    # release belongs HERE, after the archive, not earlier: the push can take tens of
    # seconds and letting the host sleep through it is how the day's record stays on one
    # disk, which is the thing the archive exists to prevent.
    release_system_awake()
    return rc


if __name__ == "__main__":
    sys.exit(main())
