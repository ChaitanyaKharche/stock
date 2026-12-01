"""GAP RECOVERY -- resolve the exits a gap stole, from history, through the runner's own code.

    python -m trade_analysis.live_lab.gap_recovery --day 2026-09-25            # report only
    python -m trade_analysis.live_lab.gap_recovery --day 2026-09-25 --write    # append corrections

WHY THIS EXISTS
---------------
2026-09-25: the host suspended from 15:39:33 to 16:19:09 despite the suspend guard, and the
network was down from ~15:57. The 15:55 flatten never ran. When the shares arm woke at
16:19 it closed its 22 open positions at whatever the feed said then, which was
after-hours NBBO: two XLP longs were "sold" at 76.66, 6.2% below entry, on a day XLP did
not fall 6%. Those 22 rows carry -$1,478.61 that describe a laptop lid, not a rule.

The runner cannot know what happened while it was not running. History can: every 1m bar
and NBBO minute of the gap sits on the vendor's servers.

WHAT IT DOES, AND THE LINES IT DOES NOT CROSS
---------------------------------------------
  * EXITS ONLY, for positions that were genuinely open when the gap began. It never opens
    a position. A signal that would have fired during the gap was never decided before its
    price existed, so it does not belong to the forward test.
  * APPEND-ONLY. trades.jsonl is never edited. A correction is appended to
    trade_corrections.jsonl beside it: the original row, the recovered exit, the gap and
    the method. `apply_corrections` gives readers the corrected view; the raw record stays
    as observed. A record that silently rewrites itself is not a record.
  * IT DECIDES NOTHING ITSELF. The whole session is replayed through SharesLab._manage /
    LiveLab._manage_open on history. Every position is injected at its real entry and
    rebuilt exactly as the runner held it -- for shares by re-evaluating the setup at its
    entry bar, and refusing any position whose recomputed decision differs from the
    recorded one. So the code that made every other exit today makes these.
  * IT CHECKS ITSELF FIRST. Every position that closed normally before the gap is replayed
    too, from its entry, and must exit by the SAME RULE as live (stop, target, time, trail,
    eod). Below MIN_AGREEMENT nothing is written: a replay that cannot reproduce the exits
    it can see has no business supplying the ones it cannot.

    CORRECTED 2026-09-25, and recorded rather than quietly changed: the gate first
    required the same rule AND the same minute. On 2026-09-25 that measured 59% (19 of 32)
    and refused. Every miss but one was the same rule one bar early or late -- e.g. a stop
    at 10:05 replayed vs 10:06 live. The cause is the data, not the replay: the vendor
    REVISES bars after the fact (late prints), so a bar's final low can touch a stop its
    first-published low did not. Exit rule agreement on the same 32 was 97% (31 of 32).
    The gate now tests what recovery depends on -- that the same rule fires -- and minute
    agreement is reported beside it, never hidden. Consequence, stated plainly: a
    recovered exit is what the rules produce on the vendor's FINAL bars, and may sit a bar
    away from where a live runner on first-print bars would have fired.
  * Positions that were open at a gap are managed only from the gap's start, so a
    revised bar before the gap cannot exit them earlier than the live record says.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import tempfile
from collections import defaultdict
from pathlib import Path

from . import backfill as BF
from . import store as S
from .clock import eod_flat, session_close

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "live_lab_data"
MIN_AGREEMENT = 0.90
MIN_CHECKS = 20     # fewer checkable exits than this cannot vouch for a replay
MATCH_MINUTES = 1
RTH_OPEN, RTH_CLOSE = dt.time(9, 30), dt.time(16, 0)
LAST_JOIN = dt.time(15, 54)      # a deferred position joining later would miss the 15:55 flatten


def _close(day: dt.date) -> dt.datetime:
    """The session's end on `day` -- 13:00 on a scheduled half day (amendment 2026-11-30)."""
    return dt.datetime.combine(day, session_close(day))


def _last_join(day: dt.date) -> dt.datetime:
    """One minute before the day's flatten: LAST_JOIN on a full day, 12:54 on a half day."""
    return dt.datetime.combine(day, eod_flat(day)) - dt.timedelta(minutes=1)
TICK = dt.timedelta(minutes=1)
GAP_RE = re.compile(r"between (\d\d:\d\d:\d\d) and (\d\d:\d\d:\d\d)")
ARM_DIR = {"options": LAB, "shares": LAB / "shares"}


def _jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue                       # one bad line must not blind the whole tool
    return out


def _ts(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s)


# --------------------------------------------------------------------------- gaps

def find_gaps(arm_dir: Path, day: dt.date) -> list[tuple[dt.datetime, dt.datetime]]:
    """Host-suspend windows during RTH, merged when they are back to back."""
    raw = []
    for r in _jsonl(arm_dir / "outages.jsonl"):
        if r.get("kind") != "host_suspend" or not str(r.get("ts", "")).startswith(day.isoformat()):
            continue
        m = GAP_RE.search(r.get("detail", ""))
        if m:
            a, b = (dt.datetime.combine(day, dt.time.fromisoformat(x)) for x in m.groups())
            raw.append((a, b))
    merged: list[list[dt.datetime]] = []
    for a, b in sorted(raw):
        if merged and (a - merged[-1][1]).total_seconds() <= 60:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    open_, close = dt.datetime.combine(day, RTH_OPEN), _close(day)
    return [(a, b) for a, b in merged if a < close and b > open_]


def catchup_windows(arm_dir: Path, day: dt.date) -> list[tuple[dt.datetime, dt.datetime]]:
    """[since, until] spans the runner ITSELF already replayed from history, minute by
    minute, through its own exit code -- catchup.py's `caught_up` events."""
    out = []
    for e in _jsonl(arm_dir / "events.jsonl"):
        if e.get("kind") != "caught_up" or not str(e.get("since", "")).startswith(day.isoformat()):
            continue
        try:
            out.append((_ts(e["since"]), _ts(e["until"])))
        except (KeyError, TypeError, ValueError):
            continue
    return sorted(out)


def uncovered(gap, covered, min_sec: float = 60.0) -> list[tuple[dt.datetime, dt.datetime]]:
    """The parts of `gap` no catch-up replayed: the minutes nobody managed.

    CORRECTED 2026-10-08. A suspend used to count as a gap in full. That day the host slept
    15:13-15:31, the catch-up replayed 15:12-15:51 at the real minutes, the 15:55 flatten
    ran live -- and this pass still re-priced all 40 positions open across the suspend,
    replacing live fills with history estimates (net 49 cents, by luck). An exit is only
    stolen if no runner managed the minutes it could have fired in. Slivers under a minute
    are dropped: a catch-up starts at the runner's last good tick, so what precedes it was
    managed live.
    """
    pieces = [tuple(gap)]
    for c0, c1 in covered:
        nxt = []
        for p0, p1 in pieces:
            if c1 <= p0 or c0 >= p1:
                nxt.append((p0, p1))
                continue
            if p0 < c0:
                nxt.append((p0, c0))
            if c1 < p1:
                nxt.append((c1, p1))
        pieces = nxt
    return [(a, b) for a, b in pieces if (b - a).total_seconds() >= min_sec]


def open_across(entry: dt.datetime, exit_: dt.datetime, gaps) -> list[tuple]:
    """Every unmanaged stretch that began while the position was open."""
    return sorted({(a, b) for a, b in gaps if entry < a <= exit_})


def verdict(gaps, live: dict, rec: dict, grade: str) -> str | None:
    """None: the correction stands. Otherwise why the live exit stands instead.

    `gaps` is EVERY unmanaged stretch the position was open across, or [(x, x)] for a live
    exit at/after 16:00 or on a stale mark (never a real fill). Shared by recover() and
    the audit so the rule that writes a correction and the rule that audits it cannot
    drift apart.

    CORRECTED 2026-10-08 (second review): only the FIRST stretch was looked at. On 09-18
    the host slept 14:21-14:34 and again 15:03-15:55; a replay stop at 15:51, inside the
    second sleep, was judged "after the gap ended" and two real steals were retracted.

    CORRECTED 2026-10-08 (review): a correction used to stand whenever the replay differed
    from live at all. On 09-24 that replaced a live 15:57 flatten -- late because of a
    network freeze, not the 14:55-15:27 sleep -- with a 15:55 history quote; on 09-18 an
    ESTIMATE (parameters unknown, 15:55 flatten assumed) replaced stops live saw fire at
    14:38-14:54, after the runner woke. Once the runner is managing again its exit is an
    observation; the replay may only override it with an exit INSIDE the unmanaged
    stretch, or with a different rule from a real rebuild (a trail raised inside the gap).
    """
    gaps = [tuple(g) for g in gaps]
    same_rule = rec.get("exit_reason") == live.get("exit_reason")
    if same_rule and _minutes_apart(rec["exit_ts"], live["exit_ts"]) <= MATCH_MINUTES:
        return "replay exits by the same rule within a minute of live"
    t = _ts(rec["exit_ts"])
    if grade == "estimated" and _ts(live["exit_ts"]) <= t + TICK:
        # An estimate knows only "the 15:55 flatten" (its parameters are unknown). It can
        # correct a live exit made LATER than that -- after-hours, on a stale mark -- but a
        # live fill taken by then, even on the wake-up tick, is a real in-session quote.
        return "an estimate only assumes the 15:55 flatten, and live closed no later than that"
    if not gaps or any(a == b for a, b in gaps) or any(a <= t <= b + TICK for a, b in gaps):
        return None
    if grade == "estimated":
        return "an estimate cannot override an exit live made outside every unmanaged stretch"
    if same_rule:
        return "same rule as live, outside every unmanaged stretch: the live exit stands"
    return None


def gate(validation: dict | None) -> dict:
    """{grade: None if this day's self-check lets that grade through, else why not}.

    CORRECTED 2026-10-08 (second review): the EXACT pool decided the whole day whenever it
    was non-empty. 09-11 was refused on 4 of 5 exact checks although the approximate pool
    agreed on 61 of 62 -- leaving 32 exits on after-hours prices -- while 09-17, 09-18 and
    09-24 passed on 2-6 exact checks and then wrote dozens of APPROXIMATE rows. Now the
    pooled checks must number MIN_CHECKS and agree MIN_AGREEMENT, and a grade with enough
    checks of its own must pass on them too.
    """
    grades = ("exact", "approximate", "estimated")
    if not validation:
        return {g: "no self-check recorded" for g in grades}
    ex, ap = validation["exact"], validation["approximate"]
    n = ex["checked"] + ap["checked"]
    pooled = (ex["same_rule"] + ap["same_rule"]) / n if n else 0.0
    if n < MIN_CHECKS:
        return {g: f"only {n} exits could be checked; needs {MIN_CHECKS}" for g in grades}
    if pooled < MIN_AGREEMENT:
        return {g: f"replay reproduced the exit rule of {pooled:.0%} of {n} checkable exits; "
                   f"needs {MIN_AGREEMENT:.0%}" for g in grades}
    out = {"estimated": None}
    for g, v in (("exact", ex), ("approximate", ap)):
        own = v.get("rule_agreement")
        out[g] = (f"{g} rebuilds reproduced {own:.0%} of {v['checked']}; needs {MIN_AGREEMENT:.0%}"
                  if v["checked"] >= MIN_CHECKS and own is not None and own < MIN_AGREEMENT else None)
    return out


def affected(trades: list[dict], gaps) -> dict[int, tuple]:
    """index -> gap, for trades that were OPEN when a gap began (or closed after 16:00)."""
    out = {}
    for i, t in enumerate(trades):
        e, x = _ts(t["entry_ts"]), _ts(t["exit_ts"])
        for g in gaps:
            if e < g[0] <= x:
                out[i] = g
                break
        else:
            if x.time() >= session_close(x.date()) or "stale_mark" in str(t.get("exit_reason")):
                out[i] = (x, x)
    return out


def _same_state(a: dict, b: dict) -> bool:
    if set(a) - {"provenance"} != set(b) - {"provenance"}:
        return False
    for k, v in a.items():
        if k == "provenance":
            continue
        w = b[k]
        if isinstance(v, (int, float)) and isinstance(w, (int, float)):
            if abs(v - w) > 1e-6 * max(1.0, abs(v)):
                return False
        elif isinstance(v, dict) and isinstance(w, dict):
            if not _same_state(v, w):
                return False
        elif v != w:
            return False
    return True


# --------------------------------------------------------------------------- replays

def _clock_patch(module) -> BF.SimClock:
    clock = BF.SimClock()
    module.now_et = clock
    S._now = clock
    return clock


def _drive(lab, clock, day, tick_fn, flatten_reason, deferred):
    """Step the session minute by minute. `deferred` holds (activate_at, position) pairs:
    positions that were OPEN when a gap began join the book only at the gap's start, so
    the replay manages them only over minutes the live runner never saw. Managing them from
    their entry would let a vendor-revised bar exit them earlier than live did -- a
    'recovery' that contradicts the record it is meant to complete."""
    t = dt.datetime.combine(day, RTH_OPEN) + BF.TICK_OFFSET
    close = _close(day)
    # CORRECTED 2026-10-08: a position due to join at or after 16:00 (a live exit after the
    # close, or a stranded book managed past 15:55) never entered the book, was never
    # flattened, and always came back "not replayable". It joins by LAST_JOIN instead.
    last = _last_join(day)
    while t < close:
        clock.now = t
        if hasattr(lab, "_chain_cache"):
            lab._chain_cache.clear()
        for item in [d for d in deferred if min(d[0], last) <= t]:
            deferred.remove(item)
            lab.open_pos.append(item[1])
        tick_fn(t, day)
        t += TICK
    clock.now = close
    lab._flatten_all(close, reason=flatten_reason)


def replay_shares(day: dt.date, trades: list[dict], arm_dir: Path,
                  activate: dict | None = None, extra: list | None = None) -> tuple[dict, list]:
    """Replay the day's share positions through SharesLab._manage. -> (by signal_id, problems)

    `activate` maps signal_id -> the instant a gap began; those positions are rebuilt at
    their entry bar but managed only from that instant. Every other position is managed
    from its entry, which is what makes the self-check possible.

    `extra` is (instant, SharePos) pairs for positions that have NO trade row -- already
    built, joining the book at that instant (stranded.py)."""
    activate = activate or {}
    deferred: list = list(extra or [])
    from . import shares_runner as SR
    clock = _clock_patch(SR)
    lab = SR.SharesLab(sorted({t["symbol"] for t in trades} | {p.symbol for _, p in deferred}),
                       lab_dir=tempfile.mkdtemp(prefix="gaprec_shares_"))
    lab.feed = BF.HistoryFeed(lab.feed, clock, day)
    clock.now = dt.datetime.combine(day, BF.WARMUP_AT)
    if not lab.warmup(day):
        raise RuntimeError("warmup failed on history")
    sigs = S.read_signals(arm_dir, day)        # archived or active, that session only
    decisions = {d["signal_id"]: d for d in sigs if d.get("phase") == "DECISION"}
    # From 2026-09-25 the FILL row carries the exit parameters the runner actually held,
    # which makes a rebuild EXACT. Older rows do not, and must be recomputed -- see below.
    fills = {d["signal_id"]: d for d in sigs if d.get("phase") == "FILL" and "stop" in d}
    at = defaultdict(list)
    for t in trades:
        at[(t["symbol"], t["entry_bar_ts"])].append(t)
    problems, quality = [], {}

    def inject(sym, sess, bar, ctx1, ctx5, quote, now):
        for t in at.pop((sym, bar["ts"].isoformat()), []):
            sid = t["signal_id"]
            setup = lab._setups.get(t["setup_id"])
            if setup is None:
                problems.append((sid, "unknown setup"))
                continue
            f = fills.get(sid)
            if f is not None:
                params = {k: f.get(k) for k in ("stop", "target", "time_exit_min",
                                                "bar_exit", "trailing")}
                state = (decisions.get(sid) or {}).get("state") or {}
                quality[sid] = "exact (recorded at entry)"
            else:
                # Recomputing on HISTORY bars. The vendor's final bars are not the bars the
                # runner saw live -- late prints revise volume and extremes -- so indicator
                # inputs (ATR, MACD, VWAP) come out a few percent different. Measured
                # 2026-09-25: 81 of 165 recomputed decisions differed, 45 did not re-fire.
                # A re-fire in the same direction is used and labelled APPROXIMATE; anything
                # else is not rebuilt at all.
                ctx = ctx1 if setup.timeframe == "1m" else ctx5
                sig = None if ctx is None else setup.evaluate(ctx)
                if sig is None or sig.direction != t["direction"]:
                    problems.append((sid, "setup does not re-fire on history bars"))
                    continue
                params = {"stop": sig.stop, "target": sig.target,
                          "time_exit_min": sig.time_exit_min, "bar_exit": sig.bar_exit,
                          "trailing": sig.trailing}
                state = sig.state
                dec = decisions.get(sid) or {}
                quality[sid] = ("exact (recomputed, decision identical)"
                                if _same_state(dec.get("state") or {}, sig.state or {})
                                else "approximate (recomputed on history bars)")
            pos = SR.SharePos(
                setup_id=t["setup_id"], symbol=sym, direction=t["direction"],
                entry_ts=t["entry_ts"], entry_bar_ts=t["entry_bar_ts"],
                entry_px=t["entry_px"], shares=t["shares"],
                spread_bp=t.get("entry_spread_bp") or 0.0, state=state,
                timeframe=setup.timeframe, signal_id=sid, **params)
            if sid in activate:
                deferred.append((activate[sid], pos))
            else:
                lab.open_pos.append(pos)

    lab._enter = inject
    _drive(lab, clock, day, lab._tick, "eod", deferred)
    problems += [(t["signal_id"], "entry bar never replayed") for v in at.values() for t in v]
    out = {r["signal_id"]: {**r, "rebuild": quality.get(r["signal_id"])}
           for r in _jsonl(Path(lab.store.root) / "trades.jsonl")}

    # For positions that could not be rebuilt: the one exit that needs no parameters is the
    # 15:55 flatten. Priced at the real NBBO of the minute the runner would have used.
    # Labelled ESTIMATE -- it assumes no stop, target or trail fired inside the gap.
    for sid, _ in problems:
        t = next((x for x in trades if x["signal_id"] == sid), None)
        if t is None:
            continue
        clock.now = dt.datetime.combine(day, eod_flat(day)) + TICK + BF.TICK_OFFSET
        q = lab.feed.stock_quote(t["symbol"])
        if q is None:
            continue
        px = q["bid"] if t["direction"] == "long" else q["ask"]
        pnl = t["shares"] * ((px - t["entry_px"]) if t["direction"] == "long"
                             else (t["entry_px"] - px))
        out.setdefault(sid, {"signal_id": sid, "exit_ts": clock.now.isoformat(), "exit_px": px,
                             "exit_reason": "eod_estimate", "pnl_net": round(pnl, 4),
                             "rebuild": "estimate (parameters unknown; 15:55 flatten assumed)"})
    return out, problems


def replay_options(day: dt.date, trades: list[dict], arm_dir: Path,
                   activate: dict | None = None, extra: list | None = None) -> tuple[dict, list]:
    """Replay the day's option positions through LiveLab._manage_open. -> (by position_id, problems)

    Option trade rows already carry every exit parameter the runner held (stop, target,
    time and bar exits, trailing, state), so every rebuild here is EXACT.

    `extra` is (instant, Position) pairs for positions that have NO trade row -- already
    built, joining the book at that instant (stranded.py)."""
    activate = activate or {}
    deferred: list = list(extra or [])
    from . import runner as R
    from .positions import Position
    from .setups import by_id
    clock = _clock_patch(R)
    lab = R.LiveLab(sorted({t["symbol"] for t in trades} | {p.symbol for _, p in deferred}),
                    lab_dir=tempfile.mkdtemp(prefix="gaprec_options_"))
    lab.feed = BF.HistoryFeed(lab.feed, clock, day)
    clock.now = dt.datetime.combine(day, BF.WARMUP_AT)
    if not lab.warmup(day):
        raise RuntimeError("warmup failed on history")
    fields = set(Position.__dataclass_fields__)
    reset = {"exit_ts": None, "exit_bid": None, "exit_underlying": None, "exit_reason": None,
             "trigger_level": None, "bars_held": 0, "mfe_opt": 0.0, "mae_opt": 0.0,
             "mfe_opt_ts": None, "mae_opt_ts": None, "mfe_und": 0.0, "mae_und": 0.0,
             "last_bid": None, "last_underlying": None}
    at = defaultdict(list)
    for t in trades:
        at[(t["symbol"], t["entry_bar_ts"])].append(
            Position(**{**{k: v for k, v in t.items() if k in fields}, **reset}))

    def inject(sym, sess, bar_ts, tf, quote, now, day_):
        keep = []
        for p in at.pop((sym, bar_ts.isoformat()), []):
            s = by_id.get(p.setup_id)
            if s is None or s.timeframe != tf:
                keep.append(p)
            elif p.position_id in activate:
                deferred.append((activate[p.position_id], p))
            else:
                lab.open_pos.append(p)
        if keep:
            at[(sym, bar_ts.isoformat())] = keep

    lab._evaluate = inject
    _drive(lab, clock, day, lab._tick, "shutdown", deferred)
    problems = [(p.position_id, "entry bar never replayed") for v in at.values() for p in v]
    out = {r["position_id"]: r for r in _jsonl(Path(lab.store.root) / "trades.jsonl")}
    return out, problems


# --------------------------------------------------------------------------- recovery

def _minutes_apart(a: str, b: str) -> float:
    return abs((_ts(a) - _ts(b)).total_seconds()) / 60.0


def _grade(r) -> str:
    q = str((r or {}).get("rebuild") or "exact")
    return "estimated" if q.startswith("estimate") else \
           "approximate" if q.startswith("approximate") else "exact"


def validate(normal: list[dict], replayed: dict, key: str) -> tuple[dict, float]:
    """The self-check, shared with stranded.py so the two gates cannot drift apart: do the
    exits live DID record come out by the same rule on replay? -> (block, rule agreement)."""
    def same_rule(t):
        r = replayed.get(t[key])
        return r is not None and r["exit_reason"] == t["exit_reason"]

    def same_minute(t):
        r = replayed.get(t[key])
        return same_rule(t) and _minutes_apart(r["exit_ts"], t["exit_ts"]) <= MATCH_MINUTES

    val = {}
    for g_ in ("exact", "approximate"):
        pool = [t for t in normal if t[key] in replayed and _grade(replayed[t[key]]) == g_]
        rule = sum(same_rule(t) for t in pool)
        minute = sum(same_minute(t) for t in pool)
        val[g_] = {"checked": len(pool), "same_rule": rule, "same_rule_and_minute": minute,
                   "rule_agreement": round(rule / len(pool), 4) if pool else None,
                   "minute_agreement": round(minute / len(pool), 4) if pool else None}
    val["not_rebuilt"] = sum(1 for t in normal if t[key] not in replayed
                             or _grade(replayed[t[key]]) == "estimated")
    gate_pool = "exact" if val["exact"]["checked"] else "approximate"
    agreement = val[gate_pool]["rule_agreement"] or 0.0
    return {**val, "gate_pool": gate_pool, "min_required": MIN_AGREEMENT,
            "gate": "same exit RULE as live on >= min_required of checkable "
                    "exits; exit MINUTE agreement is reported, not gated"}, agreement


def recover(day: dt.date, arm: str, write: bool = False, lab_dir: Path | None = None) -> dict:
    arm_dir = Path(lab_dir) if lab_dir else ARM_DIR[arm]
    key = "signal_id" if arm == "shares" else "position_id"
    trades = [t for t in _jsonl(arm_dir / "trades.jsonl") if t["entry_ts"][:10] == day.isoformat()]
    suspends = find_gaps(arm_dir, day)
    caught_up = catchup_windows(arm_dir, day)
    open_, close = dt.datetime.combine(day, RTH_OPEN), _close(day)
    gaps = [(max(a, open_), min(b, close)) for g in suspends for a, b in uncovered(g, caught_up)
            if a < close and b > open_]
    hit = affected(trades, gaps)
    iso = lambda ws: [[a.isoformat(), b.isoformat()] for a, b in ws]   # noqa: E731
    rep = {"day": day.isoformat(), "arm": arm, "suspends": iso(suspends),
           "caught_up": iso(caught_up), "gaps": iso(gaps), "affected": len(hit), "written": 0}
    if not hit:
        if write:
            _mark_run(arm_dir, rep)
        return rep
    replay = replay_shares if arm == "shares" else replay_options
    replayed, problems = replay(day, trades, arm_dir,
                                activate={trades[i][key]: g[0] for i, g in hit.items()})

    normal = [t for i, t in enumerate(trades) if i not in hit]
    rep["validation"], agreement = validate(normal, replayed, key)
    rep["problems"] = len(problems)

    rows = []
    for i, g in sorted(hit.items()):
        t = trades[i]
        r = replayed.get(t[key])
        base = {"kind": "gap_recovery", "arm": arm, "day": day.isoformat(), "key": key,
                key: t[key], "setup_id": t["setup_id"], "symbol": t["symbol"],
                "gap": [g[0].isoformat(), g[1].isoformat()],
                "original": {k: t.get(k) for k in ("exit_ts", "exit_px", "exit_bid",
                                                   "exit_reason", "pnl_net") if k in t}}
        if r is None or _ts(r["exit_ts"]) < g[0]:
            why = ("not replayable" if r is None else
                   f"replay exited at {r['exit_ts'][11:16]}, before the gap, which live did not")
            rows.append({**base, "status": "unrecoverable", "why": why})
            continue
        spans = [g] if g[0] == g[1] else open_across(_ts(t["entry_ts"]), _ts(t["exit_ts"]), gaps)
        base["gaps"] = [[a.isoformat(), b.isoformat()] for a, b in spans]
        why = verdict(spans, t, r, _grade(r))
        if why:
            # Nothing was stolen. A history estimate of an exit live observed is worse
            # than the fill that was actually observed.
            rows.append({**base, "status": "live_confirmed", "why": why})
            continue
        status = {"exact": "recovered", "approximate": "recovered_approximate",
                  "estimated": "estimated"}[_grade(r)]
        rows.append({**base, "status": status, "rebuild": r.get("rebuild"),
                     "recovered": {k: r.get(k) for k in ("exit_ts", "exit_px", "exit_bid",
                                                         "exit_reason", "pnl_net") if k in r},
                     "delta_pnl": round((r.get("pnl_net") or 0) - (t.get("pnl_net") or 0), 4)})
    rep["rows"] = rows
    rep["original_net"] = round(sum(trades[i]["pnl_net"] or 0 for i in hit), 2)
    rep["recovered_net"] = round(sum((x.get("recovered") or x["original"])["pnl_net"] or 0
                                     for x in rows), 2)
    rep["by_status"] = {s: sum(1 for x in rows if x["status"] == s)
                        for s in ("recovered", "recovered_approximate", "estimated",
                                  "unrecoverable", "live_confirmed")}

    allowed = gate(rep["validation"])
    rep["gate"] = allowed
    grade_of = {"recovered": "exact", "recovered_approximate": "approximate", "estimated": "estimated"}
    writable = [x for x in rows if x["status"] in grade_of]
    if writable and all(allowed[grade_of[x["status"]]] for x in writable):
        rep["refused"] = next(allowed[grade_of[x["status"]]] for x in writable)
    if write:
        if rep.get("refused"):
            _mark_run(arm_dir, rep)
            return rep
        path = arm_dir / "trade_corrections.jsonl"
        done = {(c.get("kind"), c.get(key)) for c in _jsonl(path)}
        stamp = dt.datetime.now().isoformat(timespec="seconds")
        with open(path, "a", encoding="utf-8") as fh:
            for x in rows:
                if (x["kind"], x[key]) in done or x["status"] not in grade_of                         and x["status"] != "unrecoverable":
                    continue
                if x["status"] in grade_of and allowed[grade_of[x["status"]]]:
                    continue          # this grade did not pass the day's self-check
                fh.write(json.dumps({**x, "validation": rep["validation"], "written_at": stamp,
                                     "method": "history 1m bars + 1m NBBO/chain replayed through "
                                               "the runner's own exit code (gap_recovery.py)"})
                         + "\n")
                rep["written"] += 1
        _mark_run(arm_dir, rep)
    return rep


def _mark_run(arm_dir: Path, rep: dict) -> None:
    """One line per completed run, so autostart does not redo a day it has already settled
    (including 'nothing to recover' and 'refused'). A run that CRASHED writes nothing and
    is retried -- that is the case the retry exists for."""
    with open(arm_dir / "trade_corrections.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"kind": "gap_recovery_run", "day": rep["day"], "arm": rep["arm"],
                             "affected": rep["affected"], "written": rep["written"],
                             "refused": rep.get("refused"),
                             "validation": rep.get("validation"),
                             "at": dt.datetime.now().isoformat(timespec="seconds")}) + "\n")


def apply_corrections(trades: list[dict], corrections: list[dict], key: str,
                      include=("recovered",)) -> list[dict]:
    """The corrected view. Originals are untouched; a corrected row says so.

    Only EXACT recoveries are applied by default. Pass include=("recovered",
    "recovered_approximate", "estimated") for a best-available view, and say so.

    Lines are read in file order and the latest one for a position wins, so a later
    `retracted` line (see `retract`) restores the live row without deleting anything.
    """
    fix: dict = {}
    for c in corrections:
        if c.get("kind") != "gap_recovery" or c.get(key) is None:
            continue
        if c.get("status") == "retracted":
            fix.pop(c[key], None)
        elif c.get("status") in include:
            fix[c[key]] = c
    out = []
    for t in trades:
        c = fix.get(t.get(key))
        out.append(t if c is None else {**t, **c["recovered"], "corrected": "gap_recovery",
                                        "original_exit": c["original"]})
    return out


GRADE_OF = {"recovered": "exact", "recovered_approximate": "approximate", "estimated": "estimated"}


def _day_gaps(arm_dir: Path, day: dt.date) -> list[tuple]:
    """The day's unmanaged stretches, exactly as recover() computes them."""
    caught_up = catchup_windows(arm_dir, day)
    open_, close = dt.datetime.combine(day, RTH_OPEN), _close(day)
    return [(max(a, open_), min(b, close)) for g in find_gaps(arm_dir, day)
            for a, b in uncovered(g, caught_up) if a < close and b > open_]


def judge(c: dict, entry: dt.datetime | None, day_gaps, caught_up) -> str | None:
    """None if correction `c` should be in force under the current rules, else why not.

    Judged from what the correction recorded (its window, original and recovered exit,
    the day's self-check) plus the day's unmanaged stretches -- no replay needed. The
    correction's own window is included, so one written for a window passed in by hand
    (2026-10-02's network freeze) is judged on that window."""
    o, r = c["original"], c["recovered"]
    a, b = (_ts(x) for x in c["gap"])
    if a == b:                           # closed at/after 16:00 or on a stale mark
        spans = [(a, b)]
    else:
        x = _ts(o["exit_ts"])
        pool = set(day_gaps) | set(uncovered((a, b), caught_up))
        spans = [] if entry is None else open_across(entry, x, pool)
        if not spans:
            return ("no unmanaged minute while it was open: the catch-up replayed the gap "
                    "at the real minutes, so the live exit stands")
    blocked = gate(c.get("validation")).get(GRADE_OF[c["status"]])
    if blocked:
        return f"the day's self-check does not vouch for it: {blocked}"
    return verdict(spans, o, r, GRADE_OF[c["status"]])


def audit(arm_dir: Path, day: dt.date, key: str) -> tuple[list, list]:
    """-> (retract, reinstate), each [(correction, why)].

    retract:   corrections in force that the current rules would not write.
    reinstate: corrections a later line retracted that the current rules WOULD write --
               the second review found two real 09-18 steals retracted by the first-gap
               bug. The latest line per position wins in apply_corrections, so a
               reinstatement is simply the correction appended again."""
    caught_up = catchup_windows(arm_dir, day)
    day_gaps = _day_gaps(arm_dir, day)
    entry = {t.get(key): _ts(t["entry_ts"]) for t in _jsonl(arm_dir / "trades.jsonl")
             if str(t.get("entry_ts", ""))[:10] == day.isoformat()}
    latest: dict = {}
    last_real: dict = {}
    for c in _jsonl(arm_dir / "trade_corrections.jsonl"):
        if c.get("kind") != "gap_recovery" or c.get("day") != day.isoformat() or not c.get(key):
            continue
        latest[c[key]] = c
        if c.get("status") in GRADE_OF:
            last_real[c[key]] = c
    retract_, reinstate = [], []
    for k, c in latest.items():
        if c.get("status") in GRADE_OF:
            why = judge(c, entry.get(k), day_gaps, caught_up)
            if why:
                retract_.append((c, why))
        elif c.get("status") == "retracted" and k in last_real:
            if judge(last_real[k], entry.get(k), day_gaps, caught_up) is None:
                reinstate.append((last_real[k], "the current rules write this correction"))
    return retract_, reinstate


def overcorrections(arm_dir: Path, day: dt.date, key: str) -> list[tuple[dict, str]]:
    """Corrections in force that the current rules would not write (see audit)."""
    return audit(arm_dir, day, key)[0]


def reconcile(arm_dir: Path, day: dt.date, key: str, write: bool = False,
              note: str = "") -> tuple[list, list]:
    """Bring the corrections for `day` in line with the current rules by APPENDING lines:
    `retracted` for each over-correction, the correction again for each reinstatement.
    Nothing is deleted; apply_corrections reads the latest line per position."""
    retract_, reinstate = audit(arm_dir, day, key)
    if write and (retract_ or reinstate):
        stamp = dt.datetime.now().isoformat(timespec="seconds")
        suffix = f" ({note})" if note else ""
        with open(arm_dir / "trade_corrections.jsonl", "a", encoding="utf-8") as fh:
            for c, why in retract_:
                fh.write(json.dumps({"kind": "gap_recovery", "status": "retracted",
                                     "arm": c.get("arm"), "day": c.get("day"), "key": key,
                                     key: c[key], "setup_id": c.get("setup_id"),
                                     "symbol": c.get("symbol"),
                                     "retracts_written_at": c.get("written_at"),
                                     "why": why + suffix, "written_at": stamp}) + "\n")
            for c, why in reinstate:
                fh.write(json.dumps({**c, "reinstated": True,
                                     "reinstates_written_at": c.get("written_at"),
                                     "why": why + suffix, "written_at": stamp}) + "\n")
    return retract_, reinstate


def retract(arm_dir: Path, day: dt.date, key: str, write: bool = False,
            note: str = "") -> list[tuple[dict, str]]:
    """reconcile(), returning only the retractions (kept for callers and tests)."""
    return reconcile(arm_dir, day, key, write, note)[0]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--day", required=True)
    ap.add_argument("--arm", choices=["shares", "options", "both"], default="both")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--retract", action="store_true",
                    help="list (with --write: retract) corrections the current rule would not write")
    ap.add_argument("--note", default="", help="appended to each retraction's reason")
    ap.add_argument("--lab-dir", default=str(LAB))
    a = ap.parse_args(argv)
    day = dt.date.fromisoformat(a.day)
    dirs = {"options": Path(a.lab_dir), "shares": Path(a.lab_dir) / "shares"}
    for arm in (["shares", "options"] if a.arm == "both" else [a.arm]):
        if a.retract:
            key = "signal_id" if arm == "shares" else "position_id"
            bad, back = reconcile(dirs[arm], day, key, write=a.write, note=a.note)
            delta = (sum((c["original"].get("pnl_net") or 0) - (c["recovered"].get("pnl_net") or 0)
                         for c, _ in bad)
                     + sum((c["recovered"].get("pnl_net") or 0) - (c["original"].get("pnl_net") or 0)
                           for c, _ in back))
            done = " DONE" if a.write else ""
            print(f"{arm} {day}: {len(bad)} to retract, {len(back)} to reinstate{done}; "
                  f"the corrected total moves by {delta:+.2f}")
            for tag, rows in (("retract", bad), ("reinstate", back)):
                for c, why in rows:
                    o, r = c["original"], c["recovered"]
                    print(f"  {tag:<10}{c['setup_id']:<24}{c['symbol']:<6}live "
                          f"{o.get('exit_reason')!s:<9}{o['exit_ts'][11:16]} {o.get('pnl_net') or 0:+8.2f}"
                          f"   recovery {r.get('exit_reason')!s:<9}{r['exit_ts'][11:16]} "
                          f"{r.get('pnl_net') or 0:+8.2f}   {why[:60]}")
            continue
        rep = recover(day, arm, write=a.write, lab_dir=dirs[arm])
        print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, indent=1))
        for x in rep.get("rows", []):
            o, r = x["original"], x.get("recovered") or {}
            print(f"  {x['setup_id']:<24}{x['symbol']:<6}{x['status']:<14}"
                  f"orig {o.get('exit_reason')!s:<15}{o.get('pnl_net') or 0:>+9.2f}  ->  "
                  f"{r.get('exit_reason')!s:<8}{r.get('exit_ts', '')[11:16]:>6}"
                  f"{(r.get('pnl_net') or 0):>+10.2f}   {x.get('why', '')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
