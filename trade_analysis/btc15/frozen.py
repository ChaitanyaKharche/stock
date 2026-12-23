"""The one frozen rule, its scheduled check, and its read-out. No orders, ever.

    python -m trade_analysis.btc15.frozen             # the scheduled check: counts only, no result
    python -m trade_analysis.btc15.frozen --reveal    # the result. Meant for the checkpoint.

The rule and every number below were fixed in `research/btc15/preregistration.md` and committed
before the first window they apply to opened. Changing any of them needs a dated amendment
there; a test pins them.

WHY THE SCHEDULED CHECK SHOWS NO MONEY: looking at a running total every day and stopping
when it looks good (or bad) is how a coin flip gets mistaken for a rule. So the check prints
how many windows were recorded, traded and skipped, and why, and nothing about who won. The
result is printed only when asked for with --reveal.

THE FEES ARE UNVERIFIED. They are the published schedule as read on 2026-12-21, not a charge
seen on an order ticket. The read-out says so and shows the result under other fee readings.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import subprocess
import sys
from pathlib import Path

from . import feed, paper
from .recorder import DEFAULT_OUT, ROOT, WINDOW, hold_lock, read_rows, status

FROZEN = {
    "rule": "favourite",
    "minute": 7.5,                       # half way through the 15 minutes
    "contracts": 10,
    "fee_rate": 0.07,                    # UNVERIFIED: exchange, published
    "broker_fee": 0.01,                  # UNVERIFIED: Robinhood "at most 1 cent", taken as on top
    "from": "2026-12-22T09:00:00Z",      # the first window that counts opens at this moment
    "checkpoint": 400,                   # trades at which the result is first read. A review, not proof
}
FEE_UNVERIFIED = ("FEES UNVERIFIED: published schedule (exchange 0.07 x price x (1 - price), "
                  "broker 1 cent a contract on top), not yet seen on a real order ticket.")
# ADDED 2026-12-22, AFTER THE FREEZE. Not the frozen test; shown beside it, never instead of it.
# Robinhood Derivatives "Standard Pricing Fee Schedule" (document stamp 20261204) and its help
# page "Event contracts overview", both read 2026-12-22:
#   commission = k x price x (1 - price) x contracts, k = 10% without Gold, 5% with Gold,
#   rounded up to the cent; the help page adds "a maximum commission rate of $0.01 per
#   contract", the schedule itself states no maximum;
#   exchange fee for KalshiEx products through Robinhood: 1 cent a contract, a side.
# Holding to the result is one side. Published, official; still not seen on an order ticket.
PUBLISHED_FEES = (                       # label, k, exchange cents as dollars, commission cap
    ("without Gold", 0.10, 0.01, 0.01),
    ("with Gold", 0.05, 0.01, 0.01),
    ("without Gold, if the 1 cent maximum did not apply", 0.10, 0.01, None),
    ("with Gold, if the 1 cent maximum did not apply", 0.05, 0.01, None),
)
SEED = 20261222
DRAWS = 10000


def evaluate(data_dir=DEFAULT_OUT, delay_rows: int = 1, slip: float = 0.0,
             fee_rate: float | None = None, broker_fee: float | None = None,
             fee_cap: float | None = None):
    """(trades, counts) for the frozen rule on the windows that closed after the freeze.

    Every trade carries what always-yes and always-no made on the same window at the same
    moment (`pnl_yes`, `pnl_no`), so the three are compared on identical windows."""
    quotes, results, conflicts = paper.load(data_dir)
    last = max((feed.parse_time(rows[-1]["ts"]) for rows in quotes.values()), default=None)
    still_open = [t for t, rows in quotes.items()
                  if (feed.parse_time(rows[-1].get("close")) or last) > last]
    for t in still_open:                                   # not over yet: not a window to count
        del quotes[t]
    trades, counts = paper.replay(
        quotes, results, paper.favourite(FROZEN["minute"]),
        FROZEN["fee_rate"] if fee_rate is None else fee_rate,
        FROZEN["broker_fee"] if broker_fee is None else broker_fee,
        contracts=FROZEN["contracts"], delay_rows=delay_rows, slip=slip, since=FROZEN["from"],
        both_sides=True, fee_cap=fee_cap)
    counts["conflicting_results"] = len(conflicts)
    return trades, counts


def coverage(data_dir=DEFAULT_OUT) -> dict:
    """Windows that SHOULD exist since the freeze, counted from the clock."""
    start = feed.parse_time(FROZEN["from"])
    last = None
    seen = set()
    for path in sorted(Path(data_dir).glob("quotes-*.jsonl")):
        for r in read_rows(path):
            ts, opened = feed.parse_time(r.get("ts")), feed.parse_time(r.get("open"))
            if ts is None or opened is None:
                continue
            last = ts if last is None or ts > last else last
            if opened >= start:
                seen.add(int(opened.timestamp()))
    if last is None or last <= start:
        return {"expected": 0, "seen": 0, "never_seen": 0, "last": last}
    expected = int((last.timestamp() - start.timestamp()) // WINDOW)
    closed = {k for k in seen if k + WINDOW <= last.timestamp()}
    return {"expected": expected, "seen": len(closed), "never_seen": expected - len(closed),
            "last": last}


def interval(values, groups=None, draws: int = DRAWS, seed: int = SEED):
    """95% range for the SUM of `values` by resampling. With `groups` (one label per value)
    whole groups are resampled together, which is the honest version when trades on the same
    day are not independent. None when there is too little to resample."""
    if groups is None:
        blocks = [[v] for v in values]
    else:
        by = {}
        for v, g in zip(values, groups):
            by.setdefault(g, []).append(v)
        blocks = list(by.values())
    if len(blocks) < 2:
        return None
    rng = random.Random(seed)
    sums = [sum(b) for b in blocks]
    n = len(sums)
    out = sorted(sum(rng.choices(sums, k=n)) for _ in range(draws))
    return out[int(0.025 * draws)], out[int(0.975 * draws) - 1]


def _money(x) -> str:
    return f"-${-x:,.2f}" if x < 0 else f"${x:,.2f}"


def _range(r) -> str:
    return "too few to say" if r is None else f"{_money(r[0])} to {_money(r[1])}"


def blind_report(data_dir=DEFAULT_OUT) -> str:
    """What the schedule prints. Nothing in it depends on who won."""
    trades, counts = evaluate(data_dir)
    cov = coverage(data_dir)
    s = status(data_dir)
    skipped = {k: v for k, v in counts.items()
               if k not in ("markets", "traded", "before_start", "conflicting_results") and v}
    lines = [
        f"frozen rule: {FROZEN['rule']} at minute {FROZEN['minute']:g}, {FROZEN['contracts']} contracts, "
        f"windows from {FROZEN['from']}",
        f"windows since the freeze: {cov['expected']} should exist, {cov['seen']} recorded, "
        f"{cov['never_seen']} never seen",
        f"traded: {counts['traded']} of the {FROZEN['checkpoint']} needed for the first read",
        f"recorded but not traded: {skipped or 'none'}",
        f"whole recording: {s['complete']} windows complete, {len(s['holed'])} with a silence over "
        f"60 s, {len(s['missing'])} missing; network gaps {s['gaps']} ({s['gap_seconds']} s); "
        f"errors {s['errors']}; clock warnings {s['skew_events']}",
    ]
    if counts["conflicting_results"]:
        lines.append(f"WARNING: {counts['conflicting_results']} results are flagged or conflict; not scored")
    if counts["traded"] >= FROZEN["checkpoint"]:
        lines.append("CHECKPOINT REACHED. Read it with: python -m trade_analysis.btc15.frozen --reveal")
    else:
        lines.append("result not shown: the checkpoint has not been reached")
    return "\n".join(lines)


def reveal_report(data_dir=DEFAULT_OUT) -> str:
    trades, counts = evaluate(data_dir)
    n = len(trades)
    lines = [blind_report(data_dir).rsplit("\n", 1)[0], "", FEE_UNVERIFIED]
    if n < FROZEN["checkpoint"]:
        lines.append(f"EARLY LOOK: {n} trades, the checkpoint is {FROZEN['checkpoint']}. "
                     "This reading settles nothing and looking early is itself a bias.")
    if not n:
        return "\n".join(lines + ["no trades, so no result"])
    days = [t["day"] for t in trades]
    rule = [t["pnl"] for t in trades]
    wins = sum(t["won"] for t in trades)
    price = sum(t["price"] for t in trades) / n
    fee = sum(t["fee"] for t in trades) / n / FROZEN["contracts"]
    lines += [
        "",
        f"the rule: {_money(sum(rule))} after costs on {n} trades of {FROZEN['contracts']} contracts",
        f"  right {wins} of {n} ({100.0 * wins / n:.1f}%); needed {100.0 * (price + fee):.1f}% to break "
        f"even (average price ${price:.3f}, average fee ${fee:.4f} a contract)",
        f"  95% range, trades taken as independent: {_range(interval(rule))}",
        f"  95% range, whole days resampled ({len(set(days))} days): {_range(interval(rule, days))}",
        "",
        "against the two no-skill bets on the same windows at the same moment:",
    ]
    for side in ("yes", "no"):
        base = [t[f"pnl_{side}"] for t in trades]
        diff = [a - b for a, b in zip(rule, base)]
        lines.append(f"  always {'up' if side == 'yes' else 'down'}: {_money(sum(base))}. The rule is "
                     f"{_money(sum(diff))} ahead of it; 95% range {_range(interval(diff))}, by days "
                     f"{_range(interval(diff, days))}")
    lines += ["", "if the fill had been worse (rule total; trade counts change as late fills drop out):"]
    for delay in (1, 2, 3):
        cells = []
        for slip in (0.0, 0.01, 0.02):
            t, _ = evaluate(data_dir, delay_rows=delay, slip=slip)
            cells.append(f"+{slip * 100:.0f}c: {_money(sum(x['pnl'] for x in t))} ({len(t)})")
        lines.append(f"  filled {delay} poll{'s' if delay > 1 else ''} later, price " + "   ".join(cells))
    lines += ["", "under other readings of the fees (all unverified):"]
    for label, rate, broker in (("exchange fee only", 0.07, 0.0), ("as frozen", 0.07, 0.01),
                                ("broker 2 cents", 0.07, 0.02)):
        t, _ = evaluate(data_dir, fee_rate=rate, broker_fee=broker)
        lines.append(f"  {label}: {_money(sum(x['pnl'] for x in t))} ({len(t)} trades)")
    lines += ["", "ADDED AFTER THE FREEZE, NOT THE FROZEN TEST: Robinhood's published schedule as read",
              "2026-12-22 (commission 10% or 5% x price x (1 - price), exchange 1 cent a contract).",
              "Official, not yet seen on an order ticket:"]
    for label, k, exchange, cap in PUBLISHED_FEES:
        t, _ = evaluate(data_dir, fee_rate=k, broker_fee=exchange, fee_cap=cap)
        mine = sum(x["pnl"] for x in t)
        lines.append(f"  {label}: {_money(mine)} ({len(t)} trades); always up "
                     f"{_money(sum(x['pnl_yes'] for x in t))}, always down "
                     f"{_money(sum(x['pnl_no'] for x in t))}")
    passed = sum(rule) > 0 and all(sum(rule) > sum(t[f"pnl_{s}"] for t in trades) for s in ("yes", "no"))
    lines += ["", "the two requirements (profit after costs; ahead of both no-skill bets): "
              + ("MET on this sample" if passed else "NOT MET on this sample"),
              "Met is not proof: read the ranges above. A range that includes zero means luck "
              "alone could have produced it."]
    return "\n".join(lines)


def ensure_recorder(data_dir=DEFAULT_OUT) -> str:
    """Start the recorder if none is writing to `data_dir`. Returns what it found."""
    lock = hold_lock(data_dir)
    if lock is None:
        return "recorder running"
    lock.close()
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    subprocess.Popen([sys.executable, "-m", "trade_analysis.btc15.recorder", "--out", str(data_dir)],
                     cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, creationflags=flags, close_fds=True)
    return "recorder was NOT running; started it"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Scheduled check and read-out of the frozen BTC rule.")
    ap.add_argument("--data", default=str(DEFAULT_OUT))
    ap.add_argument("--reveal", action="store_true", help="print the result (meant for the checkpoint)")
    ap.add_argument("--no-start", action="store_true", help="do not start the recorder if it is down")
    a = ap.parse_args(argv)
    data = Path(a.data)
    if a.reveal:
        text = reveal_report(data)
        trades, _ = evaluate(data)                         # every look is written down
        with open(data / "reveals.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts": feed.stamp(dt.datetime.now(feed.UTC)), "trades": len(trades),
                                 "early": len(trades) < FROZEN["checkpoint"], "text": text}) + "\n")
        print(text)
        return 0
    found = "recorder not checked" if a.no_start else ensure_recorder(data)
    now = dt.datetime.now(feed.UTC)
    text = f"checked {feed.stamp(now)[:19]}Z: {found}\n{blind_report(data)}"
    data.mkdir(parents=True, exist_ok=True)
    (data / "check_latest.txt").write_text(text + "\n", encoding="utf-8")
    with open(data / "checks.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": feed.stamp(now), "recorder": found, "text": text}) + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
