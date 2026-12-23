"""Paper test: replay the recorded quotes through a written-down rule. No orders, ever.

    python -m trade_analysis.btc15.paper --rule always_yes --minute 1 --fee-rate R --broker-fee F

A rule looks at the quotes seen so far in one market and answers "yes", "no" or nothing. The
first answer is the trade: one per market, bought at the ASK, held to the result ($1 if right,
$0 if wrong). The paper result is always worked out again from the recorded files, so the
same files give the same number every time.

THE WAYS THIS COULD FLATTER A RULE, AND WHAT STOPS EACH
  * Seeing the future. A rule is handed only the rows up to the one it is deciding on, and
    never the result.
  * Buying at the price that made it decide. The fill is the ask on the NEXT poll, not the
    one the rule saw. No later poll before the close means no trade.
  * Free trading. There is no default fee. `--fee-rate` and `--broker-fee` must be given, so
    no number comes out on a fee nobody checked. Fees are rounded UP to the cent per order
    (the exchange's published schedule rounds more finely, so this overstates a little).
  * Quietly losing markets. Every market recorded is counted as traded or as not traded with
    the reason. A market with no recorded result is never scored.
  * Trading a market it only half saw. After a restart or an outage the first quote of a
    window can be minutes in; a rule meant for minute 1 would then fire at minute 6. A market
    first seen more than 30 seconds into its window is counted `started_late` and not traded.

WHAT IT STILL CANNOT KNOW: whether an order sent a few seconds after the rule decided would
really have been filled at the recorded ask. The book moves by the second (11 cents in 10
seconds was seen on 2026-12-21), so a paper fill is an estimate, and a kind one.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from . import feed
from .recorder import DEFAULT_OUT, read_rows

BAD_FLAGS = ("no_book", "crossed", "closed", "not_open", "cached")
LATE_START = 30.0     # a market first seen later than this into its window is not replayed


def load(data_dir):
    """(quotes by market in time order, result row by market, markets whose results conflict)."""
    data_dir = Path(data_dir)
    quotes, results, conflicts = {}, {}, set()
    for path in sorted(data_dir.glob("quotes-*.jsonl")):
        for r in read_rows(path):
            if r.get("kind") == "quote" and r.get("ticker") and r.get("secs_left") is not None:
                quotes.setdefault(r["ticker"], []).append(r)
    for rows in quotes.values():
        rows.sort(key=lambda r: r["ts"])
    for r in read_rows(data_dir / "settlements.jsonl"):
        t = r.get("ticker")
        if r.get("result") not in ("yes", "no") or r.get("flags"):
            conflicts.add(t)
        elif t in results and results[t]["result"] != r["result"]:
            conflicts.add(t)
        else:
            results.setdefault(t, r)
    for t in conflicts:
        results.pop(t, None)
    return quotes, results, conflicts


def order_fee(price: float, contracts: int, fee_rate: float, broker_fee: float,
              fee_cap: float | None = None) -> float:
    """Dollars for one order: rate x contracts x price x (1 - price), rounded UP to the cent,
    plus a flat fee per contract. `fee_cap`, if given, is the most the first part may be per
    contract. The numbers are the caller's to state and check."""
    exchange = math.ceil(fee_rate * contracts * price * (1.0 - price) * 100.0 - 1e-9) / 100.0
    if fee_cap is not None:
        exchange = min(exchange, round(fee_cap * contracts, 2))
    return exchange + broker_fee * contracts


def _usable(row, side, contracts):
    """None if `side` can be bought on this row, else the count it falls under."""
    px = row.get(f"{side}_ask")
    if px is None or not 0.0 < px < 1.0 or any(f in BAD_FLAGS for f in row.get("flags") or []):
        return "bad_quote"
    size = row.get(f"{side}_ask_size")
    return "thin_quote" if size is not None and size < contracts else None


def replay(quotes: dict, results: dict, rule, fee_rate: float, broker_fee: float,
           contracts: int = 100, delay_rows: int = 1, slip: float = 0.0, since: str | None = None,
           both_sides: bool = False, fee_cap: float | None = None):
    """Returns (trades, counts). Every market lands in exactly one count.

    `slip` is added to the price paid (a worse fill). `since` leaves out every market that
    opened before that moment and counts it. `both_sides` trades a market only if BOTH sides
    could have been bought on the fill row, so "always yes" and "always no" can be scored on
    exactly the markets the rule traded."""
    trades = []
    counts = {"markets": len(quotes), "traded": 0, "before_start": 0, "started_late": 0,
              "no_signal": 0, "no_later_quote": 0, "bad_quote": 0, "thin_quote": 0, "no_room": 0,
              "no_result": 0}
    for ticker in sorted(quotes, key=lambda t: quotes[t][0]["ts"]):
        opened = feed.parse_time(quotes[ticker][0].get("open"))
        if since is not None and (opened is None or opened < feed.parse_time(since)):
            counts["before_start"] += 1
            continue
        rows = [r for r in quotes[ticker] if r["secs_left"] > 0 and (r.get("secs_in") or 0) >= 0]
        if not rows or rows[0]["secs_in"] > LATE_START:
            counts["started_late"] += 1
            continue
        side, at = None, None
        for i in range(len(rows)):
            side = rule(rows[: i + 1])                     # the past and the present, nothing else
            if side in ("yes", "no"):
                at = i
                break
        if at is None:
            counts["no_signal"] += 1
            continue
        if at + delay_rows >= len(rows):
            counts["no_later_quote"] += 1
            continue
        fill = rows[at + delay_rows]
        other = "no" if side == "yes" else "yes"
        why = _usable(fill, side, contracts) or (both_sides and _usable(fill, other, contracts))
        if why:
            counts[why] += 1
            continue
        px = round(fill[f"{side}_ask"] + slip, 4)
        fee = order_fee(min(px, 1.0), contracts, fee_rate, broker_fee, fee_cap)
        if contracts * (1.0 - px) - fee <= 0:              # right or wrong, this cannot make money
            counts["no_room"] += 1
            continue
        if ticker not in results:
            counts["no_result"] += 1
            continue
        result = results[ticker]["result"]
        won = result == side
        pnl = contracts * ((1.0 if won else 0.0) - px) - fee
        trade = {"ticker": ticker, "day": fill["ts"][:10], "side": side, "decided": rows[at]["ts"],
                 "filled": fill["ts"], "price": px, "fee": round(fee, 2), "won": won,
                 "pnl": round(pnl, 2), "contracts": contracts}
        if both_sides:                                     # what each no-skill bet made here
            for s in ("yes", "no"):
                p = min(round(fill[f"{s}_ask"] + slip, 4), 1.0)
                trade[f"pnl_{s}"] = round(contracts * ((1.0 if result == s else 0.0) - p)
                                          - order_fee(p, contracts, fee_rate, broker_fee, fee_cap), 2)
        counts["traded"] += 1
        trades.append(trade)
    return trades, counts


# ------------------------------------------------------------------ rules

def always(side: str, minute: float):
    """The no-skill baseline: buy `side` when `minute` minutes of the window have gone. It
    fires within 30 seconds of that moment or not at all, so a hole in the record cannot
    turn "minute 1" into minute 4."""
    def rule(seen):
        return side if 0.0 <= (seen[-1].get("secs_in") or 0) - minute * 60.0 < 30.0 else None
    return rule


def favourite(minute: float):
    """Buy whichever side the market itself has above 50 cents when `minute` minutes have gone.

    It looks once, at the first poll in the 30 seconds after that moment. The side is read off
    the middle of the yes bid and ask; a middle of exactly 50 cents, a one-sided or a bad book
    is no trade. No other number is in the rule."""
    def rule(seen):
        now = seen[-1]
        at = (now.get("secs_in") or 0) - minute * 60.0
        if not 0.0 <= at < 30.0:
            return None
        if len(seen) > 1 and (seen[-2].get("secs_in") or 0) >= minute * 60.0:
            return None                                    # not the first look: it had its chance
        bid, ask = now.get("yes_bid"), now.get("yes_ask")
        if bid is None or ask is None or any(f in BAD_FLAGS for f in now.get("flags") or []):
            return None
        both = round(bid + ask, 6)
        return "yes" if both > 1.0 else "no" if both < 1.0 else None
    return rule


RULES = {
    "always_yes": lambda a: always("yes", a.minute),
    "always_no": lambda a: always("no", a.minute),
    "favourite": lambda a: favourite(a.minute),
}


def report(trades, counts, contracts) -> str:
    n = len(trades)
    lines = [f"markets recorded: {counts['markets']}   traded: {counts['traded']}"]
    skipped = {k: v for k, v in counts.items() if k not in ("markets", "traded") and v}
    lines.append(f"not traded: {skipped or 'none'}")
    if not n:
        lines.append("no trades, so no result")
        return "\n".join(lines)
    wins = sum(t["won"] for t in trades)
    cost = sum(t["price"] for t in trades) / n
    fee = sum(t["fee"] for t in trades) / n / contracts
    total = sum(t["pnl"] for t in trades)
    lines.append(f"won {wins} of {n} ({100.0 * wins / n:.1f}%)")
    lines.append(f"average price paid ${cost:.3f}, average fee ${fee:.4f} a contract: "
                 f"the rule must be right {100.0 * (cost + fee):.1f}% of the time to break even")
    lines.append(f"result: ${total:,.2f} on {contracts} contracts a trade, ${total / n:,.2f} a trade")
    days = {}
    for t in trades:
        days.setdefault(t["day"], []).append(t["pnl"])
    lines.append(f"days: {len(days)}, up on {sum(sum(v) > 0 for v in days.values())}")
    lines.append(f"for scale: over {n} trades a coin flip lands within about "
                 f"{98.0 / math.sqrt(n):.0f} points of 50%, 19 times in 20")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Paper-test a rule on recorded BTC 15-minute quotes.")
    ap.add_argument("--data", default=str(DEFAULT_OUT))
    ap.add_argument("--rule", required=True, choices=sorted(RULES))
    ap.add_argument("--minute", type=float, default=1.0, help="minutes into the window")
    ap.add_argument("--fee-rate", type=float, required=True,
                    help="exchange fee rate in: rate x contracts x price x (1 - price). No default: "
                         "take it from the exchange's fee schedule")
    ap.add_argument("--broker-fee", type=float, required=True,
                    help="your broker's flat fee in dollars per contract. No default")
    ap.add_argument("--contracts", type=int, default=100)
    a = ap.parse_args(argv)
    if a.rule == "favourite":
        ap.error("favourite is the frozen rule: its result is read through "
                 "`python -m trade_analysis.btc15.frozen`, at the checkpoint")
    quotes, results, conflicts = load(a.data)
    trades, counts = replay(quotes, results, RULES[a.rule](a), a.fee_rate, a.broker_fee, a.contracts)
    print(f"rule: {a.rule} at minute {a.minute:g}   fee rate {a.fee_rate:g}, broker "
          f"${a.broker_fee:g} a contract")
    if conflicts:
        print(f"WARNING: {len(conflicts)} markets have a flagged or conflicting result and are not scored")
    print(report(trades, counts, a.contracts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
