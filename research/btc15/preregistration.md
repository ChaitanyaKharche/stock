# BTC 15-minute market: one rule, frozen before its data

Written 2026-12-22 (UTC), before 09:00 UTC. The first window this applies to opens at
**2026-12-22T09:00:00Z**. Nothing recorded before that moment is used, and nothing recorded
before the commit that carries this file was looked at for outcomes.

This is a paper test. No order is placed by any code here. Real trading is off.

## The rule

At **7 minutes 30 seconds** into each 15-minute window, look once at the market. Buy the side
the market itself prices above 50 cents (the middle of the bid and ask for "up"). Hold to the
result. One trade a window, **10 contracts**.

No trade if: the middle is exactly 50 cents; the book is one-sided or flagged bad; the window
was first seen more than 30 seconds after it opened; there is no poll in the 30 seconds after
half time; the price plus fees leaves nothing to win.

## Why this rule

In many betting markets the favourite wins a little more often than its price says, and the
long shot a little less ("favourite and long-shot bias"). If that holds here, buying the
favourite pays slightly more than it costs. It is also where the exchange fee is smallest:
the fee is largest at 50 cents and shrinks as the price moves away.

The assistant proposed it; the owner had no hypothesis of his own and asked for one. Whether
the bias exists in this market is not known. The assistant's stated expectation before any
data: more likely than not it fails after costs, because the fee and the spread together are
about 2 to 3 cents a contract and the bias, where it has been measured elsewhere, is small.

## The numbers and where each came from

| number | value | why this and not another |
|---|---|---|
| when | 7 minutes 30 seconds | half way. Not tuned: no data was read to pick it |
| which side | above 50 cents | the definition of favourite. No price band |
| size | 10 contracts | small, about $5 to $9 a trade |
| start | 2026-12-22T09:00:00Z | the first quarter hour after this was committed |
| first read | 400 trades | below that, luck alone moves a win rate by about 5 points |

## Costs and fills

- Exchange fee **0.07** x contracts x price x (1 - price), rounded up to the cent per order.
- Broker 1 cent a contract on top.
- **Both are UNVERIFIED**: the published schedules as read on 2026-12-21, not a charge seen
  on an order ticket. Every read-out says so and shows the result with no broker fee and
  with 2 cents.
- Fill: the asking price on the next poll after the rule decides (about 5 seconds later),
  and only if at least 10 contracts were offered there.

## What is compared

"Always up" and "always down", bought on the same windows at the same poll, with the same
fees. A window counts only if both sides could have been bought there.

## Requirements, fixed by the owner 2026-12-21

1. Profit after costs is above zero.
2. The rule made more than always-up and more than always-down on the identical windows.

**400 trades is a review, not proof.** At the review the read-out gives: the total; a 95%
range for it (trades resampled, and whole days resampled); the same for the gap to each
baseline; windows that should exist, were recorded, were never seen, and were skipped with
the reason; the result if the fill came 2 or 3 polls later and 1 or 2 cents worse; the
result under the other fee readings. Meeting both requirements with a range that includes
zero is "not shown", not "works".

## What is not looked at before the review

The scheduled check (`python -m trade_analysis.btc15.frozen`) prints counts and recording
health only. It is built so the same quotes with every result flipped print the same text.
The result is printed only by `--reveal`. An early reveal is not forbidden, but it is
labelled an early look and it is a bias: say so if it is ever quoted.

## Limits known now

- The quotes are from the public KalshiEX order book. That Robinhood shows the same contract
  at the same prices is assumed from the settlement wording, not checked.
- A paper fill assumes the order would not have moved the price and would have been filled.
- Windows are 15 minutes apart, so trades on one day share that day's market. That is why
  the range is also computed by whole days; with 5 days or fewer that range is itself rough.
- One rule, one start date. If it fails, a second rule on the same data is a new test with
  its own freeze, and each further try makes a lucky pass more likely.

## Amendments

None.
