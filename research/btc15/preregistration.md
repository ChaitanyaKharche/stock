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

None. The rule, the start, the size, the frozen fees and the requirements are unchanged.

## Record of looks

- **2026-12-22, about 70 trades: early reveal by the owner**, reported by him the same day.
  The checkpoint is 400. What it showed is not recorded here: the tool kept no log of
  reveals at the time, and the assistant did not run it again to find out, since that would
  be a second look. Nothing was changed because of it. From 2026-12-22 every `--reveal`
  appends a row to `btc15_data/reveals.jsonl` (time, trade count, the text shown).
  What this costs: the review at 400 is no longer a first look. If the 70-trade reading
  influences any later decision (stopping, continuing, a second rule), say so beside the
  result.

## Fees, added 2026-12-22 after the freeze (shown separately; the frozen test is not re-priced)

Read from Robinhood's own documents on 2026-12-22: the Robinhood Derivatives "Standard
Pricing Fee Schedule" (document stamp 20261204) and the help page "Event contracts
overview".

- Commission = k x price x (1 - price) x contracts, effective 2026-06-01. **k = 10% without
  Gold, 5% with Gold.** Rounded up to the cent.
- The help page says "a maximum commission rate of $0.01 per contract". The fee schedule
  itself states no maximum. Both readings are shown.
- **Exchange fee for KalshiEx products through Robinhood: 1 cent a contract, a side.**
  Holding to the result is one side.
- Robinhood's example: 100 contracts at $0.90 cost $0.45 commission with Gold, $0.90
  without, plus $1.00 exchange fee. The code reproduces it.

What the freeze got wrong: it took the exchange's own 0.07 formula and put Robinhood's
1 cent on top. Through Robinhood the formula part is Robinhood's (0.10 or 0.05, capped) and
the exchange part is a flat cent. At 10 contracts and 70 cents: frozen fee 25 cents,
published 20 cents with or without Gold. With the maximum, Gold only matters outside
roughly 28 to 72 cents. Which is higher depends on the price: between about 17 and 83 cents
the frozen fee is the higher one; outside that, without Gold, the published fee is higher
(10 contracts at 90 cents: frozen 17 cents, published 19 without Gold, 15 with). If the
1 cent maximum does not apply, the published fee without Gold is higher at every price. So
the frozen figure is not safely conservative, which is why all four readings are printed.

Status: official and published, **still not seen on an order ticket**. The frozen result
stays the test of record; the read-out prints these four readings under their own heading.
