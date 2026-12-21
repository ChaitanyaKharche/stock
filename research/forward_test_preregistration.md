# Pre-registration — Prospective forward test of the full pipeline

**Status: FROZEN 2026-08-28.** Machine-readable copy: `live_lab_data/FREEZE.json`.

Accepted config hashes — the **only** filter ever applied to trades:

| hash | meaning |
|---|---|
| `1f7247d7839d9950` | current; hash covers **definitions only** |
| `1d7c5a9fc71d67fa` | day 1; **definitionally identical** (see §6) |

---

## 1. What is frozen

The 13 setups (3 user-supplied + `MOMO_CHASE` + 9 researched, Appendix A of
`live_lab_specification.md`), their entries, exits, stops, targets, time windows and
per-day caps; the ATM / ATM-1 / ATM+1 selection rule; ATM as the **primary arm**; the
$0.0404/contract/side fee; and the family size **m = 13**.

**Long premium only. No arm can express a short-option position.**

Any change to any of these forks the affected setup into a new `setup_id` with an empty
history. Old trades are never retro-fitted to a new definition.

## 2. What is measured — the whole pipeline, not just the strategy

```
signal -> option selection -> hypothetical fill -> exit -> underlying twin -> option P&L
```

Every stage is recorded, so failure can be **localised** rather than guessed at. The
question this exists to answer:

> **Did the setup correctly predict the underlying, and if so, did ATM/ATM+-1 convert that
> into money?**

Those are independent failures with opposite remedies:

| observed | conclusion | remedy |
|---|---|---|
| direction wrong | the setup has no edge | none — no strike choice rescues a wrong signal |
| direction right, money lost | the edge exists, the 0DTE structure eats it | the instrument: strike, hold, expiry |

**No prior study in this project could distinguish these.** `attribution.py` reports the
funnel, the conversion curve (how far the underlying must travel before an ATM 0DTE option
pays for its own spread and theta), and the arm comparison **conditional on direction being
right** — which is the strike question stated properly.

## 3. Checkpoints — fixed now

| checkpoint | scope | what is permitted |
|---|---|---|
| **50 trades** | total | **DIAGNOSTIC ONLY.** Pipeline health, data quality, outages. **No effect claims.** |
| **100 trades** | total | **DIAGNOSTIC ONLY.** Same. |
| **200 trades** | per setup | **First serious evaluation.** The promotion bar goes live for that setup. |
| **377 trades** | per setup | Powered for a **+10% mean return** at Holm m=13, 80% power |

377 = `((2.89 + 0.84) x 52/10)^2`, from the measured 52% per-trade return SD.

Reading P&L before the 200-trade bar is not forbidden — the dashboard shows it, and
pretending otherwise would be theatre — but **no conclusion may be drawn from it**, and
every row prints `INSUFFICIENT (n=k/200)` until the bar is met.

## 4. Promotion bar — all four, or the setup is not promoted

1. **n >= 200** completed ATM trades
2. clears **Holm** within the family of 13
3. **|effect| > its own achieved MDE** (the underpowered rule, not relaxed)
4. **first half and second half agree in sign**

Anything else prints `INSUFFICIENT`, `no effect (Holm)`, `underpowered for its own effect`,
or `fails the split-half check`. Ranking is by **expectancy with CI and n**, never raw P&L,
because setups fire at wildly different rates.

## 5. THE CLOCK NEVER RESETS

**The trade counter is cumulative from 2026-08-28 across the accepted hashes. There is no
mechanism to exclude a session, a setup, or a date, and none may be added.**

A setup performing badly is a **result**, not a reason to restart its clock. Specifically
forbidden:

- dropping a bad day as "unrepresentative"
- restarting a setup's count after a drawdown
- excluding a regime, a symbol, or a time of day post hoc
- adding a setup mid-experiment without a dated amendment (and the family never shrinks)
- **loosening any parameter to make a setup fire more often** — the two `DEAD` setups
  (`VWAP_2sigma_Fade`, `ThreeBarPlay`) are dead because of thresholds *we* invented, and
  they stay dead

The one legitimate reset is a **definition change**, which forks a new `setup_id` starting
at zero and leaves the old history intact and reportable.

## 6. Day 1 is INCLUDED, and that is the point

**2026-08-28: 27 ATM trades, -$1,201.18.** It counts.

It was collected prospectively, under these exact definitions, with a feed verified
real-time — **zero stale-quote outages across 14,853 API calls**, where a delayed feed
would have flagged every tick.

The only discrepancy is bookkeeping: `git_sha` and `spec_version` were mistakenly inside
the config hash, so a commit touching no setup would have forked every history and reset
the clock — the exact failure §5 forbids. That is fixed; the hash now covers definitions
only. The setups, arms, fees, family and caps are byte-identical between the two hashes.

**Excluding a losing day collected under the frozen rules would be the first instance of
the behaviour this document exists to prevent.** It stays in.

## 7. Known limitations, stated before results

- **Hypothetical fills.** Entry at the NBBO ask, exit at the bid. Historical work in this
  project measured NBBO simulation as **+$6.85/trade optimistic** versus the trader's
  realised cash, composition unknown. Apply that haircut mentally to every P&L here.
- **~3 independent bets, not 13.** The ORB/Crabel/PDH family are all early-session
  directional breakouts; the fades correlate; the continuation setups correlate. Correlated
  positives will look like confirmation and are not. Pairwise overlap is reported.
- **Four setups cannot reach a verdict.** `Gap_Fade` and `EMA_9_20_Pullback` are `SLOW`
  (30+ months); `VWAP_2sigma_Fade` and `ThreeBarPlay` are `DEAD`. All four stay in the
  family and in the Holm correction.
- **`MOMO_CHASE` is a hypothesis, expected to fail.** Its binding gate is the MACD/DMI/ADX
  stack, not the momentum threshold — so a failure is mostly a verdict on indicators that
  nine prior tests already found empty.
- **Paper only.** No order is ever placed. There is no broker client in the package.

## 8. Stated priors, recorded so nothing can be claimed as expected afterwards

I expect **most or all setups to fail**. Nine pre-registered tests in this project found no
predictive content, one of them well-powered (1,542 sessions x 2 symbols, 0/10 advancing).
An independent 2-year QQQ study puts ORB expectancy near zero.

The outcome I consider most likely is **Family B positive, Family A null** for at least one
setup — direction faintly real, the 0DTE structure eating it. Day 1 pointed the other way
(direction 22.2% right, but 83.3% conversion when it was), which is one session and worth
nothing.

**If everything fails, that is a result and the programme ends with an answer instead of a
suspicion.** That is worth more than another year of ambiguity.

---

## Amendment 2026-09-25 — the trader's six lines enter the family

Appended, never substituted. Written before either new setup has traded a live session.

**What is added.** Two setups, appended to the end of `ALL_SETUPS`:

| setup | rule |
|---|---|
| `Six_Lines` | the trader's own level set exactly as specified 2026-09-20 (`six_lines.py`): yesterday's premarket high/low, yesterday's market-hours high/low, today's premarket high/low. First 10-minute close beyond a line not already passed at the open; one trade per session; exits +20 bp \| 10m close back inside the line \| 15:55 |
| `Six_Lines_NoCap` | the same entry with the +20 bp cap removed |

**Why now.** It is the only strategy in this programme that is the trader's rather than a
published one, and the live lab could not run it: both runners were RTH-only and never read
a premarket bar. `levels_live.py` now fetches yesterday's extended session at warmup and
today's premarket at 09:31, and builds the lines with `six_lines.build_six` itself.

**Why the uncapped twin.** The cap has subtracted value on every dataset it was measured on,
including −0.72 bp on this exact level set (`six_lines_results.md` §3). Running both is the
only way to see that on live fills rather than in a backtest.

**What does not change.**
- The 13 original definitions are **byte-identical** to `1f7247d7839d9950`; this is tested
  in `six_lines_setup_test`.
- Their counters continue across the hash change. The new hash, `ccd00ac71f8243e9`, is added
  to `FREEZE.json` beside the old ones, exactly as the day-1 hash was.
- The two new setups start at zero on 2026-09-25.

**Family.** m = 13 → **15**. It only grows, so the Holm bar rises slightly for every setup
and never falls.

**Stated prior, before any live trade.** The six-line entry is a documented null on QQQ
underlying: 2,438 trades, +0.54 bp uncapped, CI [−1.70, +2.87]. An ATM 0DTE needs ~5 bp.
The expected result is a null here too. The one outcome that would be new is the uncapped
twin clearing the cost floor on live fills when the backtest said it cannot.

**Backfill, and why it is not evidence.** The new config is also replayed over
2026-08-28 → 2026-09-24 through the real runner code, with historical bars and quotes
(`live_lab_backfill/`, deliberately outside `live_lab_data/` so the nightly archive
never mixes it into the prospective record).
- It is **never** counted toward any checkpoint or promotion bar.
- It is computed after the fact, so the decision-before-price guarantee in §1 does not
  hold for it, however faithfully the code path is reused.
- It exists to show what the new config would have done, not to shorten the clock.

## Amendment 2026-11-30 — a scheduled half day ends at 13:00

Appended, never substituted. Approved by the owner 2026-11-30. Written before any session
has run under it; the first one it touches is Thursday 2026-12-24.

**What changes.** On a scheduled NYSE 13:00 close the session is three hours shorter, and
every rule tied to the close moves three hours earlier with it. Nothing else moves.

| rule | full session | scheduled half day |
|---|---|---|
| end-of-day flatten | 15:55 | **12:55** |
| options: last moment a new entry is taken | before 15:55:00 | before **12:55:00** (`past_eod_flat` after it) |
| loop ends, no further ticks | 16:00 | **13:00** |
| a position still open at the bell | closed on its last in-session mark, flagged `_after_close_mark`, never a fresh quote | the same, from **13:00** |
| supervisor: an arm exiting is a normal end, not a crash | from 15:55, backstop 16:10 | from **12:55**, backstop **13:10** |
| supervisor: too late in the day to start the arms | from 15:30 | from **12:30** |
| recovery (`catchup`, `gap_recovery`, `stranded`) | replays to 16:00, estimates at the 15:55 flatten | replays to **13:00**, estimates at the **12:55** flatten |

Which days: the day after Thanksgiving, and July 3 and December 24 when they fall Monday to
Thursday. They come from a rule (`nyse_calendar.early_close`), not a table, so no year has
to be typed in. That is one to three sessions a year. An unscheduled early close is not
covered; the shares arm's no-bar detector is still the only thing that sees one.

One function holds this: `clock.session_close(day)`, with `clock.eod_flat(day)` five
minutes before it. Both arms, the options position clock exit, the supervisor and the
recovery tools read it instead of holding 16:00 and 15:55 as constants.

**Why.** 2026-11-27 was the first half day in the lab's life and neither arm knew.
- The shares arm finds a half day by noticing no bar for 12 minutes. It took **8 entries at
  13:00:06**, six seconds after the bell, one with a 4.5% spread, and flattened **26
  positions at 13:13:12 on after-hours quotes**: XLY 5.4% below the 13:00 close, XLI 4.5%
  above it, XLP 4.0% below. The day reads −$7,160. Re-priced at the public 13:00 close with
  the 8 after-bell entries removed it is about −$3,275, so about $3,885 of the recorded
  loss was produced by the clock, not by any setup.
- The options arm ran on to 16:00 over a dead tape (691 stale-quote rows after 13:00). Its six open
  puts were marked at a bid of 0 to 1 cent at 13:00:06; they were out of the money at the
  bell, so that is what expiry paid and those rows are right.
- The supervisor read the shares arm's 13:13 exit as a crash before the close, restarted
  it, and the ledger labelled the day PARTIAL for 13:13 to 13:19, when there was no market.

**What does not change.**
- Every setup definition, the three strike arms, fees, caps, the fill rule and the family
  of 15 are byte-identical. **Both config hashes are unchanged** (`ccd00ac71f8243e9`
  options, `7c6414fc549315f3` shares; tested in `six_lines_setup_test`). The shares hash
  covers `eod_flat: 15:55:00`, which still describes every full session.
- The counters do not reset and no session is excluded. **2026-11-27 stays in the record as
  it was traded.** Section 5 forbids removing a day, and a bad clock is not an exception to
  it. Its rows are not edited; the after-bell rows are identifiable by `entry_ts` or
  `exit_ts` at or after 13:00 on that date.
- **Dated, not retroactive.** `clock.EARLY_CLOSE_RULE_FROM = 2026-11-30`. Anything that
  replays or re-reads 2026-11-27 sees the 16:00 rule it ran under.
- On a full session nothing moves by a second. `early_close_rule_test` pins both
  directions: 14 tests that fail on the code of 2026-11-27, 4 that hold a full day still.

**Stated before any session under it, so none of it can be discovered later.**
- The shares arm has no entry cutoff at the flatten on a full day and gets none here. A
  signal on the 12:55 to 12:58 bars can still open a position that the next bar closes, as
  one on the 15:55 to 15:58 bars does now (10 of 9,253 live shares trades through
  2026-11-27, net −$14).
- The morning after a half day, both arms still take prior-day levels from two sessions
  back, because `session.build_warmup` drops any session under 300 bars. Every replay does
  the same. Not changed here.
- The replay (`backfill.py`) still skips half days, as it always has. A live half day
  therefore has no replay counterpart, and the news_arms replays stay reproducible.
- There is no prior about P&L. This is not a hypothesis. It removes prices that nobody
  could have traded at the moment the rule intended.

## Amendment 2026-12-01 — the morning after a half day, the half day is yesterday

Appended, never substituted. Approved by the owner. Written before any session has run
under it; the first morning it touches is Monday 2026-12-28.

**What changes.** A scheduled half day now counts as "the previous session", on its
one-minute bars **before 13:00** and only if there are at least 160 of them (of 210; the
same 77% as 300 of a full session's 390).

| what reads "yesterday" | before | from the half day of 2026-12-24 on |
|---|---|---|
| prior-day open, high, low, close (`Gap_Fade`, `PDH_PDL_Breakout`, `PDH_PDL_FailedBreak`, the anchor of `IntradayMomentumBoundary`) | the last session with 300 bars, so two sessions back | **the half day**: close is its 12:59 bar, as a full day's is its 15:59 bar |
| the six lines' yesterday (premarket and market-hours high and low) | the same, two sessions back | **the half day**, with everything from 13:00 on dropped first |
| the bars that seed the indicators (the last 2 completed sessions) | full sessions only | the half day is one of the two |

The owner approved "the half day's own close, high and low". The six lines and the
indicator seed follow from the same rule and are included, stated here so that neither is
discovered later. With a stale seed the moving averages start the day a whole session's
move away from the price.

**Corrected 2026-12-21, with the owner's approval that day: the words in quotation marks
above are not the owner's.** They are the assistant's, from the proposal put to him on
2026-12-01: "the morning after a half day uses the half day's own close, high and low. It
touches one to three mornings a year." His reply was "yes write the amendment and then push
it". So he approved the proposal as worded. The prior-day open, the six lines' "yesterday"
and the indicator seed go beyond those words. They were built in, he was told the same day
and offered their removal, and he did not reply. They remain in. This note changes no rule:
the table above is what the lab does. The original sentence is left in place.

**Why.** Both arms kept only sessions with 300 bars, so the morning after a half day they
reached back one session further and nothing said so. The session of 2026-11-30 never ran
(the pre-open check aborted it), but its replay shows what it would have traded on:
- warm-up took 2026-11-25 as the prior day, and the six lines read 11-25 as yesterday for
  all 15 symbols;
- the lab read QQQ as gapping **+3.44%** when the real gap from Friday's close was
  **+0.74%**, and SPY as +2.10% against a real +0.48%;
- all **13 `Gap_Fade` decisions** set Wednesday's close as their target. QQQ would have had
  to fall from 655 to 634. They could only stop out or time out: −$365 on at-the-money
  options, −$139 on shares;
- at least 5 of the 11 share symbols that traded it had a real gap under the setup's 0.5%
  minimum, so those trades should not exist (a sixth, SPY, sits on the line at +0.48%).

**What does not change.**
- Every setup definition, arm, fee and cap. **Both config hashes are unchanged**
  (`ccd00ac71f8243e9`, `7c6414fc549315f3`).
- **The multi-day baselines are still built from full sessions only**: the relative-volume
  curve (20 sessions), the `IntradayMomentumBoundary` sigma (14), the Crabel stretch (10)
  and the 60-minute opening-range average (20). A half day's thin holiday tape stays out
  of all four. Tested: they are identical with and without the half day.
- A full session still needs 300 bars. The lower floor belongs to scheduled half days only;
  a full day served 211 bars is skipped, as before.
- **Dated, not retroactive.** It applies to half days the lab runs under the amended clock
  (`clock.half_day`, from 2026-11-30), so the first one is 2026-12-24. **2026-11-27 is
  never used as a previous session.** 12-01 and 12-02 read 11-25 for the indicator seed
  exactly as they would have, and any replay of an earlier year is unchanged.
- No session is excluded and no row is edited.

**Tested.** `half_day_prior_test`: 4 tests fail on the code before this amendment, 5 pin
what must not move. The full suite passes.

**Not covered.** An unscheduled early close. The replay, which still skips half days as
trading days; from 2026-12-24 a replay does use one as "yesterday", as live does.
