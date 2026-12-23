# Working notes for Claude on this repo

## HOW TO TALK TO ME — read this first

**Plain English before jargon. Always.** Give the answer in normal words first, then the
numbers if they're needed. I have told you more than once that you make things harder to
understand than they need to be. That is a defect in the explanation, not in me.

Specifically:

- **Lead with the conclusion in one sentence.** Not a table, not a preamble.
- **Use everyday comparisons.** "0.54 basis points on a $700 stock is about 4 cents" beats
  "+0.54 bp, CI [−1.70, +2.87]" every time. Put the cents first, the bp second.
- **Define a term the first time you use it in a reply.** bp, MFE, drift, CI, day-clustered.
  Do not assume the last explanation stuck.
- **Short.** If the point fits in five lines, use five lines. Long answers are not more
  rigorous, they are just longer, and they bury the thing I actually need.
- **Don't relitigate.** If something was measured and written up, cite it in one line and
  move on. Do not re-explain the whole chain every time.
- **Don't keep proposing new instruments.** I trade naked calls and puts. Not straddles,
  not spreads. If the data says calls and puts won't work, say that — don't offer a
  different structure as a consolation prize.
  (2026-10-28: he asked for a debit-spread arm in the lab himself; parked after the pivot
  of 2026-10-29. The rule above still binds the assistant: never *propose* one.)
- **Metric units. No apologies, no fluff, no "great question".**

## WHAT IS SETTLED — do not re-run these

Cite these and move on. Every one is written up in `research/` with the numbers.

| finding | where | status |
|---|---|---|
| Direction prediction, 8 pre-registered nulls | `PROJECT_REPORT.md` | closed |
| MOMO_CHASE form, 2,822,400 cells, p=0.8227 | `momo_sweep_results.md` (corrected 2026-10-21; was cited as `setup_sweep_results.md`) | closed |
| Unconditional short 0DTE straddle: real premium, 1.84× too small to trade | `vrp_cost_model_results.md` | closed |
| 8-line breakout on QQQ | `breakout_options_results.md` | null (wrong level set — superseded) |
| **His actual 6-line breakout on QQQ, 2,438 trades** | `six_lines_results.md` | **null** |
| Early R1 break → reaches R2 more often (+11.3 pp, p=0.002, time-matched) | `after_break_results.md` §1 | **real, and the only conditional signal found** |
| R1/S1 near round numbers (1, 5, 10, 25) | `after_break_results.md` §3 | null, ratio ≈1.00 |
| S1 (downside) early break | `after_break_results.md` §4 | null, p=0.242 |
| Removing the close-back-inside stop | `early_r1_hold_results.md` | **null, failed all 3 gates** |
| His rules as he described them 2026-10-26 (size+volume filter, windows, 2/2/1 ladder, partial stop) on SPY 0DTE 2020–23 and QQQ 2016–26 | `his_rules_results.md` | **SPY options: 41 trades, −$71/trade, underpowered, no verdict. QQQ underlying: −1.6 bp, null.** Pullback arm +4.1 bp (secondary, p=0.006, below the ~5 bp option cost; SPY options −$42) |
| Scheduled news and the day's range (`news_impact/`, gate-2 audited) | `news_impact/results.md` | **Fed decision days: QQQ range median 1.23× normal vs 0.96× on no-release days, +0.27 [0.12, 0.35], 84 days 2016–2026-09, holds on SPY 2020–26. GDP advance +0.26 (Holm 0.011). CPI and jobs days: 4 in 10 big days vs 1 in 4, mostly the opening gap.** Everything else there is descriptive. Direction was not measured. |
| **News calendar vs the frozen arms' P&L (`news_arms/`, pre-registered, gate-2 audited, holdout read once 2026-11-11)** | `news_arms/results.md` | **Null.** Shares C1: release days +0.024 σ [−0.07, +0.11] vs baseline on 908 holdout sessions, an informative null (interval excludes ±0.25 σ). Options C2: underpowered, no verdict (could only see 0.45 σ). The one discovery row with a CI excluding zero, Fed days on shares at −$958/day, read −$176/day [−$690, +$310] on 29 holdout Fed sessions. No forward policy experiment. Shock days: descriptive, 2020-driven, unstable. Both arms lose on an average day (−$286, −$100 in discovery). |

**THE SIX-LINE FAMILY IS CLOSED** — entry timing, level set, profit cap, and stop all
measured, all null. Do not re-open without a genuinely new hypothesis and fresh data.

**MAGNITUDE, NOT SIGN — measured four independent ways.** These levels predict how far
price travels, never which way it ends up:

| arm | where |
|---|---|
| momentum score was a magnitude forced to emit a direction | `vrp_preregistration.md` §0 |
| MFE +34.26 bp, terminal drift indistinguishable from zero | `breakout_options_results.md` §4 |
| 6-line, median MFE far above median terminal move | `six_lines_results.md` |
| early R1 reaches R2 more often, terminal return unchanged | `early_r1_hold_results.md` §3 |

This is why a directional long call/put keeps failing: you can be right about the travel,
pay the variance risk premium for the convexity, and collect nothing for the direction.

**THE PROFIT CAP SUBTRACTS VALUE. Two mechanical measurements; the journal one is fragile:**

| sample | result |
|---|---|
| journal, **296** trades, return space (`construction_results.md:56,82`) | +25% target → 71.6% win rate, still loses (breakeven needs 75.3%) |
| journal, 422 trades, **dollars** (`journal_reverse_engineering_results.md:235`) | same target **gains** +$4.22/trade, p = 0.487 — sign flips with weighting, **fragile** |
| 8-line mechanical, 7,938 signals | cap worth **−1.17 bp** |
| 6-line, his exact set, 2,438 trades | cap worth **−0.72 bp** |

Corrected 2026-10-21: this row used to read "journal, 422 discretionary trades, dollars"
with the 296-trade result. The 296 and 422 are different tests with opposite signs.

The two mechanical samples agree: **stop capping winners** still stands on −1.17 bp and
−0.72 bp. On his own journal the evidence is fragile in both directions, so do not quote
"everywhere it has been measured" any more.

## WHAT CANNOT BE MEASURED — stop offering

- **QQQ options, any expiry.** No archive like the SPY one exists. Not "none" (corrected
  2026-10-21): QQQ option caches sit on the laptop (771 files in `optcache`, 29 chains in
  `.cache/backfill`), contents never inspected — `context_recovery/09`.
- **Any 1DTE, any symbol.** The archive is `option_quote_1m_0dte/` — 0DTE by construction.
- **ThetaData tier, confirmed from the terminal's own startup log 2026-11-05: Stock
  STANDARD, Options VALUE, Index FREE, 4 concurrent requests.** (It lapsed to `Options:
  FREE` on 2026-09-08 and came back 2026-09-14.) Measured depth on this tier
  (`research/news_arms/probes.json`): stock 1-minute quotes from **2018**, not 2016; SPY
  0DTE option chains from **2020**. The terminal logs to `C:\tmp`, not to its own folder.

The only option archive that exists is **SPY 0DTE, 769 sessions, 2020-01-03 to
2024-08-07** (2021 has only 39 sessions; 2024 stops in August), and the 2024 block can be
spent exactly once.

## HOW THIS PROJECT FAILS — the one bug class

Every serious defect here has been the same shape: **no crash, no error, a confident
number that measured nothing.** A 5-minute bar-label lookahead once supplied 88–95.7% of a measured
edge (`PROJECT_REPORT.md:90`; earlier written here as "1-minute"). **Corrected 2026-12-21: that
sentence merges two bugs.** The 5-minute bar-label bug was **88% of a backtested signal** on QQQ
(`trade_analysis/backtesting/decision_time_audit.py`, opening note). A separate one-minute lookahead
was **95.7% of another measured edge** (`research/walkforward_results.md`). `context_recovery/04`
flagged the merge on 2026-10-13. `PROJECT_REPORT.md:90` and the Space's bug gallery still merge them. A coverage tool reported 100% with six sessions missing. A profit cap filled after
the position had already exited.

So:

- Before believing a number, ask what would make it wrong, and test that.
- **A true number can support a false conclusion.** 2026-09-23: "54.3% of stopped-out
  sessions later closed beyond R2" was correct, and the inference "so the stop is
  throwing away winners" was wrong — a trade held to 16:00 does not exit when R2 breaks
  at 11:20. **Never read a statement about the PATH as a statement about the ENDPOINT.**
  Caught only because the claim was turned into a pre-registered experiment with the
  decision rule fixed in advance. That is what pre-registration is for.
- **A number that changes when nothing changed is the cheapest bug detector there is.**
  Two runs disagreeing on identical data has caught two separate defects here.
- Every test must be verified to FAIL against the broken version. A test that passes on
  the bug is decoration.
- A gate that cannot pass in the environment it runs in is **broken, not strict**. Platform
  checks are SKIP, never FAIL.
- Wrong numbers get corrected in place with the reason, never quietly deleted. A record
  that removes its own mistakes is not a record.

## OPERATIONAL

- Tests: `pip install -r requirements-dev.txt && pytest` — offline, any OS, **1,161 tests**
  (counted 2026-10-21; 1,414 on 2026-12-20; **1,416** on 2026-12-21: 1,415 pass and 1 is skipped,
  `day_charts_test.py::test_premarket_volume_is_visible`, because `matplotlib` is not in
  `requirements-dev.txt`). `psutil` was missing from `requirements-dev.txt` until 2026-10-22,
  so one `stranded_test.py` test failed on every fresh clone; now pinned at 7.0.0.
  Do NOT use `requirements.txt`; it is a pip freeze of the trading machine and no longer
  installable (`pandas_ta` was deleted from PyPI).
- The lab runs on his Windows box under pyenv 3.12.10, **not** the repo venv.
- Lost context after the 2026-10 account loss is rebuilt in `context_recovery/`. Start at
  `context_recovery/00_START_HERE.md`; section 8 lists the questions only he can answer.
  **For anything from 2026-11-08 on, start at `context_recovery/20_handoff_2026-12-21.md`**
  (the handoff of the session that ran 11-08 to 12-21: checked state, every decision, every
  open item). Reports 21 to 23 are its day-by-day ledgers and 24 is the state check behind it.
  Report 00 was written 2026-10-13 and is stale on the totals and the Space; its top says where.
- The lab trades **15** setups, not 13: two `Six_Lines` setups were added by dated amendment
  on 2026-09-25 (`levels_live.py`, `backfill.py:80`). The six-line *research* family is
  closed; the live forward test of it is not.
- **Daylight saving ends 2026-11-01.** With the old settings (8-hour window,
  `StopAtDurationEnd = True`) Windows would end the running session at 15:30 ET, before
  the 15:56 close-out. Fix: `trade_analysis/live_lab/fix_schedule_dst.ps1` (window 10 h,
  never kill at window end). **Run on the laptop 2026-10-21 23:51 MST, printed `OK`:**
  before `PT8H, StopAtDurationEnd=True`, after `PT10H, StopAtDurationEnd=False`; start
  05:30 MST, every 30 min, unchanged. Backup XML in his `Documents` folder. First real
  test: 2026-11-02, the record should commit at ~16:00 ET. Task definition is not in git.
- `live_lab_data/` is a FROZEN forward test. Do not touch config hashes. `autostart`
  commits and pushes it at the end of every session.
- **Stranded positions: settled 2026-10-21, by code that was not in git for a day.**
  `stranded.py` was rewritten on the laptop at 11:34 MST on 10-21 and left uncommitted.
  Its 16:00 ET run that day appended the 51 shares positions open since 09-08 (19) and
  09-10 (32), replayed from history and flagged `reconstructed`: **+$255.95 and +$584.10**.
  Self-checks: 26/27 exits same rule on 09-08, but **only 5/5 on 09-10** -- that +$584 rests
  on five trades. Committed as-is on 2026-10-22; 10-22's session also ran it. The dirty
  checkout is what blocked `archive.py`'s merge-and-retry on 10-22: **never leave lab code
  uncommitted on the laptop**, it stops the daily push the first time `main` moves.
- **Research runs and the feed.** A backtest that prints zeros for its first hundred days
  has a dead Theta Terminal upstream link, not a null (2026-10-26 and 10-30, twice). Restart
  the terminal (`fix` in `news_impact/results.md` §9) before believing any zero.
- **Lid closed during sessions = host suspend** (owner confirmed 2026-10-30, travelling).
  Power settings fix in `context_recovery/19` phase 0 / this file's commit history.
- The live lab machine travels in a car. Network drops and host suspends are expected and
  are guarded, not bugs.
- **2026-11-09 reads COLLECTED in the ledger but was PARTIAL.** The host slept 14:11–15:30
  ET, both arms caught up ~80 minutes from history with entries frozen, and no host_suspend
  row was written, so the label rule saw no gap. The ledger ranks a day by its best state,
  so the row is not corrected in place; it is corrected here. Fixed for later days in
  `69a8308` (a runner's `caught_up` event now counts as a gap). The 16:14 commit also
  terminated both arms with every position open because the terminal hung after the sleep;
  the 19:01 stranded settle reconstructed them (options +$11,350.55 on 18, shares
  +$2,874.26 on 40, 13 of them estimated at the 15:55 flatten). Reconstructed, not live.
  Corrected 2026-12-21: the 40 rebuilt shares rows sum to **+$3,801.91**. $2,874.26 is the 27
  rebuilt from history; the 13 estimated at the flatten add $927.65.
  Suspends so far: Nov 2, Nov 5, Nov 9 — three of six sessions. The lid `powercfg` fix
  (`context_recovery/19`) has still not been run.
- **Session gaps: owner's call, 2026-11-14. Do not raise the lid fix again.** He carries the
  laptop to work; the gaps are the commute and the wifi switch. The guards handle it and the
  day is marked PARTIAL. Not a priority for him.
- **Week of 2026-11-16, checked 2026-11-20 after a missed ThetaData payment: no lapse in the
  record.** The lapse signature from September (09-08 → 09-11) is the options arm silently
  writing **zero trades with no outage rows**. This week the options arm traded every day
  (30, 34, 18, 29, 28 ATM trades), quote ages on flagged rows were 6–12 s, and no
  permission or subscription error appears. What did go wrong, all network or market:
  - **11-19 INTERRUPTED at 14:00 ET**: `Unable to resolve host mdds-01.thetadata.us` (the
    terminal's upstream, i.e. the laptop's network), frozen to 14:58, no end recorded. The
    16:31 settle rebuilt 3 options and 38 shares positions from history (**+$232.76 and
    +$3,795.99**, same-rule agreement 78/84 and 152/153). QQQ fell about 4% that session.
  - **11-20 PARTIAL**, network out 14:19–14:35. Another 4% down day: options ATM +$3,461,
    shares +$6,293.
  - **11-20 off-ladder option fills: 7 of 28 signals** bought a strike more than 1.5 points
    from the price or with a neighbour arm more than two strikes away (QQQ 09:35–10:00, e.g.
    a 635 call as "ATM" with QQQ at 642.49; SPY 14:15 and 15:40), ATM net of those −$964, and
    **536 `exit_no_quote` rows**: QQQ put stops that could not be priced for 8–17 minutes.
    `feed.chain_quotes` drops rows with a non-positive or crossed market and
    `options.select_arms` takes the nearest surviving strike with no distance limit. One
    other case in 54 sessions, 11-05, also a 4% day. Cause not established; the raw chain is
    not stored. Each fill row carries `strike_distance_pct`, so these can be flagged at
    analysis. **Adding a distance cap is a behaviour change to the frozen test and needs a
    dated amendment; not done.**
  - Daily summary files are missing for 11-06, 11-09 and 11-19 in both arms (trades are all
    in `trades.jsonl`). `backfill_daily --apply` on the laptop rebuilds them, flagged.
    Counted 2026-12-21: more are missing than that. Options: 10-05, 10-06, 10-07, 10-23,
    11-06, 11-09, 11-19, 12-10. Shares: the same without 10-23.
- **2026-11-30 was lost to the pre-open check, and the half day before it is a bad record.**
  Friday 2026-11-27 closed at 13:00, the first half day in the lab's life.
  - **11-30 ABORTED at 09:07 ET, both arms.** `preflight` wanted 300 one-minute bars from
    each of the three prior sessions; a half day has 211 and that is all of them. Fixed the
    same day (`preflight.min_bars`: 300 for a full day, 160 for a scheduled 13:00 close;
    `preflight_warmup_test.py` fails on the old code for 11-30, 12-01 and 12-02). Not a
    behaviour change: no setup, arm, fee or cap moved, hashes unchanged. Without the pull on
    the laptop, 12-01 and 12-02 abort too.
  - **11-27 shares reads −$7,160 and about −$3,885 of that is not a trading result.** The
    shares arm finds a half day by noticing no bar for 12 minutes, so it flattened 26
    positions at **13:13:12 on after-hours quotes** (XLY 5.4% below the 13:00 close, XLI
    4.5% above it, XLP 4.0% below) and took **8 entries at 13:00:06**, six seconds after the
    bell, one with a 4.5% spread. Re-priced at the public 13:00 close with those 8 entries
    removed, the day is about **−$3,275**. Rows not edited; flag `exit_ts` or `entry_ts` at
    or after 13:00 on that date at analysis.
  - 11-27 options: ATM −$751 (all three strikes −$2,287). Six Crabel puts were marked out at
    13:00:06 at a bid of 0 to 1 cent. They were out of the money at the bell, so that is
    what expiry paid. Correct.
  - **The morning after a half day, both arms take prior-day levels from two sessions
    back.** `session.build_warmup` and `levels_live` drop any session under 300 bars. Same
    in every replay, so live and replay agree. Preflight now prints a WARN naming the day.
  - **Amended 2026-11-30, owner approved: a scheduled half day ends at 13:00.** Flatten
    12:55, options take no entry from 12:55, both loops stop at 13:00, the supervisor and
    the recovery tools use the same times. One function, `clock.session_close(day)`. Text in
    `research/forward_test_preregistration.md` and both `FREEZE.json` files. **Hashes
    unchanged, no session excluded, 11-27 not re-priced, not retroactive**
    (`clock.EARLY_CLOSE_RULE_FROM`). `early_close_rule_test.py`: 14 tests fail on the old
    code, 4 pin that a full day does not move. First session under it: **Thursday
    2026-12-24**; 12-28 is the morning after. Not covered: unscheduled early closes, the
    two-sessions-back levels above, and the replay, which still skips half days. The shares
    arm can still take a one-minute trade on the 12:55 to 12:58 bars, as it does at 15:55
    on a full day (10 of 9,253 live trades, net −$14).
  - **11-30 replayed 2026-11-30 into `live_lab_backfill/lost_2026-11-30/` (BACKFILL, never
    counted; the ledger stays ABORTED).** Options ATM −$1,532.86 on 23 trades, 4 winners,
    all 10 setups that traded lost, all 8 puts lost (−$1,047); all three strikes −$4,611.
    Shares +$2,279.66 on 168 trades: GOOGL (+5.3% open to close) is +$2,301 on 9 longs, the
    other 14 symbols net −$21. Fills 336/336 and 138/138 inside public minute bars.
    **The stale reference, measured:** warm-up took 2026-11-25 as the prior day, so the lab
    read QQQ as gapping +3.44% (real +0.74%) and SPY +2.10% (real +0.48%). All 13 Gap_Fade
    decisions targeted Wednesday's close and could not reach it (options ATM −$365, shares
    −$139); 5 of the 11 share symbols had a real gap under the setup's 0.5% minimum.
  - **Amended 2026-12-01, owner approved: the morning after a half day, the half day is
    yesterday.** Prior-day open, high, low and close, the six lines' yesterday and the
    indicator seed come from its bars before 13:00 (at least 160). He approved "close, high
    and low"; the six lines and the seed follow from the same rule and are in, stated in
    the amendment. (Corrected 2026-12-21: "close, high and low" were the assistant's words
    in the proposal; his were "yes write the amendment and then push it". The open, the six
    lines and the seed go beyond what he was shown; he was told and did not reply. The
    amendment text carries the same correction.) **The four multi-day baselines still use full sessions only. Hashes
    unchanged. Half days from 2026-12-24 on; 11-27 is never used** (`clock.half_day`).
    `half_day_prior_test.py`: 4 tests fail on the old code, 5 pin what must not move. First
    morning under it: **2026-12-28**. This replaces "two sessions back" above for dates
    from then on.
- **Live screen, added 2026-12-04 (`live_screen.py`, `live_screen.html`).** A local,
  read-only page of the session while it trades: `python -m trade_analysis.live_lab.live_screen`,
  then `http://127.0.0.1:8765`. Any recorded day can be replayed. **The rule it exists
  around: on Windows an ordinary open handle on `positions_open.json` or `signals.jsonl`
  makes the lab's `os.replace` raise and kills an arm.** So it opens lab files only through
  `open_shared` (share read, write and delete), never reads the positions file, proves both
  with `self_check` before it starts and refuses to start if that fails. It never writes
  under `live_lab_data/`, never builds a `LabStore`, never touches the Theta Terminal (the
  price line is public minute bars; `--no-prices` turns it off) and listens on 127.0.0.1
  only. **Any future tool that reads lab files during a session must use `open_shared`.**
  The Windows path of `open_shared` has only been run by its self-check, not on this
  sandbox. Not started by autostart; he runs it by hand.
  **Corrected 2026-12-21, measured on the laptop while a session was running: `open_shared`
  does not do what this entry says, and the sentence in bold above is wrong as a safety
  rule.** `python -m trade_analysis.live_lab.live_screen --check` printed `FAILED -- a held
  file could NOT be replaced: PermissionError(13, 'Access is denied')`. A probe on throwaway
  files, in the temp folder and again in a folder under `Documents\stock`, gave the same four
  answers both times: a file held open through `open_shared` blocks `os.replace` exactly as
  an ordinary `open` does, and an append gets through with either.
  - **The rule that holds: while a session runs, never open `positions_open.json` (replaced
    after every tick, `store.py:318`) or `signals.jsonl` (replaced at the start-up roll,
    `store.py:213`) by any method.** Those are the only two lab files the lab replaces.
  - The append-only files (`trades.jsonl`, `session_ledger.jsonl`, `events.jsonl`,
    `outages.jsonl`, both arms) can be read during a session: an open read handle does not
    block the lab's append.
  - The self-check did its job. The screen refuses to start, so it has not hurt the lab, and
    **it cannot run on the laptop as built**: it follows `signals.jsonl`. The docstring of
    `live_screen.py` still states the false premise; the code was not changed.
  - Run from inside the Claude desktop app on Windows 11 with Python 3.12.10. Not yet
    repeated from his own PowerShell window. Both arms kept writing through it.
  - This was the open item "the live screen on Windows" in
    `context_recovery/20_handoff_2026-12-21.md` section 6.2: now run, and it failed.
- **The Space follows the lab by itself, added 2026-12-06.** `huggingface_space/lab_feed.py`
  and `two_weeks_tab.py` add a *Last two weeks* tab: the last ten trading days and where the
  result sat, read from the PUBLIC GitHub repo's trade files at view time (cached 15 min).
  **Nothing is uploaded daily and nothing runs on the laptop for it**; the lab's 16:00 push
  is the update. The deployed Space was byte-identical to `huggingface_space/` before this
  (checked 2026-12-06; last upload 2026-10-31), and its *Live forward test* tab is a
  hand-built snapshot that stops at 2026-09-24. Tests: `trade_analysis/space_feed_test.py`.
  A byte-range fetch of only the file tails does not work on raw.githubusercontent.com (it
  ranges the gzip stream; `bytes=-N` answers 501), so whole files are fetched, 1.7 MB on
  the wire. Uploading to the Space needs a Hugging Face write token; never paste one in chat.
  **Uploaded by him 2026-12-08 13:47 UTC; the tab is live and follows the record** (checked
  2026-12-17: Space RUNNING, six tabs, record through 12-16, three charts, no exception).
  **Live defect found the same day: Streamlit markdown reads a pair of dollar signs as maths**,
  so "made $14,314 on 1,205 trades ... lost $23,845" came out as run-together italics in the
  "Where the result sat" list and the whole-record box. My local check on 12-07 missed it.
  Fixed in the repo (`lab_feed.md`, used on every sentence that can carry money; two tests in
  `space_feed_test.py` that fail on the old code and name the lines). **Uploaded by him
  2026-12-20 05:38 UTC** (`python huggingface_space/tools/upload_space.py --only lab_feed.py
  two_weeks_tab.py --push`) **and checked on the live page after the rebuild: the sentences
  read correctly.** The deployed files match the repo apart from Windows line endings. What
  finally got a token into `HF_TOKEN` without it touching the chat: start a loop that waits
  for the clipboard to look like a token, THEN press the copy button on the token page.
  Copying the command after the token overwrites the clipboard (it failed that way five times).
  **His question 2026-12-20: why were the other five tabs unchanged.** On 12-07 his "looks
  more like a statistics project than an AI project" was answered with one line and a new
  tab, nothing else.
  **Reordered 2026-12-20, he approved ("Reorder Space tabs").** Four tabs: *Live system*
  (what it is, counts read from the record at view time, how a session runs in five steps,
  then the two weeks), *Signal analyzer (demo)*, *Silent-bug gallery*, *Research* (what was
  found, then the fill-price explorer). *Live forward test* is gone: `render_live` deleted,
  its data still sits unused in `research_snapshot.json`. **The analyzer was put LAST on
  2026-09-25 because it calls direction; it is now second, still not first, caption kept.**
  `lab_feed.record` gives the counts (12-20: 76 sessions, 13,336 trades at the main strike,
  44 full days, 28 partial, 4 cut short). Every sentence in "How a session runs" was checked
  against the lab's code that day. `space_feed_test.py` pins the tab order and fails on any
  sentence that names a removed tab (4 new tests, all fail on the old app). All four tabs
  opened at 1280 and 390 px in a local run: no exception, no sideways scroll.
  **Also corrected on the Research tab:** the card "Capping winners lost money every time it
  was measured ... on three different datasets", retracted in this file on 2026-10-21, now
  says both mechanical tests and that the journal is fragile. Builder and snapshot both.
  **In the repo; on the Space only after he uploads:** `python
  huggingface_space/tools/upload_space.py --only streamlit_app.py two_weeks_tab.py lab_feed.py
  README.md research_snapshot.json tools/build_research_snapshot.py --push`. Not done: a
  visible link to the GitHub repo on the page (never asked). Do not restructure the public
  Space again without his yes.
  **He uploaded it 2026-12-20 07:43 UTC and it is live** (checked: serving that commit, four
  tabs in order, no exception at 1280 or 390 px, files match the repo apart from line endings).
  **The Space's start-up log, which he pasted, showed two warnings:**
  - `use_container_width will be removed after 2025-12-31`, 13 calls. `streamlit` is
    unpinned in the Space's `requirements.txt`, so the day a release drops the option every
    chart and table on the public page raises. Fixed in the repo: all 13 are now
    `width="stretch"` (checked on 1.68.0: charts 1120 of 1120 px, the Analyze button fills
    its column, zero deprecation lines in the app log). `space_feed_test.py` fails if the
    option comes back. **He uploaded it 2026-12-20 07:59 UTC and it is live:** the new
    start-up log has no such line, the deployed file has zero uses, and on the live page the
    charts are 1120 of 1120 px, the button fills its column, four tabs, no exception.
  - `yfinance/utils.py:611 ... 'generic' unit for NumPy timedelta is deprecated, and will
    raise`. It is the comparison `(dt2 - dt1) < pd.Timedelta(interval)` under pandas 2.3 with
    NumPy 2.5, so every interval is affected. When NumPy makes it an error: the first tab
    loses only its QQQ line (that fetch is wrapped), **the analyzer loses all its bars**.
    Not fixed. The guard would be a NumPy ceiling at the version the Space runs, which is
    not visible from here; it is in the Space build log's "Successfully installed" line.
  - **Flicker on the Space page, he reported it 2026-12-20: a paragraph re-wrapping several
    times a second.** Cause measured on the live page: the Space page resizes the app's
    frame to fit its content; at one window width (2784 px with real scrollbars) the content
    came out taller than the frame, a scrollbar appeared, the page got 10 px narrower, the
    text re-wrapped 25 px taller, the frame grew, the scrollbar went, and round again: **19
    flips in 7 s**. Fix, one CSS rule in the `<style>` block of `streamlit_app.py`:
    `[data-testid='stMain'] { scrollbar-gutter: stable; }` (0 flips at every width tried with
    it injected into the live page). In the repo with a test. **He chose to put it on the
    Space himself**; until then the live page still flickers at some widths.
    **He did, 2026-12-21 03:23 UTC** (two commits under his account titled "Update
    streamlit_app.py"; the deployed file equals the repo's apart from line endings). How he
    did it is not established: the site's editor and the one-file uploader write the same
    title. Whether the flicker is gone on his own screen has not been confirmed.
    **A headless browser hides scrollbars by default, so no check of mine could have seen
    this.** Launch with `ignoreDefaultArgs: ['--hide-scrollbars']` and watch for several
    seconds when checking layout inside the Space page.
  - **Do not touch the Space's `requirements.txt` for tidiness.** The Dockerfile installs
    from it in a cached layer; any edit forces a fresh install of every unpinned package
    (numpy, torch, streamlit) on the public page. A floor for streamlit was written and
    reverted for that reason the same day.
- **The two-week page is one command (2026-12-11).** `python research/two_weeks_page/build.py
  OUT.html` builds "where the money went" for the last ten trading days from the lab's
  files; publish it to https://claude.ai/artifact/UFWrycxHyQaLns5G33ussU so the link stays
  the same. Its wording follows the data (the first version, for 11-23 to 12-02, had a
  story about shorts written into it). 11-25 to 12-09: lost $20,543 on paper, options
  −$3,675, shares −$16,868, shorts −$14,342, longs −$6,201, trades opened before 10:00
  −$18,254, 2 of 9 sessions up. The 12-10 record had not reached GitHub when it was built.
- **What kind of day pays the lab, descriptive, not audited (computed 2026-12-11,
  `python research/day_types/day_types.py`).** "Straight" = for each of the 15 symbols,
  |close − open| / (high − low) from public daily bars, median across the 15. Near 1: prices
  went one way and closed at the far end. Near 0: they travelled and came back. Whole record,
  71 sessions, 24 up, total **−$3,196**: on the 35 straight days (≥ 0.45) the lab made
  **+$82,879**, 23 up; on the 36 back-and-forth days it lost **−$86,075**, **1 up**. The
  least straight third is 0 up of 23. Both arms show it. The 0.45 cut was picked on 11-25 to
  12-11 and then read on the 60 sessions before: 20 of 29 up against 1 of 31; cuts from 0.35
  to 0.55 say the same. Two weeks to 12-11: green days 12-03, 12-04, 12-10 (13 to 15 of 15
  symbols the same way); small losses 11-25, 12-01, 12-07 (straight, but a small move or the
  first half hour pointed the wrong way); big losses 11-27, 12-02, 12-08, 12-09, 12-11 (all
  five back and forth, both sides lost, stops on 31 to 49% of trades against 24 to 26% on the
  green days). **This is what the book is, not an edge: straightness is only known at the
  close, and a book of breakouts with stops must lose when moves come back. Whether the day
  type can be told by 10:00 has never been measured. Not a filter; do not propose one
  without a pre-registered test.**
  **Corrected 2026-12-12, he caught it: "only known at the close" was too black and white,
  and the BOOKED running total on the pages hides what he watches.** A trade is booked when
  it closes and winners close late. `python research/day_types/quit_early.py`: last 38
  sessions (10-16 to 12-11; public 5-minute bars reach back 60 days only, the bars used are
  saved beside it), shares marked every 5 minutes, options booked. Booked, 1 of 71 days was
  up $1,000 and finished down. Marked, **23 of 38 were up $1,000+ at some point and 9 of
  those finished down** (11-04: +$3,623 at 10:15, finished −$2,083), all nine peaks between
  09:45 and 11:20. Quitting the first time up $1,000 (shares closed at the mark, options take
  no new entry): 20 green days not 14, median day +$512 not −$776, better on 14 days and
  worse on 9, and **total +$3,995 not +$12,443**, because 11-05, 11-09 and 11-20 give
  $28,626 not $53,457. Without those three days every rule still loses (−$20k to −$31k
  against −$41,014 held). Quit at 11:00: +$15,690, a wash. Being ahead at 10:00, 11:00 or
  12:00 says nothing about the rest of the day (rank correlation +0.02, +0.03, +0.10; noise
  0.16), and 11-20 was behind all morning and finished +$9,754. Rules picked after looking,
  three days decide the sign, open options cannot be priced here. **Not a reason to add a
  profit lock or a time stop to the frozen test: that is a behaviour change, needs a dated
  amendment and a test fixed in advance.** For his own trading his point stands: his exits
  carry his record.
- **2026-12-10 INTERRUPTED, 2026-12-11 PARTIAL.** 12-10: the laptop's network lost
  `mdds-01.thetadata.us` at 15:03 ET and no end was recorded; 2 options and 31 shares
  positions were rebuilt from history (**+$982 and +$3,137**). The day reads +$3,183 and the
  part traded live is **−$936**. Reconstructed, not live. 12-11: lab not running 14:36 to
  16:00, entries frozen, no trade flagged reconstructed. The two-week page now covers 11-30
  to 12-11: lost $13,226, shorts +$5,335, longs −$18,561, 3 of 9 sessions up.
- **2026-12-14 and 12-15, both COLLECTED, nothing reconstructed.** Both days all 15 symbols
  fell. 12-14 lost **$2,175**: QQQ rose 0.85% in the first half hour, then fell to close at
  its low (−1.5% from the open); longs −$5,970 (6 of 87 won), shorts +$3,795, trades opened
  before 10:00 −$4,270. 12-15 made **+$6,647**, the fourth best day of 73: QQQ opened 0.9%
  higher and fell 1.7% from the open with its high at 09:30 and low at 15:55; shorts +$7,981
  on 184 trades, longs −$1,335 on 33; options +$1,911, shares +$4,736. Fills 380/380 and
  162/162 inside public minute bars. Whole record now **+$1,275** over 73 sessions, 25 up.
  Two-week page 12-02 to 12-15: lost $8,418, shorts +$17,945, longs −$26,362, 4 of 10 up.
  **The public daily bar for the newest session can have no close for hours after the bell**
  (seen 00:05 ET on 12-16). `two_weeks_page/build.py` crashed on it and
  `day_types/day_types.py` silently dropped the newest session; both now build that day from
  5-minute bars and print a note, and a dropped session prints a WARNING.
- **2026-12-16 to 12-18, all COLLECTED, nothing reconstructed (ledger and totals only, fills
  not checked; checked 2026-12-21, all inside public minute bars).** 12-16 −$4,362 (shorts −$4,814). 12-17 **+$14,998, the second best day of
  76**: longs +$15,392, options +$6,263, shares +$8,735. 12-18 +$5,294 (longs +$8,092). Whole
  record **+$17,206** over 76 sessions, 27 up. Still resting on a handful of days: the five
  best sum to +$75,101.
- **What the record's total is made of, counted 2026-12-21 for the handoff
  (`context_recovery/20_handoff_2026-12-21.md` section 1; hashes: options `ccd00ac71f8243e9`,
  shares `7c6414fc549315f3`, unchanged since the 2026-09-25 amendment).** Plain sum of the
  rows through 12-18: **+$17,205.64**, 76 sessions, 13,336 trades.
  - **368 rows flagged `reconstructed` sum to +$20,187.82; every other row sums to
    −$2,982.18.** 309 of the 368 are positions held to the close and carry all of it. **Do not
    read that as "live trading loses"**: a position still open at an outage is one not yet
    stopped out, so removing the rebuilt rows removes held-to-close winners and keeps every
    stop (whole record: held to close +$118,215, targets +$164,276, stops, trailing stops and
    failed breaks together −$266,124). It does mean about $20,000 of the record was priced
    from history, not live, plus $4,232 on 209 exits caught up from history. The assistant told him
    the first half without the second on 2026-12-21 and corrected it the same day.
  - **Every total in this file, on the Space and on the pages ignores
    `trade_corrections.jsonl`.** With the lab's own repairs applied the total is +$18,223.31
    (exact repairs) or +$19,289.62 (all). Repairs in force: two options days (09-17, 09-18)
    and six shares days between 2026-09-11 and 2026-11-04.
  - **"44 full days of 76" is ledger labels.** Six of the 44 contain rebuilt trades.
  - **The lab's own dashboard** (`python -m trade_analysis.live_lab.dashboard --lab-dir COPY`,
    and `--arm SHARES` on the shares folder; run it on a copy, it opens the lab's store).
    Options: 1 of 15 setups has reached 200 trades, the first evaluation point (MOMO_CHASE,
    293): `no effect (Holm)`; none has reached the powered 377. Shares: past its governing bar
    (60 sessions; 74 run), 13 of 15 setups past 200 trades, 12 past 377: `no effect (Holm)` for
    all 13. Options is at a first look. Shares is not.
  - Fills of 12-16, 12-17 and 12-18 checked against public minute bars: all inside. The two
    scripts used all session are now `research/lab_checks/fetch_bars.py` and `check_fills.py`.
- **Short side against long side, descriptive, not audited (computed 2026-12-02, both arms,
  options main strike).** Whole record through 12-02: shorts **+$29,271**, longs **−$22,826**.
  The 58 sessions before 11-23: shorts +$55,680, longs −$24,428, and three falling days
  (11-05, 11-19, 11-20) supply $55.2k of that short profit. The six sessions 11-23 to 12-02,
  while QQQ rose from 608 to 666: shorts **−$26,409**, longs +$1,603; 273 shorts opened before
  10:00 lost $19,879 and 193 of them were stopped. Same book, market going the other way.
  **Not a reason to drop a side or a setup, and do not propose one**: the split flips with the
  tape and was read after the fact. Page: https://claude.ai/artifact/XrCCUxpk8Sc2XSTV7jmutQ
- **Per-setup baseline, descriptive, not audited** (`research/setup_baseline_results.md`,
  2026-11-20): over the 2018–2022 shares replay no setup with real volume is positive; on
  options 2020–2022 only IntradayMomentumBoundary is (+$8.6 a session, all from 2022);
  picking first-half winners earns +$0 (shares) and +$18 (options) a session afterwards.
  Live totals rest on 11-05, 11-09 and 11-20: without the two largest days options is −$75
  and shares −$194 a session. The holdout has never been read per setup.
- **BTC 15-minute market: recorder and paper test, added 2026-12-21 at his request
  (`trade_analysis/btc15/`). An experiment, separate from the lab. Real trading is off and
  there is no order code; a test fails if any is added. The assistant does not place trades.**
  The contract is KalshiEX series `KXBTC15M` ("BTC price up in next 15 mins?"), which
  Robinhood's pages say it offers; matched by the settlement wording, not by comparing quotes.
  Public data, no login. `python -m trade_analysis.btc15.recorder` (add `--status` for
  coverage counted from the clock), `python -m trade_analysis.btc15.paper --rule ...
  --fee-rate R --broker-fee F` (no default fee on purpose). Data goes to `btc15_data/`, git
  ignores it, and the recorder refuses to write under `live_lab_data/`.
  - **The public market LIST is cached 15 seconds on the server (single market: 5). The order
    book is not.** Measured: the book moved 11 cents in 10 seconds while the list stood still.
    Prices come from the order book only.
  - Paper fills are the ask one poll after the rule decides; a market first seen more than
    30 s into its window is not traded. Still an estimate, and a kind one.
  - Published fees: exchange 0.07 x price x (1 - price) a contract; Robinhood says at most 1
    cent commission, whether on top is unconfirmed. A coin flip at 50 cents needs about 52 to
    53 wins in 100 to break even.
  - His position, 2026-12-21: the shares and options nulls do not settle BTC; measure first.
    Any rule is written down before its data is read. 24 tests; 18 deliberate breaks caught.
  - **One rule frozen 2026-12-22 before 09:00 UTC (`research/btc15/preregistration.md`,
    `trade_analysis/btc15/frozen.py`).** He had no hypothesis and asked the assistant to propose
    one: at 7 min 30 s buy the side priced above 50 cents, 10 contracts, hold to the result.
    Counts only windows opening from 2026-12-22T09:00:00Z. His requirements: profit after costs
    above zero AND ahead of always-up and always-down on the identical windows. **400 trades is
    a review, not proof. The fees (0.07, plus 1 cent) are UNVERIFIED until seen on an order
    ticket.** `python -m trade_analysis.btc15.frozen` is the scheduled check: it starts the
    recorder if it is down and prints counts only, never who won (a test flips every result and
    demands the same text). `--reveal` prints the result with ranges, worse fills and other fee
    readings; before 400 trades it is labelled an early look. Do not reveal early unasked. A
    second rule on the same data is a new test with its own freeze. 33 tests; 12 more breaks
    caught. The recorder now takes a lock, one per folder: on 12-22 two ran side by side for 15
    seconds (before the freeze) because the process id noted for the first was its launcher's.
  - **2026-12-22, later the same day.** (a) He revealed early at about 70 trades; recorded in the
    prereg under "Record of looks", figures not recorded, the assistant did not re-run it.
    (Corrected 2026-12-23: he pasted his saved output and it is now in the prereg word for word:
    70 trades, 56 right, 80.0% against 81.3% needed, -$9.20 after frozen costs, every usable
    range includes zero. Settles nothing. Its "by days" ranges rest on 2 days and are not usable.) Every
    `--reveal` now logs to `btc15_data/reveals.jsonl`. Continue unchanged to 400; do not
    optimise. (b) The Windows task "BTC15 paper check" (root folder `\`) ran every 30 minutes
    from 07:00 UTC to 02:00 UTC 12-23, then was gone; Task Scheduler history is off on the
    laptop, so who removed it is not established (the assistant's previous reply carried an
    Unregister command with a Run button). Re-created the same evening. The recorder itself
    never stopped; one network gap of 65 minutes cost 4 windows. (c) Robinhood's official
    schedule read: commission 10% (5% with Gold) x price x (1 - price), help page caps it at
    1 cent a contract, KalshiEx exchange fee a flat 1 cent a contract a side. The frozen fees
    (0.07 formula plus 1 cent) stay the test of record; the published ones print under their
    own heading. Not yet seen on an order ticket. 35 tests.

## STILL OPEN

- **HF token exposed in `~/.bash_history` on the shared Discovery filesystem —
  revocation unconfirmed.** Highest-priority item in the project. Not code.
- **Old keys in this repo's git history, and the repo is public** (`context_recovery/00_START_HERE.md`
  section 5, rotation recorded as "NO" on 2026-10-13). Not touched since; he was reminded on
  2026-12-21. Not code.
- **Everything else open on 2026-12-21 is listed in `context_recovery/20_handoff_2026-12-21.md`
  section 6.** Two dates in it: Thu 2026-12-24 is the first half day under the 13:00 rule and
  Mon 2026-12-28 the first morning that uses a half day as yesterday. Neither has run live.
- The unwritten selection rule: 92% of sessions break a line by 09:40. Whatever picks
  *which* break he takes has never been written down, and every measurement says the entry
  is null while the exits carry his record.

  **Do NOT say "he takes 1–2 trades around 11:39." Both numbers were wrong and he caught
  it.** The journal is **2.90 trades/day** (357 round trips / 123 days,
  `entry_timing_results.md:17-21`). And **11:39 is a median, not a cluster** — quoting it
  as the hour he trades assumes a single-peaked distribution that has never been checked.
  If his entries are bimodal, the median sits in the gap where he trades *least*. Corrected
  in `breakout_options_results.md` §5 and `six_lines_results.md` §6.

  **General rule this exposed: never quote a median as a location without the histogram.**
  A median of a two-humped distribution describes an hour that may hold no trades at all.
  This is the project's standard bug class wearing a new hat — a confident number that
  measured nothing.

- **The journal entry-time histogram HAS now been run** — 2026-09-22, on the lab machine,
  443 round trips over 158 days = **2.80 trades/day**. (The 2.90 figure above came from
  `entry_timing_results.md`, 357/123; both are right for their snapshot, the CSV has grown.)

  **Measured shape: busiest bucket 09:45 (41 trades). Median 11:44, roughly two hours
  later.** Right-skewed — a long thin afternoon tail drags the median well past the
  quarter-hour he actually trades in. `peaks()` returns two modes (09:45, 11:00) but the
  split clears by only **2.04 sigma** of counting noise, so **describe it as one peak plus
  a noisy declining plateau, not as two humps.**

- **OPEN and exploratory: his P&L alternates sign by time of day.** From the same run,
  whole book **+$1,502 over 442 trades = +$3.40/trade**:

  | window | n | total | per trade |
  |---|---|---|---|
  | 09:30–09:45 | 66 | **+$2,806** | +$42.52 |
  | 10:00–11:30 | 157 | **−$3,183** | −$20.28 |
  | 11:45–13:30 | 130 | **+$3,514** | +$27.03 |
  | 13:45–15:45 | 89 | **−$1,635** | −$18.37 |

  **Do NOT treat this as a finding yet, and do not let him trade it yet.** Three reasons,
  all of them this project's own settled lessons: (a) the window boundaries were chosen
  *after* seeing the histogram — 26 buckets with free choice of contiguous groupings is
  the garden of forking paths that `momo_sweep_results.md` spent 2,822,400 cells
  demonstrating; (b) no day-clustering, and 442 trades over 158 days are not independent;
  (c) P&L here is tail-dominated, so a bucket mean can be one fill. (Corrected 2026-10-21:
  this used to cite "73.9% in the top 1% of trades" — that figure is the IMB shares
  strategy, `imb_stress_results.md:69`, not his journal.) The `med $` and `top1 %` columns were added to the histogram for exactly (c) —
  a bucket whose mean and median disagree in sign is one trade, not an hour.
