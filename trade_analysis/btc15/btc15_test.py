"""The BTC 15-minute recorder and paper test must not be able to lie quietly.

Offline: every reply is a fixture shaped like the real ones read on 2026-12-21. The tests
that matter are about what must NOT happen: a stale quote passed off as live, a network hole
with no row, a lost result after a restart, a window nobody saw counted as fine, a paper fill
at the price the rule had already seen, a result scored without fees.
"""
from __future__ import annotations

import ast
import datetime as dt
import json
from pathlib import Path

import pytest

from . import feed, frozen, paper
from . import recorder as R

UTC = dt.timezone.utc
T0 = dt.datetime(2026, 12, 21, 18, 15, 0, tzinfo=UTC)            # a quarter hour: a market opens


def market(opened=T0, target=44786.95, result="", final="", status="active"):
    closes = opened + dt.timedelta(minutes=15)
    return {"ticker": f"KXBTC15M-{opened:%H%M}", "open_time": feed.stamp(opened)[:19] + "Z",
            "close_time": feed.stamp(closes)[:19] + "Z", "floor_strike": target, "status": status,
            "result": result, "expiration_value": final, "settlement_ts": "", "volume_fp": "100.00"}


def book(yes_bid="0.6200", no_bid="0.3700", size="5000.00"):
    lv = lambda p: [] if p is None else [[f"{float(p) - 0.02:.4f}", "9.00"], [p, size]]  # noqa: E731
    return {"orderbook_fp": {"yes_dollars": lv(yes_bid), "no_dollars": lv(no_bid)}}


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t

    def tick(self, seconds):
        self.t += dt.timedelta(seconds=seconds)


class Net:
    """The three public endpoints, with a switch for a dead network."""

    def __init__(self, clock):
        self.clock, self.down, self.calls = clock, False, []
        self.markets = {}
        self.book = book()
        self.book_headers = {}
        self.spot = {"bid": "44828.39", "ask": "44828.40", "time": "2026-12-21T18:25:26.2Z"}

    def add(self, m):
        self.markets[m["ticker"]] = m
        return m

    def __call__(self, url, timeout=8.0):
        self.calls.append(url)
        if self.down:
            raise OSError("network is down")
        if url == feed.SPOT_URL:
            return self.spot, {}
        if "/orderbook" in url:
            date = self.clock().strftime("%a, %d %b %Y %H:%M:%S GMT")
            return self.book, {"date": date, **self.book_headers}
        if "series_ticker=" in url:
            return {"markets": list(self.markets.values())}, {"age": "7"}
        ticker = url.rsplit("/", 1)[1]
        return {"market": self.markets[ticker]}, {}


def rows(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def make(tmp_path, at=T0 + dt.timedelta(seconds=30)):
    clock = Clock(at)
    net = Net(clock)
    net.add(market())
    return R.Recorder(tmp_path / "data", fetch=net, now=clock), net, clock


# ------------------------------------------------------------------ feed

def test_the_ask_is_the_other_sides_best_bid():
    meta = feed.market_meta(market())
    r = feed.quote_row(meta, book()["orderbook_fp"], T0 + dt.timedelta(seconds=60))
    assert (r["yes_bid"], r["yes_ask"], r["no_bid"], r["no_ask"]) == (0.62, 0.63, 0.37, 0.38)
    assert (r["secs_in"], r["secs_left"], r["target"], r["flags"]) == (60.0, 840.0, 44786.95, [])


def test_best_bid_does_not_depend_on_the_order_levels_arrive_in():
    meta = feed.market_meta(market())
    b = {"yes_dollars": [["0.6200", "5"], ["0.6000", "9"]], "no_dollars": [["0.3500", "9"], ["0.3700", "7"]]}
    r = feed.quote_row(meta, b, T0 + dt.timedelta(seconds=60))
    assert (r["yes_bid"], r["no_bid"], r["yes_ask_size"], r["no_ask_size"]) == (0.62, 0.37, 7.0, 5.0)


def test_a_bad_book_is_kept_and_flagged_never_dropped():
    meta = feed.market_meta(market())
    at = T0 + dt.timedelta(seconds=60)
    q = lambda b, **kw: feed.quote_row(meta, b, kw.get("at", at), kw.get("headers"))  # noqa: E731
    assert q({"yes_dollars": [], "no_dollars": []})["flags"] == ["no_book"]
    assert q({"yes_dollars": [["0.9", "1"]], "no_dollars": None})["flags"] == ["one_sided"]
    assert q({"yes_dollars": [["0.7", "1"]], "no_dollars": [["0.4", "1"]]})["flags"] == ["crossed"]
    assert "closed" in q(book()["orderbook_fp"], at=T0 + dt.timedelta(minutes=15))["flags"]
    assert "not_open" in q(book()["orderbook_fp"], at=T0 - dt.timedelta(seconds=1))["flags"]
    assert q({"yes_dollars": [["1.7", "1"], ["x", "1"], []], "no_dollars": []})["flags"] == ["no_book"]


def test_a_reply_out_of_a_cache_is_flagged_and_cannot_set_the_clock_check():
    meta = feed.market_meta(market())
    at = T0 + dt.timedelta(seconds=60)
    old = {"date": "Mon, 21 Dec 2026 18:15:45 GMT", "age": "15"}
    assert "cached" in feed.quote_row(meta, book()["orderbook_fp"], at, old)["flags"]
    assert feed.skew_seconds(at, old) is None                    # an old date is not a clock reading
    assert feed.skew_seconds(at, {"date": "Mon, 21 Dec 2026 18:15:52 GMT"}) == 8.0


def test_result_row_and_its_own_cross_check():
    at = T0 + dt.timedelta(minutes=16)
    assert feed.settlement_row(market(), at) is None             # no result yet
    no = feed.settlement_row(market(target=44813.15, result="no", final="44786.95"), at)
    assert (no["result"], no["final"], no["target"], no["flags"]) == ("no", 44786.95, 44813.15, [])
    tie = feed.settlement_row(market(target=100.0, result="yes", final="100.00"), at)
    assert tie["flags"] == []                                    # "at least" the target is a yes
    wrong = feed.settlement_row(market(target=44813.15, result="yes", final="44786.95"), at)
    assert wrong["flags"] == ["result_disagrees_with_values"]


# ------------------------------------------------------------------ recorder

def test_prices_come_from_the_order_book_not_from_the_cached_list(tmp_path):
    rec, net, clock = make(tmp_path)
    net.markets["KXBTC15M-1815"].update(yes_bid_dollars="0.1000", yes_ask_dollars="0.1100")
    assert rec.step() == 1
    (r,) = rows(rec.out / "quotes-2026-12-21.jsonl")
    assert (r["yes_bid"], r["yes_ask"]) == (0.62, 0.63)          # the book, not the list's 0.10
    assert r["ticker"] == "KXBTC15M-1815" and r["spot_bid"] == 44828.39 and r["flags"] == []
    assert r["run"] == rec.run_id and r["skew_s"] == 0.0


def test_a_dead_network_is_one_recorded_gap_and_its_length(tmp_path):
    rec, net, clock = make(tmp_path)
    rec.step()
    net.down = True
    for _ in range(3):
        clock.tick(5)
        assert rec.step() == 0                                   # and it did not raise
    net.down = False
    clock.tick(5)
    assert rec.step() == 1
    ev = [(e["kind"], e.get("gap_seconds")) for e in rows(rec.out / "events.jsonl")]
    assert [k for k, _ in ev].count("gap") == 1                  # one row, not one per poll
    assert ("resumed", 15.0) in ev
    assert len(rows(rec.out / "quotes-2026-12-21.jsonl")) == 2


def test_a_reply_that_changed_shape_is_a_gap_not_an_empty_success(tmp_path):
    rec, net, clock = make(tmp_path)
    net.book = {"orderbook": {"yes": [], "no": []}}              # the key the code reads is gone
    assert rec.step() == 0
    assert [e["kind"] for e in rows(rec.out / "events.jsonl")] == ["gap"]
    assert not (rec.out / "quotes-2026-12-21.jsonl").exists()


def test_the_next_market_is_picked_up_at_the_quarter_hour(tmp_path):
    rec, net, clock = make(tmp_path)
    net.add(market(T0 + dt.timedelta(minutes=15), target=None, status="initialized"))
    rec.step()
    clock.tick(14 * 60 + 35)                                     # 5 s into the next quarter hour
    net.markets["KXBTC15M-1830"]["floor_strike"] = 44750.3      # published just after the open
    rec.step()
    a, b = rows(rec.out / "quotes-2026-12-21.jsonl")
    assert (a["ticker"], b["ticker"]) == ("KXBTC15M-1815", "KXBTC15M-1830")
    assert (b["secs_in"], b["target"], b["flags"]) == (5.0, 44750.3, [])


def test_a_result_is_asked_for_until_it_exists_and_written_once(tmp_path):
    rec, net, clock = make(tmp_path)
    net.add(market(T0 + dt.timedelta(minutes=15)))
    rec.step()
    clock.tick(14 * 60 + 45)                                     # 15 s after the close, no result yet
    rec.step()
    assert not (rec.out / "settlements.jsonl").exists()
    net.markets["KXBTC15M-1815"].update(result="yes", expiration_value="44800.00")
    for _ in range(6):
        clock.tick(5)
        rec.step()
    (s,) = rows(rec.out / "settlements.jsonl")                   # exactly one row
    assert (s["ticker"], s["result"], s["final"], s["flags"]) == ("KXBTC15M-1815", "yes", 44800.0, [])


def test_a_restart_asks_again_for_every_result_it_does_not_have(tmp_path):
    rec, net, clock = make(tmp_path)
    net.add(market(T0 + dt.timedelta(minutes=15)))
    rec.step()                                                   # saw the 18:15 market, then died
    clock.tick(20 * 60)
    net.markets["KXBTC15M-1815"].update(result="no", expiration_value="44700.00")
    again = R.Recorder(tmp_path / "data", fetch=net, now=clock)
    assert "KXBTC15M-1815" in again.pending
    again.step()
    assert [s["ticker"] for s in rows(again.out / "settlements.jsonl")] == ["KXBTC15M-1815"]
    third = R.Recorder(tmp_path / "data", fetch=net, now=clock)  # and does not ask twice
    assert "KXBTC15M-1815" not in third.pending


def test_no_market_open_is_an_event_and_not_a_gap(tmp_path):
    clock = Clock(T0 + dt.timedelta(seconds=30))
    net = Net(clock)                                             # the exchange lists nothing
    rec = R.Recorder(tmp_path / "data", fetch=net, now=clock)
    assert rec.step() == 0 and rec.step() == 0
    assert [e["kind"] for e in rows(rec.out / "events.jsonl")] == ["no_open_market"]


def test_it_refuses_to_write_into_the_frozen_lab(tmp_path):
    with pytest.raises(ValueError, match="live_lab_data"):
        R.Recorder(tmp_path / "live_lab_data" / "btc")
    assert not (tmp_path / "live_lab_data").exists()


def _poll_rows(opened, seconds):
    meta = feed.market_meta(market(opened))
    return [feed.quote_row(meta, book()["orderbook_fp"], opened + dt.timedelta(seconds=s)) for s in seconds]


def test_status_counts_what_should_be_there_from_the_clock(tmp_path):
    """Three quarter hours lie between the first and the last poll. One was never seen and one
    has a five-minute silence. Counting only the markets that were seen would say 2 of 2."""
    out = tmp_path / "data"
    out.mkdir()
    q = lambda m: T0 + dt.timedelta(minutes=m)                   # noqa: E731
    recorded = (_poll_rows(q(-15), [890]) + _poll_rows(q(0), range(5, 900, 5))
                + _poll_rows(q(30), list(range(5, 300, 5)) + list(range(600, 900, 5)))
                + _poll_rows(q(45), [205]))
    with open(out / "quotes-2026-12-21.jsonl", "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in recorded)
    with open(out / "settlements.jsonl", "w", encoding="utf-8") as fh:
        fh.write(json.dumps(feed.settlement_row(market(q(0), result="yes", final="44800"), q(16))) + "\n")
    s = R.status(out)
    assert (s["expected"], s["complete"]) == (3, 1)
    assert s["missing"] == ["2026-12-21T18:30Z"]
    assert s["holed"] == ["2026-12-21T18:45Z"]
    assert s["no_result"] == ["2026-12-21T18:30Z", "2026-12-21T18:45Z"]


# ------------------------------------------------------------------ paper test

def tape(ticker, asks, opened=T0, step=5, start=55, lead=True):
    """Quote rows `step` seconds apart from `start`; `asks` are the yes asks, the spread is one
    cent. `lead` puts one more row 5 seconds after the open, as a recorder that was running
    would have: without it the market counts as first seen late."""
    meta = {**feed.market_meta(market(opened)), "ticker": ticker}
    out = []
    for secs, a in ([(5, 0.5)] if lead else []) + [(start + i * step, a) for i, a in enumerate(asks)]:
        b = {"yes_dollars": [[f"{a - 0.01:.4f}", "5000"]], "no_dollars": [[f"{1 - a:.4f}", "5000"]]}
        out.append(feed.quote_row(meta, b, opened + dt.timedelta(seconds=secs)))
    return out


RESULT = {"A": {"result": "yes"}, "B": {"result": "no"}}


def test_the_fill_is_the_next_poll_not_the_price_the_rule_saw():
    quotes = {"A": tape("A", [0.40, 0.50, 0.55, 0.60])}          # minute 1 is the second row
    trades, counts = paper.replay(quotes, RESULT, paper.always("yes", 1), 0.07, 0.02)
    (t,) = trades
    assert (t["price"], t["decided"][11:19], t["filled"][11:19]) == (0.55, "18:16:00", "18:16:05")
    # 100 contracts: win 100 x (1 - 0.55) = 45.00; fee ceil(0.07 x 100 x 0.55 x 0.45) = 1.74, + 2.00
    assert (t["won"], t["fee"], t["pnl"]) == (True, 3.74, 41.26)
    # the broken version, filling at the row the rule decided on, gets a better price: 0.50
    (cheat,), _ = paper.replay(quotes, RESULT, paper.always("yes", 1), 0.07, 0.02, delay_rows=0)
    assert cheat["price"] == 0.50 and cheat["pnl"] > t["pnl"]


def test_a_rule_is_shown_the_past_only_and_never_the_result():
    seen_lengths = []

    def spy(seen):
        seen_lengths.append(len(seen))
        assert all("result" not in r for r in seen)
        assert seen[-1]["ts"] == max(r["ts"] for r in seen)
        return None

    quotes = {"A": tape("A", [0.5, 0.5, 0.5])}
    trades, counts = paper.replay(quotes, RESULT, spy, 0.07, 0.02)
    assert seen_lengths == [1, 2, 3, 4] and trades == [] and counts["no_signal"] == 1


def test_a_losing_trade_costs_the_price_and_the_fee():
    quotes = {"B": tape("B", [0.40, 0.50, 0.55])}
    (t,), _ = paper.replay(quotes, RESULT, paper.always("yes", 1), 0.07, 0.02)
    assert (t["won"], t["pnl"]) == (False, -58.74)               # -55.00 - 3.74


def test_buying_no_pays_the_no_ask():
    quotes = {"B": tape("B", [0.40, 0.50, 0.55])}                # yes bid 0.54, so the no ask is 0.46
    (t,), _ = paper.replay(quotes, RESULT, paper.always("no", 1), 0.07, 0.0)
    assert (t["side"], t["price"], t["won"]) == ("no", 0.46, True)


def test_every_market_lands_in_exactly_one_count():
    thin = tape("T", [0.5, 0.5, 0.5])
    thin[-1]["yes_ask_size"] = 10.0                              # the row the fill would use
    bad = tape("X", [0.5, 0.5, 0.5])
    bad[-1]["flags"].append("cached")
    quotes = {
        "A": tape("A", [0.5, 0.5, 0.5]),                         # traded
        "L": tape("L", [0.5, 0.5]),                              # rule fires on the last row
        "Q": tape("Q", [0.5], start=10),                         # rule never fires
        "U": tape("U", [0.5, 0.5, 0.5]),                         # no result recorded
        "S": tape("S", [0.5, 0.5, 0.5], start=355, lead=False),  # first seen six minutes in
        "T": thin, "X": bad,
    }
    trades, c = paper.replay(quotes, RESULT, paper.always("yes", 1), 0.07, 0.02)
    assert [t["ticker"] for t in trades] == ["A"]
    assert c == {"markets": 7, "traded": 1, "before_start": 0, "started_late": 1, "no_signal": 1,
                 "no_later_quote": 1, "bad_quote": 1, "thin_quote": 1, "no_room": 0, "no_result": 1}
    assert sum(v for k, v in c.items() if k != "markets") == c["markets"]


def test_a_market_first_seen_late_or_with_a_hole_is_not_traded_at_the_wrong_minute():
    """Seen live on 2026-12-21: a recorder started six minutes into a window, and "always yes at
    minute 1" bought at minute 6."""
    late = {"A": tape("A", [0.5, 0.5, 0.5], start=355, lead=False)}
    trades, c = paper.replay(late, RESULT, paper.always("yes", 1), 0.07, 0.02)
    assert trades == [] and c["started_late"] == 1
    hole = {"A": tape("A", [0.5, 0.5, 0.5], start=240)}          # open, then silence to minute 4
    trades, c = paper.replay(hole, RESULT, paper.always("yes", 1), 0.07, 0.02)
    assert trades == [] and c["no_signal"] == 1


def test_fees_round_up_and_have_no_default():
    assert paper.order_fee(0.55, 100, 0.07, 0.02) == 3.74        # 1.7325 -> 1.74, + 100 x 0.02
    assert paper.order_fee(0.50, 1, 0.07, 0.0) == 0.02           # 0.0175 -> 0.02
    with pytest.raises(SystemExit):
        paper.main(["--rule", "always_yes"])                     # no fee given: no number


def test_a_flagged_or_conflicting_result_is_not_scored(tmp_path):
    with open(tmp_path / "quotes-2026-12-21.jsonl", "w", encoding="utf-8") as fh:
        for t in ("A", "B", "C"):
            fh.writelines(json.dumps(r) + "\n" for r in tape(t, [0.5, 0.5, 0.5]))
    res = [{"ticker": "A", "result": "yes", "flags": []}, {"ticker": "A", "result": "no", "flags": []},
           {"ticker": "B", "result": "no", "flags": ["result_disagrees_with_values"]},
           {"ticker": "C", "result": "yes", "flags": []}]
    with open(tmp_path / "settlements.jsonl", "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in res)
    quotes, results, conflicts = paper.load(tmp_path)
    assert sorted(quotes) == ["A", "B", "C"] and sorted(results) == ["C"] and conflicts == {"A", "B"}


def test_same_files_give_the_same_answer(tmp_path):
    quotes = {"A": tape("A", [0.4, 0.5, 0.55]), "B": tape("B", [0.4, 0.5, 0.55])}
    one = paper.replay(quotes, RESULT, paper.always("yes", 1), 0.07, 0.02)
    two = paper.replay(quotes, RESULT, paper.always("yes", 1), 0.07, 0.02)
    assert one == two
    text = paper.report(*one, 100)
    assert "won 1 of 2 (50.0%)" in text and "break even" in text and "$-17.48" in text


# ------------------------------------------------------------------ the frozen rule

F0 = dt.datetime(2026, 12, 22, 9, 0, tzinfo=feed.UTC)           # the first window that counts


def half(ticker, asks, k=0):
    """A window `k` quarter hours after the freeze; `asks` start 5 s before half time, so the
    second one is what the rule sees and the third is the fill."""
    return tape(ticker, asks, opened=F0 + dt.timedelta(seconds=900 * k), start=445)


def write(tmp_path, tapes, results, later=True):
    with open(tmp_path / "quotes-2026-12-22.jsonl", "w", encoding="utf-8") as fh:
        for rows in tapes:
            fh.writelines(json.dumps(r) + "\n" for r in rows)
        if later:                                   # one poll after every close, so all are over
            last = max(r["close"] for rows in tapes for r in rows)
            fh.write(json.dumps({"kind": "quote", "ticker": "LATER", "secs_left": 890, "secs_in": 10,
                                 "ts": feed.stamp(feed.parse_time(last) + dt.timedelta(seconds=10)),
                                 "open": last, "close": feed.stamp(feed.parse_time(last)
                                                                   + dt.timedelta(seconds=900)),
                                 "flags": []}) + "\n")
    with open(tmp_path / "settlements.jsonl", "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps({"ticker": t, "result": r, "flags": []}) + "\n"
                      for t, r in results.items())


def test_the_frozen_numbers_are_the_ones_written_down():
    """Changing any of these needs a dated amendment in research/btc15/preregistration.md."""
    assert frozen.FROZEN == {"rule": "favourite", "minute": 7.5, "contracts": 10, "fee_rate": 0.07,
                             "broker_fee": 0.01, "from": "2026-12-22T09:00:00Z", "checkpoint": 400}
    text = (Path(frozen.__file__).parents[2] / "research" / "btc15" / "preregistration.md").read_text(
        encoding="utf-8")
    for must in ("2026-12-22T09:00:00Z", "7 minutes 30 seconds", "10 contracts", "0.07", "400 trades",
                 "UNVERIFIED"):
        assert must in text, must


def test_favourite_buys_the_side_above_fifty_cents_and_looks_once():
    up = paper.favourite(7.5)(half("A", [0.60, 0.62])[:3])       # yes bid 0.61, ask 0.62
    down = paper.favourite(7.5)(half("A", [0.60, 0.30])[:3])
    assert (up, down) == ("yes", "no")
    tie = half("A", [0.50, 0.505, 0.70, 0.70])                   # bid 0.495 + ask 0.505: exactly even
    assert paper.favourite(7.5)(tie[:3]) is None
    assert paper.favourite(7.5)(tie[:4]) is None                 # 5 s later it is 70 cents: too late
    early = half("A", [0.70])
    assert paper.favourite(7.5)(early[:2]) is None               # 7:25, not yet half time
    one_sided = half("A", [0.60, 0.62])
    one_sided[2]["yes_bid"] = None
    assert paper.favourite(7.5)(one_sided[:3]) is None


def test_the_rule_and_both_no_skill_bets_are_scored_on_the_same_window(tmp_path):
    write(tmp_path, [half("A", [0.6, 0.62, 0.64, 0.64])], {"A": "yes"})
    (t,), c = frozen.evaluate(tmp_path)
    # 10 contracts of yes at 0.64: win 3.60, fee ceil(0.07 x 10 x 0.64 x 0.36 = 0.1613) 0.17 + 0.10
    assert (t["side"], t["price"], t["fee"], t["pnl"]) == ("yes", 0.64, 0.27, 3.33)
    # the no ask on that row is 1 - 0.63 = 0.37: lose 3.70 and the same fee
    assert (t["pnl_yes"], t["pnl_no"]) == (3.33, -3.97)
    assert c["traded"] == 1


def test_windows_before_the_freeze_and_windows_not_yet_over_are_not_counted(tmp_path):
    before = tape("OLD", [0.6, 0.62, 0.64, 0.64], opened=F0 - dt.timedelta(seconds=900), start=445)
    write(tmp_path, [before, half("A", [0.6, 0.62, 0.64, 0.64])], {"OLD": "yes", "A": "yes"}, later=False)
    trades, c = frozen.evaluate(tmp_path)                        # A's close has not been seen
    assert trades == [] and c["before_start"] == 1 and c["markets"] == 1
    write(tmp_path, [before, half("A", [0.6, 0.62, 0.64, 0.64])], {"OLD": "yes", "A": "yes"})
    trades, c = frozen.evaluate(tmp_path)
    assert [t["ticker"] for t in trades] == ["A"] and c["before_start"] == 1


def test_a_price_that_cannot_pay_is_not_traded_and_a_worse_fill_costs_more(tmp_path):
    write(tmp_path, [half("A", [0.9, 0.98, 0.99, 0.99]), half("B", [0.6, 0.62, 0.64, 0.66], 1)],
          {"A": "yes", "B": "yes"})
    trades, c = frozen.evaluate(tmp_path)                        # 0.99: win 0.10, fee 0.11
    assert [t["ticker"] for t in trades] == ["B"] and c["no_room"] == 1
    (slow,), _ = frozen.evaluate(tmp_path, delay_rows=2, slip=0.01)
    assert slow["price"] == 0.67 and slow["pnl"] < trades[0]["pnl"]


def test_the_scheduled_check_says_nothing_about_who_won(tmp_path):
    """The same quotes with every result flipped must print the same check, word for word."""
    tapes = [half(f"M{k}", [0.6, 0.62, 0.64, 0.64], k) for k in range(4)]
    write(tmp_path, tapes, {f"M{k}": "yes" for k in range(4)})
    won = frozen.blind_report(tmp_path)
    write(tmp_path, tapes, {f"M{k}": "no" for k in range(4)})
    lost = frozen.blind_report(tmp_path)
    assert won == lost and "traded: 4 of the 400" in won and "$" not in won
    assert "result not shown" in won
    shown = frozen.reveal_report(tmp_path)
    assert "EARLY LOOK" in shown and "FEES UNVERIFIED" in shown and "-$" in shown
    assert "NOT MET" in shown and "always up" in shown and "always down" in shown


def test_the_published_fees_are_shown_beside_the_frozen_result_and_do_not_replace_it(tmp_path):
    # Robinhood's own example: 100 contracts at $0.90, commission $0.45 with Gold, $0.90 without
    assert paper.order_fee(0.90, 100, 0.05, 0.0, 0.01) == 0.45
    assert paper.order_fee(0.90, 100, 0.10, 0.0, 0.01) == 0.90
    assert paper.order_fee(0.50, 100, 0.10, 0.01, 0.01) == 2.00      # capped at 1 cent, + 1 cent
    assert paper.order_fee(0.50, 100, 0.10, 0.01) == 3.50            # the same with no maximum
    write(tmp_path, [half("A", [0.6, 0.62, 0.64, 0.64])], {"A": "yes"})
    (t,), _ = frozen.evaluate(tmp_path)
    assert (t["fee"], t["pnl"]) == (0.27, 3.33)                      # the frozen fee, untouched
    (g,), _ = frozen.evaluate(tmp_path, fee_rate=0.05, broker_fee=0.01, fee_cap=0.01)
    assert (g["fee"], g["pnl"]) == (0.20, 3.40)                      # 0.1152 -> 0.12, cap 0.10, + 0.10
    text = frozen.reveal_report(tmp_path)
    assert text.index("the rule: $3.33") < text.index("ADDED AFTER THE FREEZE")
    assert "with Gold: $3.40" in text and "without Gold: $3.40" in text


def test_every_reveal_is_written_down_and_the_check_is_not(tmp_path, capsys):
    write(tmp_path, [half("A", [0.6, 0.62, 0.64, 0.64])], {"A": "yes"})
    frozen.main(["--data", str(tmp_path), "--no-start"])
    assert not (tmp_path / "reveals.jsonl").exists()
    frozen.main(["--data", str(tmp_path), "--reveal"])
    (row,) = rows(tmp_path / "reveals.jsonl")
    assert (row["trades"], row["early"]) == (1, True) and "EARLY LOOK" in row["text"]


def test_a_window_nobody_recorded_is_counted_as_never_seen(tmp_path):
    write(tmp_path, [half("A", [0.6, 0.62, 0.64, 0.64], 0), half("C", [0.6, 0.62, 0.64, 0.64], 2)],
          {"A": "yes", "C": "yes"})
    assert frozen.coverage(tmp_path)["expected"] == 3
    assert frozen.coverage(tmp_path)["never_seen"] == 1
    assert "1 never seen" in frozen.blind_report(tmp_path)


def test_the_range_is_repeatable_and_wider_when_days_move_together():
    pnl = [5.0, 5.0, 5.0, 5.0, -5.0, -5.0, -5.0, -5.0] * 10
    days = (["a"] * 4 + ["b"] * 4) * 10                          # a whole day wins or loses together
    lone, by_day = frozen.interval(pnl), frozen.interval(pnl, days)
    assert lone == frozen.interval(pnl)
    assert lone[0] < 0 < lone[1] and by_day[1] - by_day[0] > lone[1] - lone[0]
    assert frozen.interval([1.0]) is None


def test_only_one_recorder_can_hold_a_folder(tmp_path):
    first = R.hold_lock(tmp_path)
    assert first is not None and R.hold_lock(tmp_path) is None
    first.close()
    again = R.hold_lock(tmp_path)
    assert again is not None
    again.close()


# ------------------------------------------------------------------ what the package may not do

def test_no_order_code_no_lab_imports_no_request_that_sends_anything():
    here = Path(feed.__file__).parent
    for path in here.glob("*.py"):
        if path.name.endswith("_test.py"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            else:
                names = []
            for name in names:
                assert "live_lab" not in name and name not in ("requests", "httpx", "websocket"), path.name
            if isinstance(node, ast.Call):
                kw = {k.arg for k in node.keywords}
                assert not kw & {"data", "method", "json"}, f"{path.name}: a request that sends a body"
            if isinstance(node, ast.Attribute):
                assert node.attr not in ("post", "put", "delete", "patch"), path.name
