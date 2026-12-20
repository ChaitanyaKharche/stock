"""The Space's "Last two weeks" tab reads the lab's public record. These check its arithmetic.

The module under test lives in huggingface_space/lab_feed.py and is loaded by path: the
Space shares no imports with the lab, and this test keeps it that way. Nothing here touches
the network; the download is a function handed in.
"""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "huggingface_space" / "lab_feed.py"
_spec = importlib.util.spec_from_file_location("space_lab_feed", SRC)
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)

HOLIDAY = dt.date(2026, 11, 26)


def _session(d):
    return d.weekday() < 5 and d != HOLIDAY


def _opt(day, hh, mm, out_mm, pnl, direction="long", arm="ATM", why="target", setup="ORB_5min", sym="QQQ"):
    return {"arm": arm, "setup_id": setup, "symbol": sym, "direction": direction, "pnl_net": pnl,
            "entry_ts": f"{day}T{hh:02d}:{mm:02d}:05", "exit_ts": f"{day}T{hh:02d}:{out_mm:02d}:00", "exit_reason": why}


def _sh(day, hh, mm, out_mm, pnl, direction="short", why="stop", setup="Crabel_Stretch", sym="NVDA"):
    return {"setup_id": setup, "symbol": sym, "direction": direction, "pnl_net": pnl,
            "entry_ts": f"{day}T{hh:02d}:{mm:02d}:05", "exit_ts": f"{day}T{hh:02d}:{out_mm:02d}:00", "exit_reason": why}


OPTIONS = [
    _opt("2026-11-20", 9, 40, 55, 300.0, "short"),                    # before the window
    _opt("2026-11-24", 9, 45, 58, 120.0),
    _opt("2026-11-24", 9, 45, 58, 999.0, arm="ATM+1"),               # not the main strike
    _opt("2026-11-25", 10, 30, 50, -80.0, "short", why="stop_after_close_mark"),
    _opt("2026-11-30", 11, 0, 20, 40.0, why="trail_imb"),
]
SHARES = [
    _sh("2026-11-24", 9, 35, 50, -60.0),
    _sh("2026-11-25", 13, 0, 30, 25.5, "long", why="eod"),
    _sh("2026-11-30", 9, 31, 44, -10.0),
    {"setup_id": "x", "symbol": "SPY", "direction": "long", "entry_ts": "2026-11-30T10:00:00"},   # still open: no exit
]
LEDGER = [{"date": "2026-11-27", "outcome": "ABORTED"}, {"date": "2026-11-30", "outcome": "OPENED"},
          {"date": "2026-11-30", "outcome": "PARTIAL"}, {"date": "2026-11-25", "outcome": "COLLECTED"}]


def _get(files, status=200):
    def get(url):
        for name, rows in files.items():
            if url.endswith("/" + name):
                body = "".join(json.dumps(r) + "\n" for r in rows).encode() + b'{"torn": '
                return status, body
        return 404, b""
    return get


FILES = {"live_lab_data/trades.jsonl": OPTIONS, "shares/trades.jsonl": SHARES, "session_ledger.jsonl": LEDGER}


@pytest.fixture
def feed():
    return F.load(n_sessions=4, get=_get(FILES), is_session=_session, base="https://x/live_lab_data/")


def test_the_window_is_trading_days_and_a_day_with_no_trades_stays_in_it(feed):
    # Thanksgiving is not a session; the 27th is, the lab did not trade it, and it is shown
    assert feed["days"] == ["2026-11-24", "2026-11-25", "2026-11-27", "2026-11-30"]
    assert feed["as_of"] == "2026-11-30"
    days = F.by_day(feed)
    assert [d["ran"] for d in days] == [True, True, False, True]
    assert [d["status"] for d in days] == [None, "COLLECTED", "ABORTED", "PARTIAL"]


def test_options_count_the_main_strike_only_and_unfinished_rows_are_left_out(feed):
    pnls = sorted(r["pnl"] for r in feed["rows"])
    assert pnls == [-80.0, -60.0, -10.0, 25.5, 40.0, 120.0], "the ATM+1 row or the open row got in"
    assert {r["why"] for r in feed["rows"]} == {"target", "stop", "trail", "eod"}


def test_every_split_adds_back_to_the_same_total(feed):
    total = sum(r["pnl"] for r in feed["rows"])
    s = F.split(feed["rows"])
    assert s["net"] == pytest.approx(total) == pytest.approx(35.5)
    assert (s["short"], s["long"], s["n_short"], s["n_long"]) == (pytest.approx(-150.0), pytest.approx(185.5), 3, 3)
    assert sum(d["net"] for d in F.by_day(feed)) == pytest.approx(total)
    for dim in ("setup", "symbol", "exit", "time"):
        assert sum(p["net"] for p in F.breakdown(feed["rows"], dim)) == pytest.approx(total), dim
    assert F.running(feed)[-1]["net"] == pytest.approx(total)
    assert sum(F.split(F.pick(feed["rows"], a))["net"] for a in ("options", "shares")) == pytest.approx(total)


def test_the_running_total_banks_each_trade_at_its_exit_and_carries_across_days(feed):
    run = F.running(feed)
    assert len(run) == 4 * 78 and [r["slot"] for r in run[:2]] == [1, 2]
    at = lambda day, minute: next(r for r in run if r["day"] == day and r["minute"] == minute)   # noqa: E731
    assert at("2026-11-24", 590)["net"] == 0.0                 # 09:50: nothing has closed yet
    assert at("2026-11-24", 595)["net"] == pytest.approx(-60.0)   # the 09:50 exit lands in 09:50-09:55
    assert at("2026-11-24", 600)["net"] == pytest.approx(60.0)    # and the 09:58 exit in the next slot
    assert at("2026-11-27", 700)["net"] == pytest.approx(5.5)     # carried flat through the day not run
    assert at("2026-11-30", 960)["short"] == pytest.approx(-150.0)


def test_the_sentences_carry_the_numbers_and_name_the_hole(feed):
    text = " ".join(F.statements(feed))
    assert "Shorts (bets that a price falls) lost $150 on 3 trades" in text
    assert "Longs made $186 on 3 trades" in text
    assert "opened before 10:00 made $50 (3 trades)" in text and "later lost $14 (3)" in text
    assert "Not run.** Fri 27 Nov" in text
    assert F.biggest_piece(feed) == "The largest single piece is longs opened before 10:00: +$120."
    assert F.statements({**feed, "rows": []}) == ["No trades in this window."]


def test_the_context_is_everything_before_the_window_and_nothing_in_it(feed):
    b = F.before_window(feed)
    assert (b["short"], b["long"], b["sessions"], b["first"]) == (300.0, 0.0, 1, "2026-11-20")
    assert F.before_window(feed, "shares") is None


def test_a_failed_download_is_an_error_not_an_empty_chart():
    with pytest.raises(F.FeedError):
        F.load(get=_get(FILES, status=503), is_session=_session, base="https://x/live_lab_data/")
    with pytest.raises(F.FeedError):
        F.load(get=_get({"live_lab_data/trades.jsonl": [], "shares/trades.jsonl": []}), is_session=_session,
               base="https://x/live_lab_data/")
    # the ledger is only labels: losing it must not lose the page
    no_ledger = {k: v for k, v in FILES.items() if "ledger" not in k}
    assert F.load(n_sessions=4, get=_get(no_ledger), is_session=_session, base="https://x/live_lab_data/")["status"] == {}


def test_the_space_module_shares_no_code_with_the_lab_and_no_streamlit():
    src = SRC.read_text(encoding="utf-8")
    code = src.split('"""', 2)[2]
    assert "live_lab" not in code.replace("live_lab_data", "") and "import streamlit" not in code
    assert "from trade_analysis" not in code and "import trade_analysis" not in code


# ------------------------------------------------------------------ the few-files upload

_up = importlib.util.spec_from_file_location(
    "space_upload", SRC.parent / "tools" / "upload_space.py")
U = importlib.util.module_from_spec(_up)
_up.loader.exec_module(U)


def test_a_few_files_upload_takes_app_files_and_refuses_what_the_gate_guards(tmp_path):
    for rel in ("streamlit_app.py", "lab_feed.py", "trade_analysis/trading_days.py", "local_data/x.json",
                "lab_feed_test.py", ".env"):
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("x", encoding="utf-8")
    ok = U.pick_only(["streamlit_app.py", "./lab_feed.py"], here=tmp_path)
    assert [p.name for p in ok] == ["streamlit_app.py", "lab_feed.py"]
    for bad, why in (("trade_analysis/trading_days.py", "shared copy"), ("local_data/x.json", "shared copy"),
                     ("lab_feed_test.py", "never-upload"), (".env", "never-upload"),
                     ("missing.py", "no such file"), ("../outside.py", "outside")):
        with pytest.raises(ValueError, match=why):
            U.pick_only([bad], here=tmp_path)


class _FakeHub:
    """Stands in for huggingface_hub: records what an upload would have sent."""

    def __init__(self, valid: bool):
        self.valid, self.commits, self.tokens = valid, [], []
        hub = self

        class HfApi:
            def __init__(self, token=None):
                hub.tokens.append(token)

            def whoami(self):
                if not hub.valid:
                    err = RuntimeError("401 Client Error")
                    err.response = type("R", (), {"status_code": 401})()
                    raise err
                return {"name": "someone"}

            def create_commit(self, **kw):
                hub.commits.append([op.path_in_repo for op in kw["operations"]])

        class CommitOperationAdd:
            def __init__(self, path_in_repo, path_or_fileobj):
                self.path_in_repo = path_in_repo

        self.HfApi, self.CommitOperationAdd = HfApi, CommitOperationAdd


def test_a_dead_token_is_refused_in_words_before_anything_is_sent(monkeypatch, capsys):
    """2026-12-07: the laptop's token had been dead since October and the upload ended in a
    traceback that blamed the repository."""
    import sys
    hub = _FakeHub(valid=False)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setenv("HF_TOKEN", "hf_dead\n")
    assert U.main(["--only", "README.md", "--push"]) == 2
    out = capsys.readouterr().out
    assert "did not accept HF_TOKEN (HTTP 401)" in out and "Nothing was uploaded" in out
    assert hub.commits == [] and hub.tokens == ["hf_dead"], "sent something, or kept the stray newline"
    monkeypatch.delenv("HF_TOKEN")
    assert U.main(["--only", "README.md", "--push"]) == 2
    assert "HF_TOKEN is not set" in capsys.readouterr().out


def test_a_good_token_sends_exactly_the_named_files(monkeypatch, capsys):
    import sys
    hub = _FakeHub(valid=True)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setenv("HF_TOKEN", "hf_ok")
    assert U.main(["--only", "lab_feed.py", "two_weeks_tab.py", "--push"]) == 0
    assert hub.commits == [["lab_feed.py", "two_weeks_tab.py"]]
    assert "token accepted; it belongs to someone" in capsys.readouterr().out


# ---- dollar amounts in page text ---------------------------------------------------------------
# Streamlit reads a pair of dollar signs in markdown as maths and garbles the words between them.
# Seen on the live Space 2026-12-17: "made $14,314 on 1,205 trades, 50% winners; longs lost
# $23,845" came out as italic run-together letters.

def test_md_escapes_every_dollar_sign_once():
    assert F.md("made $14,314 and lost $23,845") == "made \\$14,314 and lost \\$23,845"
    assert F.md(F.md("lost $5")) == "lost \\$5"            # safe to apply twice
    assert F.md("no money here") == "no money here"


def test_every_page_sentence_that_can_carry_money_is_escaped():
    import ast
    tab = SRC.with_name("two_weeks_tab.py")
    tree = ast.parse(tab.read_text(encoding="utf-8"))
    money_makers = {"money", "plain", "made_or_lost", "statements", "biggest_piece"}
    unescaped = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"markdown", "info", "caption", "write", "warning", "success", "error"}):
            continue
        for arg in node.args:
            carries = any(isinstance(n, ast.Attribute) and n.attr in money_makers for n in ast.walk(arg)) or any(
                isinstance(n, ast.Constant) and isinstance(n.value, str) and "$" in n.value for n in ast.walk(arg))
            wrapped = isinstance(arg, ast.Call) and isinstance(arg.func, ast.Attribute) and arg.func.attr == "md"
            if carries and not wrapped:
                unescaped.append(node.lineno)
    assert not unescaped, f"two_weeks_tab.py lines {unescaped} put a dollar amount into markdown without F.md()"


# ---- the whole record, for the "Live system" tab ------------------------------------------------

def test_the_record_summary_counts_sessions_and_takes_labels_from_the_ledger(feed):
    r = F.record(feed)
    assert (r["sessions"], r["trades"], r["first"], r["last"]) == (4, 7, "2026-11-20", "2026-11-30")
    # 11-25 COLLECTED; 11-30 OPENED then PARTIAL, the later state wins; 11-20 and 11-24 have no row
    assert (r["full"], r["partial"], r["cut_short"], r["unlabelled"]) == (1, 1, 0, 2)
    assert r["last_status"] == "PARTIAL"
    assert r["not_traded"] == ["2026-11-27"]            # a session the pre-open check refused


def test_without_the_ledger_the_record_still_counts_and_claims_no_labels():
    no_ledger = {k: v for k, v in FILES.items() if "ledger" not in k}
    r = F.record(F.load(n_sessions=4, get=_get(no_ledger), is_session=_session, base="https://x/live_lab_data/"))
    assert (r["sessions"], r["trades"]) == (4, 7)
    assert (r["full"], r["partial"], r["cut_short"], r["unlabelled"], r["last_status"]) == (0, 0, 0, 4, None)


# ---- the page's layout ---------------------------------------------------------------------------
# 2026-12-20, owner's call: lead with the live system, then the model demo and the bug gallery,
# the research last in one tab, and no "Live forward test" snapshot (it stopped at 2026-09-24).

APP = SRC.with_name("streamlit_app.py")
TABS = ["Live system", "Signal analyzer (demo)", "Silent-bug gallery", "Research"]
GONE = ["Live forward test", "What I found", "Fill-price explorer* tab", "Last two weeks* tab"]


def _app_tree():
    import ast
    return ast, ast.parse(APP.read_text(encoding="utf-8"))


def test_the_tabs_are_the_four_agreed_ones_in_order_and_each_shows_the_right_thing():
    ast, tree = _app_tree()
    labels = [[e.value for e in n.value.args[0].elts] for n in ast.walk(tree)
              if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
              and getattr(n.value.func, "attr", "") == "tabs"]
    assert labels == [TABS]
    shown = {}
    for n in tree.body:
        if isinstance(n, ast.With) and isinstance(n.items[0].context_expr, ast.Subscript):
            i = n.items[0].context_expr.slice.value
            shown[i] = [c.func.attr if isinstance(c.func, ast.Attribute) else c.func.id
                        for c in ast.walk(n) if isinstance(c, ast.Call)]
    assert shown == {0: ["render_system", "render"], 1: ["render_analyzer"], 2: ["render_bugs"],
                     3: ["render_found", "divider", "render_fill"]}


def test_no_sentence_on_the_page_points_at_a_tab_that_is_gone():
    import ast
    stale = []
    for path in (APP, SRC.with_name("two_weeks_tab.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docs = {id(n.body[0].value) for n in ast.walk(tree)
                if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body
                and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs:
                stale += [(path.name, n.lineno, g) for g in GONE if g in n.value]
    assert not stale, f"text still names a tab that no longer exists: {stale}"


# ---- options the page library has announced it will remove ---------------------------------------
# The Space's requirements leave `streamlit` unpinned, so every rebuild installs the newest one.
# 2026-12-20: its log printed "use_container_width will be removed after 2025-12-31" thirteen
# times. The day a release drops the option, every chart and table on the public page raises.

def test_the_page_uses_no_option_streamlit_has_said_it_will_remove():
    import re
    gone_soon = {"use_container_width": "width='stretch'"}
    hits = []
    for path in (APP, SRC.with_name("two_weeks_tab.py")):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#", 1)[0]
            hits += [f"{path.name}:{n} {old} -> {new}" for old, new in gone_soon.items()
                     if re.search(rf"\b{old}\s*=", code)]
    assert not hits, "deprecated options still in use:\n  " + "\n  ".join(hits)


# ---- the flicker inside the Space page -----------------------------------------------------------
# The Space page resizes the app's frame to fit its content. Measured on the live page
# 2026-12-20: at one window width (2784 px, real scrollbars) the content came out taller than
# the frame, a scrollbar appeared, the page got 10 px narrower, the text re-wrapped 25 px taller,
# the frame grew, the scrollbar went, and round again: 19 flips in 7 seconds. With room for the
# scrollbar always kept, the width cannot change: 0 flips at every width tried.

def test_the_page_always_keeps_room_for_its_scrollbar():
    import re
    css = APP.read_text(encoding="utf-8").split("<style>", 1)[1].split("</style>", 1)[0]
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)                  # a rule, not a comment about one
    assert re.search(r"\[data-testid='stMain'\]\s*\{[^}]*scrollbar-gutter:\s*stable", css), \
        "streamlit_app.py no longer reserves the scrollbar's space; the Space page flickers without it"
