"""Tab "Live system": what the paper lab is and how it runs, then its last two weeks and
where the money went.

Everything here is drawn from `lab_feed`, which reads the lab's public record at view time
and is cached for fifteen minutes, so the page follows each session's push without anyone
uploading anything. QQQ prices are context only, come from Yahoo through yfinance, and are
optional: if Yahoo does not answer, the page says so and still shows the lab's numbers.
"""
from __future__ import annotations

import datetime as dt

import altair as alt
import pandas as pd
import streamlit as st

import lab_feed as F

LONG, SHORT, NEUTRAL = "#257de0", "#f47230", "#7b8088"
SIDE_SCALE = alt.Scale(domain=["shorts", "longs"], range=[SHORT, LONG])
STATUS = {"COLLECTED": "full day", "PARTIAL": "partial", "INTERRUPTED": "cut short",
          "ABORTED": "did not run", None: ""}
SLOTS = 78                          # five-minute steps in a full session


def _is_session(d: dt.date) -> bool:
    try:
        from trade_analysis.trading_days import is_trading_day
        return bool(is_trading_day(d))
    except Exception:                                        # noqa: BLE001
        return d.weekday() < 5


@st.cache_data(ttl=900, show_spinner="Reading the lab's record…")
def _feed() -> dict:
    return F.load(is_session=_is_session)


@st.cache_data(ttl=900, show_spinner=False)
def _qqq(days: tuple) -> dict | None:
    """{"daily": {day: (prev close, open, close)}, "bars": [(slot, day, price)]} or None."""
    try:
        import yfinance as yf
        first, last = dt.date.fromisoformat(days[0]), dt.date.fromisoformat(days[-1])
        t = yf.Ticker("QQQ")
        d = t.history(start=first - dt.timedelta(days=10), end=last + dt.timedelta(days=1),
                      interval="1d", auto_adjust=False)
        if d.empty:
            return None
        d.index = [x.date().isoformat() for x in d.index]
        daily, prev = {}, None
        for day, row in d.iterrows():
            if day in days and prev is not None:
                daily[day] = (float(prev), float(row["Open"]), float(row["Close"]))
            prev = row["Close"]
        m = t.history(start=first, end=last + dt.timedelta(days=1), interval="5m", auto_adjust=False)
        bars = []
        if not m.empty:
            m = m.tz_convert("America/New_York")
            for ts, row in m.iterrows():
                day = ts.date().isoformat()
                mins = ts.hour * 60 + ts.minute
                if day in days and 570 <= mins < 960 and pd.notna(row["Close"]):
                    bars.append((days.index(day) * SLOTS + (mins - 570) // 5 + 1, day, float(row["Close"])))
        return {"daily": daily, "bars": bars}
    except Exception:                                        # noqa: BLE001
        return None


def _lab(day: str, long: bool = False) -> str:
    return dt.date.fromisoformat(day).strftime("%a %-d %b" if long else "%a %-d")


def _pct(v: float) -> str:
    return f"{'+' if v >= 0 else '−'}{abs(v):.1f}%"


def _day_chart(days: list[dict]):
    order = [_lab(d["day"], True) for d in days]
    bars = pd.DataFrame([{"day": _lab(d["day"], True), "side": side + "s", "net": d[side], "trades": d["n_" + side]}
                         for d in days if d["ran"] for side in ("short", "long")])
    net = pd.DataFrame([{"day": _lab(d["day"], True), "net": d["net"]} for d in days if d["ran"]])
    idle = pd.DataFrame([{"day": _lab(d["day"], True), "y": 0, "t": "did not run"} for d in days if not d["ran"]])
    x = alt.X("day:N", sort=order, title=None, axis=alt.Axis(labelAngle=0))
    layers = [
        alt.Chart(bars).mark_bar(cornerRadiusEnd=3).encode(
            x=x, xOffset=alt.XOffset("side:N", sort=["shorts", "longs"]),
            y=alt.Y("net:Q", title="net $ on paper", axis=alt.Axis(format="$,.0f")),
            color=alt.Color("side:N", scale=SIDE_SCALE, legend=alt.Legend(title=None, orient="top")),
            tooltip=["day", "side", alt.Tooltip("net:Q", format="+$,.0f"), "trades"]),
        alt.Chart(net).mark_tick(color=NEUTRAL, thickness=3, size=46).encode(
            x=x, y="net:Q", tooltip=["day", alt.Tooltip("net:Q", title="day's net", format="+$,.0f")]),
    ]
    if not idle.empty:
        layers.append(alt.Chart(idle).mark_text(color=NEUTRAL, dy=-8, fontSize=11).encode(x=x, y="y:Q", text="t:N"))
    return alt.layer(*layers).properties(height=300)


def _running_chart(feed: dict, arm: str, qqq: dict | None):
    run = pd.DataFrame(F.running(feed, arm))
    long = run.melt(id_vars=["slot", "day", "minute"], value_vars=["short", "long", "net"],
                    var_name="series", value_name="value")
    long["series"] = long["series"].map({"short": "shorts", "long": "longs", "net": "net"})
    long["when"] = long.apply(lambda r: f"{_lab(r['day'])} {int(r['minute']) // 60:02d}:{int(r['minute']) % 60:02d}", axis=1)
    starts = [i * SLOTS for i in range(len(feed["days"]))]
    expr = " : ".join(f"datum.value == {s} ? '{_lab(d)}'" for s, d in zip(starts, feed["days"])) + " : ''"
    x = alt.X("slot:Q", title=None, scale=alt.Scale(domain=[0, len(feed["days"]) * SLOTS], nice=False),
              axis=alt.Axis(values=starts, labelExpr=expr, labelAlign="left", grid=True, tickSize=4))
    pnl = alt.Chart(long).mark_line(interpolate="step-after", strokeWidth=2).encode(
        x=x, y=alt.Y("value:Q", title="banked $", axis=alt.Axis(format="$,.0f")),
        color=alt.Color("series:N", scale=alt.Scale(domain=["shorts", "longs", "net"], range=[SHORT, LONG, NEUTRAL]),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=["when", "series", alt.Tooltip("value:Q", format="+$,.0f")]).properties(height=260)
    if not qqq or not qqq["bars"]:
        return pnl
    px = pd.DataFrame(qqq["bars"], columns=["slot", "day", "price"])
    price = alt.Chart(px).mark_line(color=NEUTRAL, strokeWidth=1.5).encode(
        x=alt.X("slot:Q", title=None, scale=alt.Scale(domain=[0, len(feed["days"]) * SLOTS], nice=False),
                axis=alt.Axis(values=starts, labels=False, grid=True, ticks=False)),
        y=alt.Y("price:Q", title="QQQ", scale=alt.Scale(zero=False)), detail="day:N",
        tooltip=["day", alt.Tooltip("price:Q", format=",.2f")]).properties(height=130)
    return alt.vconcat(price, pnl, spacing=6).resolve_scale(x="shared", color="independent")


def _breakdown_chart(rows: list[dict], dim: str):
    parts = F.breakdown(rows, dim)
    order = [p["key"] for p in parts]
    df = pd.DataFrame([{"what": p["key"], "side": side + "s", "net": p[side], "trades": p["n_" + side]}
                       for p in parts for side in ("short", "long")])
    return alt.Chart(df).mark_bar().encode(
        y=alt.Y("what:N", sort=order, title=None, axis=alt.Axis(labelLimit=240, labelOverlap=False)),
        x=alt.X("net:Q", title="net $ on paper (left of zero lost money)", axis=alt.Axis(format="$,.0f")),
        color=alt.Color("side:N", scale=SIDE_SCALE, legend=alt.Legend(title=None, orient="top")),
        order=alt.Order("side:N", sort="descending"),
        tooltip=["what", "side", alt.Tooltip("net:Q", format="+$,.0f"), "trades"],
    ).properties(height=alt.Step(26))


# What the system does, in the order it does it. Every sentence describes code in the public
# repository (preflight.py, runner.py and shares_runner.py, store.py, autostart.py, catchup.py,
# stranded.py, the session ledger); checked against it 2026-12-20. Keep it that way.
HOW_IT_RUNS = [
    ("1 · Start", "A scheduled task starts the lab before the open. A pre-open check tests the data "
                  "feed, the option chain and the prior sessions' bars. If a check fails, the day is "
                  "not traded and the ledger records why."),
    ("2 · Decide", "Two runners, one for options and one for shares, read one-minute bars. Each "
                   "decision is written to disk before the trade is priced, so a price cannot shape "
                   "the record."),
    ("3 · Survive", "A supervisor restarts a runner that dies mid-session. After a network drop or a "
                    "sleeping laptop the runner catches up from recorded history with new entries "
                    "frozen. Positions left open are settled from history and flagged as "
                    "reconstructed."),
    ("4 · Record", "At the close the day is labelled full, partial or cut short. The trade files are "
                   "committed and pushed to a public GitHub repository."),
    ("5 · Show", "This page reads that push when you open it. Nothing is uploaded by hand, and a "
                 "day the lab did not run is shown as a gap."),
]


def render_system() -> None:
    """The top of the first tab: what the system is, a few counts read from its record at view
    time, and how a session runs. If the record cannot be read the description still shows and
    `render` below reports the error once."""
    st.markdown("#### A paper-trading system that runs every trading day")
    st.write("Fifteen intraday setups run unattended on QQQ and SPY same-day options and on 15 stocks "
             "and ETFs. It never places an order: every trade is a paper trade priced from live "
             "quotes, and it pays the spread both ways (buys at the ask, sells at the bid). The rules "
             "were written down before the test began, changes are dated amendments, and every trade "
             "row carries the hash of the rules that produced it.")
    try:
        r = F.record(_feed())
    except Exception:                                        # noqa: BLE001
        r = None
    if r:
        m = st.columns(4)

        def tile(col, label, value, note):
            col.metric(label, value)
            col.caption(note)

        tile(m[0], "Sessions traded", f"{r['sessions']:,}", f"since {_lab(r['first'], True)} {r['first'][:4]}")
        tile(m[1], "Paper trades recorded", f"{r['trades']:,}", "options counted at the main strike")
        if r["full"] + r["partial"] + r["cut_short"]:
            rest = [f"{r['partial']} partial", f"{r['cut_short']} cut short"]
            if r["unlabelled"]:
                rest.append(f"{r['unlabelled']} not labelled")
            tile(m[2], "Full days", f"{r['full']} of {r['sessions']}",
                 ", ".join(rest) + ": a network drop or a sleeping laptop")
        else:
            tile(m[2], "Full days", "n/a", "the session ledger could not be read just now")
        tile(m[3], "Last session", _lab(r["last"], True), STATUS.get(r["last_status"]) or "not labelled")

    st.markdown("##### How a session runs")
    for col, (title, text) in zip(st.columns(len(HOW_IT_RUNS)), HOW_IT_RUNS):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            st.write(text)
    st.caption("Over 1,400 automated tests run offline on any machine. Paper trading only: whether any "
               "setup has an edge is a separate question, judged under rules fixed in advance, and "
               "nothing on this page is that verdict.")
    st.divider()


def render() -> None:
    try:
        feed = _feed()
    except Exception as exc:                                 # noqa: BLE001
        st.error(f"The lab's record could not be read from GitHub just now ({exc}). "
                 "Nothing is shown rather than something stale. Reload in a minute.")
        return
    arm = {"Both arms": "both", "Options (main strike)": "options", "Shares": "shares"}[st.radio(
        "Arm", ["Both arms", "Options (main strike)", "Shares"], horizontal=True, key="tw_arm",
        label_visibility="collapsed")]
    rows, days = F.pick(feed["rows"], arm), F.by_day(feed, arm)
    s, ran = F.split(rows), [d for d in days if d["ran"]]
    qqq = _qqq(tuple(feed["days"]))

    st.markdown(F.md(f"#### The last two weeks: the lab {F.made_or_lost(s['net'])} on paper"))
    st.caption(f"{_lab(feed['days'][0], True)} to {_lab(feed['days'][-1], True)}, {len(ran)} sessions run of "
               f"{len(days)} trading days. Read from the lab's own trade files on GitHub, which it pushes after "
               f"every session; this page follows within about fifteen minutes. Record through {feed['as_of']}. "
               "Paper trades only. Nothing here places an order.")
    m = st.columns(4)
    def tile(col, label, value, note):
        col.metric(label, value)
        col.caption(note)

    tile(m[0], "Net", F.money(s["net"]), f"{s['n']:,} trades")
    tile(m[1], "Shorts", F.money(s["short"]), f"{s['n_short']:,} trades")
    tile(m[2], "Longs", F.money(s["long"]), f"{s['n_long']:,} trades")
    if qqq and feed["days"][0] in qqq["daily"] and feed["days"][-1] in qqq["daily"]:
        p0, p1 = qqq["daily"][feed["days"][0]][0], qqq["daily"][feed["days"][-1]][2]
        tile(m[3], "QQQ over the window", _pct(100 * (p1 / p0 - 1)), f"{p0:,.0f} to {p1:,.0f}, close to close")
    else:
        tile(m[3], "QQQ over the window", "n/a", "the price source did not answer")

    st.markdown("**Where the result sat**")
    st.markdown(F.md("\n".join(f"- {line}" for line in F.statements(feed, arm))))
    st.markdown(F.md(f"{F.biggest_piece(feed, arm)}"))
    b = F.before_window(feed, arm)
    if b:
        st.info(F.md(
            f"**Read it against the whole record.** In the {b['sessions']} sessions before this window "
            f"(since {b['first']}), shorts {F.made_or_lost(b['short'])} and longs {F.made_or_lost(b['long'])}. "
            "Ten sessions are too few to judge a setup or a side, and which side wins has followed which "
            "way the market went. These are descriptions of where the money sat, not findings. The forward "
            "test is frozen: nothing on this page changes what it trades."))

    st.markdown("##### Day by day: shorts against longs")
    st.caption("A short is a bet that a price falls (a put in the options arm, a short sale in the shares arm). "
               "The grey tick is the day's net.")
    st.altair_chart(_day_chart(days), use_container_width=True)

    st.markdown("##### Running total" + (" against QQQ" if qqq and qqq["bars"] else ""))
    st.caption("Profit and loss is banked at the minute each trade closes and added up across the window. "
               + ("Top: QQQ in five-minute steps." if qqq and qqq["bars"] else "QQQ prices were not available just now."))
    st.altair_chart(_running_chart(feed, arm, qqq), use_container_width=True)

    st.markdown("##### Where it went")
    dim = {"Setup": "setup", "How the trade closed": "exit", "Time opened": "time", "Symbol": "symbol"}[st.selectbox(
        "Break the result down by", ["Setup", "How the trade closed", "Time opened", "Symbol"], key="tw_dim")]
    st.altair_chart(_breakdown_chart(rows, dim), use_container_width=True)

    table = []
    for d in days:
        q = (qqq or {}).get("daily", {}).get(d["day"])
        table.append({"Day": _lab(d["day"], True), "Session": STATUS.get(d["status"], d["status"] or "") if d["ran"] or d["status"] else "did not run",
                      "Shorts": round(d["short"]) if d["ran"] else None, "Longs": round(d["long"]) if d["ran"] else None,
                      "Net": round(d["net"]) if d["ran"] else None, "Trades": d["n"] if d["ran"] else None,
                      "QQQ gap": _pct(100 * (q[1] / q[0] - 1)) if q else "", "QQQ open to close": _pct(100 * (q[2] / q[1] - 1)) if q else ""})
    with st.expander("The same numbers as a table"):
        st.dataframe(pd.DataFrame(table), hide_index=True, use_container_width=True)
    st.caption("Source: live_lab_data/trades.jsonl (main strike only) and live_lab_data/shares/trades.jsonl in the "
               "public repository. A session marked partial lost minutes to a network drop or a sleeping laptop; "
               "its trades are still counted.")
