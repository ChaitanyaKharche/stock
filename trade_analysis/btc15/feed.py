"""Public market data -> plain rows. Read-only: GET requests, no login, no order code.

WHICH ENDPOINT, AND WHY IT MATTERS (measured 2026-12-21):
  * the market LIST is cached for 15 seconds on the server side, and the single-market reply
    for 5. In ten seconds this market was seen to move 11 cents. A recorder built on the list
    writes tidy rows that are up to 15 seconds old and says nothing about it.
  * the ORDER BOOK reply is not cached. Prices come from there, and only from there.
So the list is used for what changes once a quarter hour (which market is open, its target
price, its result) and the order book for every price.

A row is never dropped for looking wrong. It is kept and FLAGGED, so a bad quote shows up in
the record as a bad quote and not as a hole.
"""
from __future__ import annotations

import datetime as dt
import json
import urllib.parse
import urllib.request
from email.utils import parsedate_to_datetime

BASE = "https://api.elections.kalshi.com/trade-api/v2"
SERIES = "KXBTC15M"
SPOT_URL = "https://api.exchange.coinbase.com/products/BTC-USD/ticker"
SPOT_SOURCE = "coinbase BTC-USD (a proxy; the contract settles on the CF Benchmarks index)"
UTC = dt.timezone.utc


def get_json(url: str, timeout: float = 8.0):
    """(body, headers with lower-case names). Raises on any network or decoding failure."""
    req = urllib.request.Request(url, headers={"Accept": "application/json",
                                               "User-Agent": "btc15-recorder"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read()), {k.lower(): v for k, v in resp.headers.items()}


def schedule_url(now: dt.datetime, ahead: int = 3600) -> str:
    """The open market and the next few. The changing time in the address also keeps the
    15-second cache from answering with an old list."""
    t = int(now.timestamp())
    return f"{BASE}/markets?" + urllib.parse.urlencode(
        {"series_ticker": SERIES, "min_close_ts": t, "max_close_ts": t + ahead, "limit": 20})


def market_url(ticker: str) -> str:
    return f"{BASE}/markets/{urllib.parse.quote(ticker)}"


def book_url(ticker: str) -> str:
    return f"{BASE}/markets/{urllib.parse.quote(ticker)}/orderbook?depth=3"


def parse_time(s) -> dt.datetime | None:
    try:
        t = dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=UTC)


def stamp(t: dt.datetime) -> str:
    return t.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def num(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v else None                                 # NaN is not a number here


def price(x) -> float | None:
    """A contract price in dollars, 0 to 1. Anything else is None, never a guess."""
    v = num(x)
    return v if v is not None and 0.0 <= v <= 1.0 else None


def skew_seconds(fetched: dt.datetime, headers: dict) -> float | None:
    """This machine's clock minus the server's, to the header's one-second resolution.
    Only a reply that did not come out of a cache can say: a cached one carries an old date."""
    if headers.get("age") is not None:
        return None
    try:
        return round((fetched - parsedate_to_datetime(headers.get("date"))).total_seconds(), 1)
    except (TypeError, ValueError):
        return None


def market_meta(m: dict) -> dict | None:
    """What is fixed for a market's quarter hour. None if it cannot be placed in time."""
    opened, closes = parse_time(m.get("open_time")), parse_time(m.get("close_time"))
    if not m.get("ticker") or opened is None or closes is None or closes <= opened:
        return None
    return {"ticker": m["ticker"], "open": opened, "close": closes,
            "target": num(m.get("floor_strike")), "status": m.get("status")}


def _best(levels):
    """Highest bid among the levels sent, with its size. The order they come in is not trusted."""
    best = None
    for lv in levels or []:
        try:
            p, size = price(lv[0]), num(lv[1])
        except (TypeError, IndexError):
            continue
        if p is not None and (best is None or p > best[0]):
            best = (p, size)
    return best or (None, None)


def quote_row(meta: dict, book: dict, fetched: dt.datetime, headers: dict | None = None) -> dict:
    """One market's best prices at `fetched`, in dollars per $1 contract.

    The book holds bids only, for "yes" and for "no". Buying yes means taking the best no
    bid, so the yes ask is 1 minus it, and the other way round.
    """
    headers = headers or {}
    yb, ybs = _best(book.get("yes_dollars"))
    nb, nbs = _best(book.get("no_dollars"))
    ya = None if nb is None else round(1.0 - nb, 4)
    na = None if yb is None else round(1.0 - yb, 4)
    flags = []
    if yb is None and nb is None:
        flags.append("no_book")                                  # nothing to trade against
    elif yb is None or nb is None:
        flags.append("one_sided")
    elif yb > ya:
        flags.append("crossed")
    if meta.get("target") is None:
        flags.append("no_target")
    if fetched >= meta["close"]:
        flags.append("closed")
    if fetched < meta["open"]:
        flags.append("not_open")
    if headers.get("age") is not None:
        flags.append("cached")                                   # an old answer: do not trade on it
    return {
        "kind": "quote", "ts": stamp(fetched), "ticker": meta["ticker"],
        "open": stamp(meta["open"]), "close": stamp(meta["close"]),
        "secs_in": round((fetched - meta["open"]).total_seconds(), 1),
        "secs_left": round((meta["close"] - fetched).total_seconds(), 1),
        "target": meta.get("target"),
        "yes_bid": yb, "yes_ask": ya, "no_bid": nb, "no_ask": na,
        "yes_ask_size": nbs, "no_ask_size": ybs, "flags": flags,
    }


def settlement_row(m: dict, fetched: dt.datetime) -> dict | None:
    """How a market ended, or None while it has no result yet."""
    result = m.get("result")
    if result not in ("yes", "no"):
        return None
    target, final = num(m.get("floor_strike")), num(m.get("expiration_value"))
    flags = []
    if target is None or final is None:
        flags.append("no_values")
    elif (final >= target) != (result == "yes"):                 # the contract: yes if at least
        flags.append("result_disagrees_with_values")
    return {"kind": "settlement", "ts": stamp(fetched), "ticker": m.get("ticker"),
            "open": m.get("open_time"), "close": m.get("close_time"), "target": target,
            "final": final, "result": result, "settled_at": m.get("settlement_ts"),
            "volume": num(m.get("volume_fp")), "flags": flags}


def spot_fields(body: dict | None) -> dict:
    """BTC spot from a public exchange. A proxy for reading the tape, not the settlement index."""
    body = body or {}
    return {"spot_bid": num(body.get("bid")), "spot_ask": num(body.get("ask")),
            "spot_time": body.get("time")}
