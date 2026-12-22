"""BTC 15-minute up/down market: a recorder and a paper test. Nothing here can place an order.

The contract ("BTC price up in next 15 mins?") is listed on KalshiEX as series KXBTC15M and
offered to retail through brokers. Its quotes, target price and results are public and need
no login, so this package has no credentials, no account and no order code.

    python -m trade_analysis.btc15.recorder                 # record until Ctrl+C
    python -m trade_analysis.btc15.recorder --status        # what was recorded, what is missing
    python -m trade_analysis.btc15.paper --rule always_yes --minute 1 --fee-rate R --broker-fee F

SEPARATE FROM THE LAB. It imports nothing from `live_lab`, never touches the Theta Terminal and
refuses to write under `live_lab_data/`. Its data goes to `btc15_data/`, which git ignores.
"""
