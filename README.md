# MIRA AI V10 — Audited Market Intelligence

A Streamlit research dashboard using real public market data, explainable technical rules, a locally trained Random Forest direction classifier, multi-timeframe analysis, order-book snapshot, candlestick charts, scanner, directional backtest and paper journal.

## Files
- `app.py` — Streamlit user interface
- `core.py` — market data, indicators, ML, structure and backtest logic
- `requirements.txt` — dependencies
- `START_HERE_BANGLA.txt` — Android deployment steps

## Real data
- Crypto: Binance public Spot REST API, using `data-api.binance.vision` and `api.binance.com` fallback.
- Forex/Metals: optional Twelve Data API key, subject to provider plan, symbol coverage and quotas.

## Important limits
- REST polling, not a persistent WebSocket stream.
- No Quotex OTC/broker feed or order execution.
- No binary-options payout-adjusted expiry backtest.
- ML is a Random Forest trained on recent downloaded candle history, not a guaranteed or proprietary superintelligence.
- Vote shares are not calibrated probabilities; holdout accuracy is not future trading win rate.
- Journal is session-based; export CSV.

## Validation performed
Python syntax/AST checks and synthetic-data tests of indicators, rule signal, ML pipeline and backtest are run during packaging. Actual Streamlit Cloud deployment, external API reachability, provider quotas and Android browser speech behavior must be verified in the user's deployment.
