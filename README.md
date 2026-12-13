# MIRA AI V11 — Personal Real-Market Trading Copilot

## Included
- Binance Spot public real-market candles and order-book snapshot.
- Twelve Data optional feed for supported FX pairs, metals and selected stocks.
- Candlestick chart with EMA, Bollinger Bands, volume, RSI and last completed-candle CALL/PUT marker.
- Rule-based technical analysis plus Random Forest directional research model.
- Multi-timeframe, market scanner, historical spot-direction backtest and session paper journal.
- Clear distinction between model validation accuracy, model vote share and broker payout.
- Strict real-market-only policy: no OTC or synthetic quotes.

## Deployment
Upload `app.py`, `core.py`, `requirements.txt`, `README.md`, and `START_HERE_BANGLA.txt` to the repository root, commit, then reboot Streamlit.

## Limitations
This is a personal market-research assistant, not a broker or a licensed investment service. It does not execute orders or connect to Quotex. It does not provide OTC data. Binance uses REST polling, not a persistent WebSocket feed. Forex/Metals/Stocks require a Twelve Data API key and provider coverage. It is not a trained foundation model; it uses technical rules and a Random Forest model trained on downloaded candles. Its backtest is a simplified spot-direction simulation, not a payout-adjusted binary options backtest. No win rate or profit is guaranteed.

The code was syntax-checked and the ZIP contents verified. Live deployment, exchange access, provider quota, and Android browser voice behavior must be tested after deployment.
