import streamlit as st
import pandas as pd
import numpy as np
import requests
import time
from streamlit_autorefresh import st_autorefresh
from datetime import datetime, timezone, timedelta
from urllib.parse import quote

st.set_page_config(page_title="MIRA AI V6", page_icon="🧠", layout="wide")

BINANCE = "https://data-api.binance.vision/api/v3/klines"
SYMBOLS = ["BTCUSDT","ETHUSDT","BNBUSDT","SOLUSDT","XRPUSDT","DOGEUSDT",
           "ADAUSDT","LINKUSDT","AVAXUSDT","TRXUSDT","LTCUSDT","DOTUSDT"]
INTERVALS = {"1 minute":"1m","2 minutes":"1m","5 minutes":"5m",
             "15 minutes":"15m","1 hour":"1h"}
SECONDS = {"1m":60,"5m":300,"15m":900,"1h":3600}

st.title("🧠 MIRA AI V6")
st.caption("Free-first • Real-market data • Explainable binary research signals")
st.warning("Research/demo only. No guaranteed profit. You place every trade manually. No broker login, OTC feed, or automatic orders.")

def get_candles(symbol, interval, limit=250):
    r = requests.get(BINANCE, params={"symbol":symbol, "interval":interval, "limit":limit}, timeout=12)
    r.raise_for_status()
    raw = r.json()
    if not isinstance(raw, list) or len(raw) < 60:
        raise ValueError("Not enough candle data returned.")
    df = pd.DataFrame(raw, columns=["open_time","open","high","low","close","volume",
        "close_time","quote_volume","trades","taker_base","taker_quote","ignore"])
    for c in ["open","high","low","close","volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    # Exclude the currently-forming candle.
    now = pd.Timestamp.now(tz="UTC")
    df = df[df["close_time"] < now].copy()
    return df.reset_index(drop=True)

def indicators(df):
    x = df.copy()
    close = x.close
    x["ema9"] = close.ewm(span=9, adjust=False).mean()
    x["ema21"] = close.ewm(span=21, adjust=False).mean()
    x["ema50"] = close.ewm(span=50, adjust=False).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    x["rsi"] = 100 - (100/(1+rs))
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    x["macd"] = ema12 - ema26
    x["macd_signal"] = x.macd.ewm(span=9, adjust=False).mean()
    tr = pd.concat([(x.high-x.low), (x.high-close.shift()).abs(),
                    (x.low-close.shift()).abs()], axis=1).max(axis=1)
    x["atr"] = tr.ewm(alpha=1/14, adjust=False).mean()
    up = x.high.diff()
    down = -x.low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    atr = tr.ewm(alpha=1/14, adjust=False).mean().replace(0, np.nan)
    pdi = 100 * plus_dm.ewm(alpha=1/14, adjust=False).mean() / atr
    mdi = 100 * minus_dm.ewm(alpha=1/14, adjust=False).mean() / atr
    dx = 100 * (pdi-mdi).abs() / (pdi+mdi).replace(0, np.nan)
    x["adx"] = dx.ewm(alpha=1/14, adjust=False).mean()
    x["pdi"], x["mdi"] = pdi, mdi
    return x

def score_signal(x):
    r = x.iloc[-1]
    bull = bear = 0
    reasons = []
    if r.ema9 > r.ema21 > r.ema50:
        bull += 2; reasons.append("EMA trend bullish")
    elif r.ema9 < r.ema21 < r.ema50:
        bear += 2; reasons.append("EMA trend bearish")
    if r.macd > r.macd_signal:
        bull += 1; reasons.append("MACD bullish")
    elif r.macd < r.macd_signal:
        bear += 1; reasons.append("MACD bearish")
    if r.pdi > r.mdi:
        bull += 1; reasons.append("+DI confirmation")
    elif r.mdi > r.pdi:
        bear += 1; reasons.append("-DI confirmation")
    if 50 < r.rsi < 68:
        bull += 1; reasons.append("RSI bullish zone")
    elif 32 < r.rsi < 50:
        bear += 1; reasons.append("RSI bearish zone")
    # Avoid chasing extreme RSI values.
    if r.rsi >= 75 or r.rsi <= 25:
        reasons.append("RSI extreme: caution")
    if r.adx < 18:
        reasons.append("Weak trend strength")
    side = "NO TRADE"
    if bull >= 4 and bull >= bear + 2 and r.adx >= 18 and 28 < r.rsi < 75:
        side = "CALL"
    elif bear >= 4 and bear >= bull + 2 and r.adx >= 18 and 25 < r.rsi < 72:
        side = "PUT"
    return side, bull, bear, reasons

def analyze(symbol, interval):
    df = indicators(get_candles(symbol, interval))
    row = df.iloc[-1]
    side, bull, bear, reasons = score_signal(df)
    atr = float(row.atr)
    price = float(row.close)
    # Reference levels for chart analysis only, not broker execution.
    if side == "CALL":
        entry = price
        stop = price - 1.2*atr
        target = price + 1.5*atr
    elif side == "PUT":
        entry = price
        stop = price + 1.2*atr
        target = price - 1.5*atr
    else:
        entry = stop = target = None
    return df, {"symbol":symbol, "price":price, "rsi":float(row.rsi),
                "adx":float(row.adx), "atr":atr, "side":side,
                "bull":bull, "bear":bear, "reasons":reasons,
                "candle":row.close_time, "entry":entry, "stop":stop, "target":target}

def fmt(v):
    return "—" if v is None else f"{v:,.6f}"

with st.sidebar:
    st.header("Market Controls")
    market_family = st.selectbox("Market family", ["Crypto (Binance real-market spot data)", "Forex / Gold / Silver (API key required)"])
    if market_family.startswith("Crypto"):
        symbol = st.selectbox("Market", SYMBOLS)
        watch = st.multiselect("Scanner watchlist", SYMBOLS, default=["BTCUSDT","ETHUSDT","BNBUSDT","SOLUSDT"])
    else:
        st.info("Forex/Gold/Silver feed is not activated in this free-first build. A supported data provider and API key are required; do not substitute synthetic OTC prices.")
        symbol = st.selectbox("Market", ["EUR/USD","GBP/USD","USD/JPY","XAU/USD","XAG/USD"])
        watch = [symbol]
    timeframe_label = st.selectbox("Timeframe", list(INTERVALS.keys()), index=2)
    interval = INTERVALS[timeframe_label]
    auto = st.toggle("Auto refresh", value=False)
    refresh = st.select_slider("Refresh interval (seconds)", options=[30,60,120], value=60)
    run_scan = st.button("Scan watchlist now", type="primary")

if auto:
    st_autorefresh(interval=refresh * 1000, key="mira_auto_refresh")
    st.caption(f"Auto refresh enabled: every {refresh} seconds.")

try:
    df, a = analyze(symbol, interval)
    st.subheader("Live Market Analysis")
    st.caption(f"{a['symbol']} • {timeframe_label} • Last completed candle {a['candle']} UTC • Binance spot market")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Price", fmt(a["price"]))
    c2.metric("RSI", f"{a['rsi']:.1f}")
    c3.metric("ADX", f"{a['adx']:.1f}")
    c4.metric("ATR", fmt(a["atr"]))
    if a["side"] == "CALL":
        st.success("CALL candidate — verify broker quote and candle timing before any decision.")
    elif a["side"] == "PUT":
        st.error("PUT candidate — verify broker quote and candle timing before any decision.")
    else:
        st.info("NO TRADE — wait for stronger confirmation.")
    st.subheader("🎯 Entry Intelligence")
    st.write(f"**Signal:** {a['side']}  |  **Bull points:** {a['bull']}  |  **Bear points:** {a['bear']}")
    c1,c2,c3 = st.columns(3)
    c1.metric("Entry reference", fmt(a["entry"]))
    c2.metric("Stop reference", fmt(a["stop"]))
    c3.metric("Target reference", fmt(a["target"]))
    st.caption("These are chart-analysis reference levels, not binary broker execution prices or guaranteed entry points.")
    st.write("**Why:** " + (" • ".join(a["reasons"]) if a["reasons"] else "No confirming factors."))
    st.subheader("⏱️ Candle Timing")
    now = datetime.now(timezone.utc)
    period = SECONDS.get(interval, 300)
    next_epoch = (int(now.timestamp()) // period + 1) * period
    remaining = max(0, next_epoch-int(now.timestamp()))
    st.metric("Seconds until next candle", f"{remaining} sec")
    st.caption("Countdown is for the next Binance candle boundary only. It is NOT an instruction to enter within that many seconds; wait for a new completed candle and fresh confirmation.")
    st.subheader("📈 Price Chart")
    st.line_chart(df.set_index("close_time")["close"].tail(100))
    tv_symbol = symbol.replace("/", "")
    st.markdown(f"[Open {symbol} on TradingView](https://www.tradingview.com/chart/?symbol=BINANCE%3A{quote(tv_symbol)})")
    st.subheader("🔊 বাংলা Voice Assistant")
    voice_text = f"{symbol} মার্কেটে {a['side']}। RSI {a['rsi']:.1f}, ADX {a['adx']:.1f}। " + ("অপেক্ষা করুন, নিশ্চিতকরণ নেই।" if a["side"]=="NO TRADE" else "এটি একটি সম্ভাব্য সিগন্যাল, ব্রোকারের দাম যাচাই করুন।")
    st.code(voice_text)
    safe_voice = voice_text.replace("\\","\\\\").replace("'","\\'")
    st.components.v1.html(f"""
    <button onclick="speakMira()">🔊 বাংলা ভয়েস শুনুন</button>
    <script>
    function speakMira() {{
      if (!('speechSynthesis' in window)) {{ alert('এই ব্রাউজারে voice support নেই'); return; }}
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance('{safe_voice}');
      u.lang = 'bn-BD'; u.rate = 0.92;
      window.speechSynthesis.speak(u);
    }}
    </script>
    """, height=55)
except Exception as e:
    st.error(f"Market data could not be loaded: {e}")
    st.info("Check internet connection, Binance API availability, and selected symbol. No signal is generated when data fails.")

st.divider()
st.subheader("🌐 Market Scanner")
st.caption("Scans the selected Binance spot watchlist using the selected timeframe. Provider limits and network errors may affect results.")
if run_scan or (auto and watch):
    rows=[]
    progress=st.progress(0)
    for i,s in enumerate(watch):
        try:
            _, z = analyze(s, interval)
            rows.append({"Market":s,"Signal":z["side"],"Price":z["price"],"RSI":round(z["rsi"],1),
                         "ADX":round(z["adx"],1),"Bull":z["bull"],"Bear":z["bear"],
                         "Last completed candle":str(z["candle"])})
        except Exception as ex:
            rows.append({"Market":s,"Signal":"DATA ERROR","Price":None,"RSI":None,"ADX":None,
                         "Bull":None,"Bear":None,"Last completed candle":str(ex)[:100]})
        progress.progress((i+1)/max(1,len(watch)))
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
else:
    st.info("Choose markets in Scanner watchlist, then press 'Scan watchlist now'.")

st.divider()
st.subheader("🧭 Multi-timeframe confirmation")
st.caption("Select a market above and compare completed 1m, 5m, 15m and 1h candles. This is a rule-based comparison, not a trained ML forecast.")
if st.button("Check multi-timeframe alignment"):
    results=[]
    for label, iv in [("1m","1m"),("5m","5m"),("15m","15m"),("1h","1h")]:
        try:
            _, z=analyze(symbol,iv)
            results.append({"Timeframe":label,"Signal":z["side"],"RSI":round(z["rsi"],1),"ADX":round(z["adx"],1)})
        except Exception as ex:
            results.append({"Timeframe":label,"Signal":"DATA ERROR","Details":str(ex)[:80]})
    st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)

st.divider()
st.subheader("🧪 Paper trading journal")
with st.form("paper_journal"):
    j1,j2,j3,j4=st.columns(4)
    direction=j1.selectbox("Direction",["CALL","PUT"])
    stake=j2.number_input("Virtual stake ($)",min_value=0.0,value=1.0,step=1.0)
    payout=j3.number_input("Assumed payout %",min_value=0.0,max_value=100.0,value=80.0,step=1.0)
    result=j4.selectbox("Manual result",["Pending","Win","Loss"])
    submitted=st.form_submit_button("Add paper record")
if "journal" not in st.session_state: st.session_state.journal=[]
if submitted:
    st.session_state.journal.append({"Time UTC":datetime.now(timezone.utc).isoformat(),
        "Market":symbol,"Direction":direction,"Virtual stake":stake,"Payout %":payout,"Result":result})
if st.session_state.journal:
    jdf=pd.DataFrame(st.session_state.journal)
    st.dataframe(jdf,use_container_width=True,hide_index=True)
    st.download_button("Download journal CSV",jdf.to_csv(index=False).encode("utf-8"),"mira_paper_journal.csv","text/csv")

st.divider()
st.subheader("⚠️ বাস্তব সীমাবদ্ধতা ও নিরাপত্তা")
st.markdown("""
- এই সংস্করণে Crypto-এর জন্য Binance public spot candles ব্যবহৃত হয়; এটি tick-by-tick feed নয়।
- Forex/Gold/Silver data এই build-এ সক্রিয় নয়; আলাদা provider/API key ও plan লাগবে।
- Quotex বা অন্য broker-এর নিজস্ব quote, payout, spread ও expiry settlement আলাদা হতে পারে।
- OTC feed নেই; OTC-কে real market data হিসেবে দেখানো হয় না।
- Signal engine explainable rule-based; এটি trained machine-learning model নয়।
- Countdown কেবল candle boundary দেখায়, binary entry-এর নিশ্চয়তা দেয় না।
- Historical backtest ছাড়া কোনো win-rate/accuracy দাবি করা হয় না। প্রথমে demo/paper trading-এ যাচাই করুন।
- কোনো broker password, OTP, cookie বা recovery code দেবেন না।
""")
st.caption("MIRA AI V6 • Free-first • Demo-first • Manual execution only")
