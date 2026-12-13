import streamlit as st
import pandas as pd
import numpy as np
import time, json
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from core import (fetch_binance_klines, fetch_orderbook, fetch_twelvedata, add_indicators,
                  make_features, rule_signal, train_ml_direction, support_resistance,
                  market_structure, backtest_directional, candle_seconds, MarketDataError)

st.set_page_config(page_title="MIRA AI V11 | Personal Trading Copilot",page_icon="🧠",layout="wide",initial_sidebar_state="expanded")
st.markdown("""
<style>
.stApp{background:radial-gradient(ellipse at 15% 0%,#1b2c48 0%,#0a101d 48%,#070b12 100%);color:#eaf1ff}
[data-testid="stSidebar"]{background:#0a1322;border-right:1px solid #263957}
.block-container{padding-top:1rem;max-width:1680px}
.hero{padding:24px 28px;border:1px solid #2a4264;border-radius:20px;background:linear-gradient(115deg,#152a49,#0c1728);margin-bottom:16px}
.kicker{color:#6bd8ff;font-size:11px;letter-spacing:2.5px;font-weight:900}.hero h1{font-size:35px;font-weight:900;margin:4px 0;color:#f3f7ff}.hero p{color:#9db2d2;margin:0}
.panel{background:#101c2e;border:1px solid #293e5d;border-radius:15px;padding:16px 18px;margin-bottom:10px}
.good{background:linear-gradient(120deg,#103d35,#10251f);border:1px solid #268969;border-radius:16px;padding:17px}
.bad{background:linear-gradient(120deg,#451f2c,#25151e);border:1px solid #a94a61;border-radius:16px;padding:17px}
.wait{background:linear-gradient(120deg,#3c321b,#221d13);border:1px solid #8d7435;border-radius:16px;padding:17px}
.muted{color:#92a7c6;font-size:12px}
div[data-testid="stMetric"]{background:#101c2e;border:1px solid #293e5d;padding:12px 14px;border-radius:13px}
</style>
<div class="hero"><div class="kicker">LIVE MARKET DATA · PERSONAL MARKET INTELLIGENCE · V11</div><h1>🧠 MIRA AI <span style="color:#66d7ff">PERSONAL COPILOT</span></h1><p>Real markets only · Chart-native entry markers · ML-assisted research · Multi-timeframe confirmation · Personal risk lab</p></div>
""",unsafe_allow_html=True)

CRYPTO=["BTCUSDT","ETHUSDT","BNBUSDT","SOLUSDT","XRPUSDT","DOGEUSDT","ADAUSDT","TRXUSDT","LINKUSDT","AVAXUSDT","LTCUSDT","DOTUSDT","BCHUSDT","ATOMUSDT","NEARUSDT","ETCUSDT","FILUSDT","APTUSDT","ARBUSDT","OPUSDT","SUIUSDT","TONUSDT"]
FX_METALS={
"EUR/AUD":"EUR/AUD","GBP/CHF":"GBP/CHF","USD/INR":"USD/INR","CAD/CHF":"CAD/CHF",
"USD/PHP":"USD/PHP","USD/BRL":"USD/BRL","USD/CAD":"USD/CAD","AUD/NZD":"AUD/NZD",
"NZD/JPY":"NZD/JPY","CHF/JPY":"CHF/JPY","USD/EGP":"USD/EGP","AUD/USD":"AUD/USD",
"AUD/CHF":"AUD/CHF","EUR/USD":"EUR/USD","GBP/NZD":"GBP/NZD","USD/COP":"USD/COP",
"USD/BDT":"USD/BDT","AUD/CAD":"AUD/CAD","GBP/CAD":"GBP/CAD","EUR/CAD":"EUR/CAD",
"USD/IDR":"USD/IDR","CAD/JPY":"CAD/JPY","AUD/JPY":"AUD/JPY","EUR/CHF":"EUR/CHF",
"EUR/GBP":"EUR/GBP","EUR/JPY":"EUR/JPY","GBP/AUD":"GBP/AUD","GBP/JPY":"GBP/JPY",
"NZD/CAD":"NZD/CAD","GBP/USD":"GBP/USD","USD/JPY":"USD/JPY","USD/CHF":"USD/CHF",
"NZD/USD":"NZD/USD","EUR/NZD":"EUR/NZD","EUR/SEK":"EUR/SEK","EUR/PLN":"EUR/PLN",
"XAU/USD · Gold":"XAU/USD","XAG/USD · Silver":"XAG/USD",
"AAPL · Apple":"AAPL","MSFT · Microsoft":"MSFT","NVDA · Nvidia":"NVDA","TSLA · Tesla":"TSLA",
"SPY · S&P 500 ETF":"SPY","QQQ · Nasdaq 100 ETF":"QQQ","DIA · Dow ETF":"DIA"
}
FX_METALS={"EUR/USD":"EUR/USD","GBP/USD":"GBP/USD","USD/JPY":"USD/JPY","AUD/USD":"AUD/USD","USD/CAD":"USD/CAD","XAU/USD · Gold":"XAU/USD","XAG/USD · Silver":"XAG/USD"}
TF_MAP={"1m":"1m","3m":"3m","5m":"5m","15m":"15m","30m":"30m","1h":"1h","4h":"4h"}

@st.cache_data(ttl=5, show_spinner=False)
def load_data(asset,market_type,interval,api_key):
    if market_type=="Crypto · Binance Spot": return fetch_binance_klines(asset,interval,500)
    if not api_key: raise MarketDataError("Forex/Metals/Stocks-এর জন্য Twelve Data API key দিতে হবে। খালি key দিয়ে লাইভ ডেটা দেখানো হবে না।")
    return fetch_twelvedata(asset,interval,api_key,500)

def build_chart(df,title,overlays=True):
    x=add_indicators(df).tail(220)
    fig=make_subplots(rows=3,cols=1,shared_xaxes=True,vertical_spacing=.025,row_heights=[.66,.18,.16])
    fig.add_trace(go.Candlestick(x=x.open_time,open=x.open,high=x.high,low=x.low,close=x.close,name="OHLC"),row=1,col=1)
    if overlays:
        for col,label in [("ema9","EMA 9"),("ema21","EMA 21"),("ema50","EMA 50"),("ema200","EMA 200")]:
            fig.add_trace(go.Scatter(x=x.open_time,y=x[col],name=label,mode="lines",line={"width":1.2}),row=1,col=1)
        fig.add_trace(go.Scatter(x=x.open_time,y=x.bb_upper,name="BB Upper",line={"width":1,"dash":"dot"}),row=1,col=1)
        fig.add_trace(go.Scatter(x=x.open_time,y=x.bb_lower,name="BB Lower",line={"width":1,"dash":"dot"},showlegend=False),row=1,col=1)
    fig.add_trace(go.Bar(x=x.open_time,y=x.volume,name="Volume"),row=2,col=1)
    fig.add_trace(go.Scatter(x=x.open_time,y=x.rsi,name="RSI 14",line={"width":1.3}),row=3,col=1)
    fig.add_hline(y=70,line_dash="dot",line_color="#9c5968",row=3,col=1); fig.add_hline(y=30,line_dash="dot",line_color="#4d8e7c",row=3,col=1)
    fig.update_layout(template="plotly_dark",height=700,margin={"l":8,"r":8,"t":38,"b":8},title=title,xaxis_rangeslider_visible=False,legend={"orientation":"h","y":1.02},paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="#0b1423")
    fig.update_yaxes(gridcolor="#24344d")
    return fig

def fmt(v):
    try: return f"{float(v):,.6f}" if abs(float(v))<1 else f"{float(v):,.2f}"
    except: return "—"

def signal_panel(sig,up,down,ml):
    cl="good" if sig=="CALL" else "bad" if sig=="PUT" else "wait"
    st.markdown(f'<div class="{cl}"><div class="muted">MIRA AI DECISION · CLOSED CANDLE · WAIT FOR NEXT-CANDLE CONFIRMATION</div><div style="font-size:34px;font-weight:900">{sig}</div><div>Rule evidence: Bull {up}/7 · Bear {down}/7</div><div class="muted">ML direction: {ml}</div></div>',unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🎛️ MIRA Personal Control Room")
    market_type=st.radio("Market source",["Crypto · Binance Spot","Forex / Metals / Stocks · Twelve Data"],index=0)
    if market_type.startswith("Crypto"):
        asset=st.selectbox("Trading pair",CRYPTO)
        tv_symbol="BINANCE:"+asset
    else:
        chosen=st.selectbox("Real-market instrument",list(FX_METALS.keys()))
        asset=FX_METALS[chosen]
        tv_symbol=asset.replace("/","")
    interval=st.selectbox("Main timeframe",list(TF_MAP),index=2)
    api_key=st.text_input("Twelve Data API key (non-crypto markets)",type="password",help="Optional provider key. Do not send it to ChatGPT or anyone.") if market_type.startswith("Forex") else ""
    refresh=st.selectbox("Refresh interval",["Off","5 sec","10 sec","20 sec","30 sec"],index=2)
    chart_on=st.toggle("Advanced chart overlays",True)
    st.divider(); st.markdown("### Data status")
    st.caption("Crypto: real Binance Spot data. Other instruments: Twelve Data feed, API key and plan coverage required.")
    st.caption("No OTC/synthetic market, no broker login, no auto-trading.")

if refresh!="Off":
    try:
        from streamlit_autorefresh import st_autorefresh
        st_autorefresh(interval=int(refresh.split()[0])*1000,key="mira_v10_refresh")
    except Exception: st.warning("Auto refresh dependency unavailable. Reinstall requirements or use manual refresh.")

try:
    with st.spinner("Connecting to market data provider..."):
        df,data_source=load_data(asset,market_type,interval,api_key)
    data_error=None
except Exception as exc:
    df=None; data_source="Unavailable"; data_error=str(exc)

if data_error:
    st.error("LIVE DATA CONNECTION FAILED — No synthetic price or signal will be displayed.")
    st.code(data_error)
    st.info("Check internet, symbol, provider availability, API quota and key. Crypto Binance data uses the free public endpoint; Forex/Metals/Stocks require an API key and provider coverage.")
else:
    x=make_features(df)
    # Binance/Twelve Data final candle may be in progress; decision uses previous completed candle.
    decision_index=-2
    r=x.iloc[decision_index]
    rule,up,down,bull,bear=rule_signal(x,decision_index)
    ml=train_ml_direction(x,decision_index,3)
    ml_dir=ml.get("prediction","UNAVAILABLE") if ml.get("available") else "UNAVAILABLE"
    # Conservative consensus: ML and rule engine must agree; otherwise wait.
    final_signal=rule if rule in ("CALL","PUT") and ml_dir==rule else "NO TRADE"
    current=x.iloc[-1]
    candle_age=max(0,(datetime.now(timezone.utc)-pd.Timestamp(current.open_time).to_pydatetime()).total_seconds())
    st.caption(f"SOURCE: {data_source} · Asset: {asset} · Last closed candle: {r.close_time} UTC · Current candle opened approx. {int(candle_age)} sec ago · REST polling (not WebSocket)")
    a,b,c,d,e=st.columns(5)
    a.metric("LATEST PRICE",fmt(current.close),asset)
    b.metric("RSI 14",f"{r.rsi:.1f}")
    c.metric("ADX 14",f"{r.adx:.1f}")
    d.metric("ATR 14",fmt(r.atr))
    e.metric("VOLUME RATIO",f"{r.volume/r.vol_sma20:.2f}x" if pd.notna(r.vol_sma20) and r.vol_sma20>0 else "N/A")
    signal_panel(final_signal,up,down,ml_dir)
    left,right=st.columns([1.7,1])
    with left:
        fig = build_chart(x,asset,chart_on)
        # Mark only the most recently completed candle. The marker is an observation,
        # not an instruction to enter at a guaranteed future price.
        if final_signal in ("CALL","PUT"):
            mark_x = x.open_time.iloc[-2]
            mark_y = float(x.low.iloc[-2] - x.atr.iloc[-2]*0.35) if final_signal=="CALL" else float(x.high.iloc[-2] + x.atr.iloc[-2]*0.35)
            fig.add_trace(go.Scatter(
                x=[mark_x], y=[mark_y], mode="markers+text",
                marker=dict(symbol="arrow-up" if final_signal=="CALL" else "arrow-down",
                            size=24, color="#18d89b" if final_signal=="CALL" else "#ff536b",
                            line=dict(width=1,color="white")),
                text=[f"{final_signal} · CLOSED CANDLE"], textposition="top center",
                textfont=dict(color="#eaf1ff",size=11), name="MIRA signal marker",
                hovertemplate=f"{final_signal} signal on completed candle<extra></extra>"
            ), row=1, col=1)
        st.plotly_chart(fig,use_container_width=True)
        if market_type.startswith("Crypto"):
            tv_url=f"https://www.tradingview.com/chart/?symbol={tv_symbol}"
            st.link_button("Open same pair on TradingView",tv_url)
    with right:
        st.markdown("### 🧠 Model intelligence")
        if ml.get("available"):
            st.metric("Training samples",ml["train_n"])
            st.metric("Chronological holdout accuracy",f"{ml['validation_accuracy']:.1f}%" if ml["validation_accuracy"] is not None else "N/A")
            st.caption(f"Validation samples: {ml['validation_n']}. This is historical classification accuracy, not future win probability.")
            st.markdown("**Model vote distribution**")
            for k,v in ml["vote_shares"].items(): st.write(f"{k}: {v:.1f}%")
            st.caption("Vote share is not calibrated probability.")
            st.markdown("**Top model features**")
            for k,v in ml["feature_importance"]: st.write(f"{k}: {v:.3f}")
        else: st.warning("ML model unavailable: "+ml.get("reason","Unknown"))
        st.markdown("### Evidence")
        st.write("**Bullish:** "+(", ".join(bull) if bull else "None"))
        st.write("**Bearish:** "+(", ".join(bear) if bear else "None"))
        st.markdown("### Market structure")
        structure=market_structure(df)
        st.write(structure["structure"])
        st.write("Recent swing high:",fmt(structure["recent_swing_high"]))
        st.write("Recent swing low:",fmt(structure["recent_swing_low"]))
        sup,res=support_resistance(df)
        st.write("Lookback support:",fmt(sup),"· resistance:",fmt(res))
        st.markdown("### ⏱️ Candle timing")
        secs=candle_seconds(interval)
        remain=secs-(int(time.time())%secs)
        st.metric("Next candle boundary",f"{remain//60:02d}:{remain%60:02d}")
        st.caption("This is exchange candle timing, not Quotex server timing or a guaranteed entry-second signal.")
    if market_type.startswith("Crypto"):
        st.markdown("### 📚 Live order-book snapshot")
        try:
            book=fetch_orderbook(asset)
            q1,q2,q3,q4=st.columns(4)
            q1.metric("Best bid",fmt(book["bid"])); q2.metric("Best ask",fmt(book["ask"]))
            q3.metric("Spread",f"{book['spread_bps']:.2f} bps"); q4.metric("Bid/ask imbalance",f"{book['imbalance']*100:+.1f}%")
            st.caption("Top-of-book snapshot only; not full institutional liquidity or spoofing detection.")
        except Exception as exc: st.warning("Order-book snapshot unavailable: "+str(exc))
    st.markdown("### 🔊 Bengali voice alert")
    if final_signal in ("CALL","PUT"):
        phrase=f"MIRA AI সতর্কতা। {asset} মার্কেটে {final_signal}। নিয়মভিত্তিক এবং মেশিন লার্নিং মডেল একই দিকে সম্মত হয়েছে। এটি নিশ্চিত ট্রেড নয়।"
        phrase_json=json.dumps(phrase,ensure_ascii=False)
        html = f'''<button onclick="let u=new SpeechSynthesisUtterance({phrase_json});u.lang='bn-BD';speechSynthesis.cancel();speechSynthesis.speak(u);" style="background:#174767;color:white;border:1px solid #4bb7e6;padding:12px 18px;border-radius:10px;font-weight:800">▶ Play Bangla alert</button>'''
        st.components.v1.html(html,height=55)
    else: st.caption("Rule engine ও ML model একই দিকে সম্মত নয়; ভয়েস CALL/PUT সতর্কতা দেওয়া হয়নি।")

st.divider()
tabs=st.tabs(["🌍 Scanner","🧭 Multi-timeframe","🧪 Research Backtest","📓 Paper Journal","⚙️ System diagnostics"])
with tabs[0]:
    st.markdown("### Multi-market scanner")
    if market_type.startswith("Crypto"):
        scan_list=st.multiselect("Pairs",CRYPTO,default=CRYPTO[:8]); scan_tf=st.selectbox("Scanner timeframe",["1m","5m","15m","1h"],index=1)
        if st.button("Run live scanner",type="primary"):
            results=[]; bar=st.progress(0)
            def one(pair):
                d,src=fetch_binance_klines(pair,scan_tf,300); xx=make_features(d); sg,u,be,_,_=rule_signal(xx,-2)
                model=train_ml_direction(xx,-2,3); m=model.get("prediction","N/A") if model.get("available") else "N/A"
                return {"Pair":pair,"Rule":sg,"ML":m,"Consensus":sg if sg==m and sg in ("CALL","PUT") else "NO TRADE","Price":float(xx.close.iloc[-2]),"RSI":float(xx.rsi.iloc[-2]),"ADX":float(xx.adx.iloc[-2]),"Source":"Binance Spot"}
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures={pool.submit(one,p):p for p in scan_list}
                done=0
                for f in as_completed(futures):
                    try: results.append(f.result())
                    except Exception as exc: results.append({"Pair":futures[f],"Rule":"DATA ERROR","ML":"—","Consensus":"NO TRADE","Price":None,"RSI":None,"ADX":None,"Source":str(exc)})
                    done+=1; bar.progress(done/max(1,len(futures)))
            st.dataframe(pd.DataFrame(results).sort_values("Pair"),use_container_width=True,hide_index=True)
    else: st.info("Forex/Metals scanner: choose an instrument and analyze it in the main dashboard. Multi-symbol scan can be enabled after confirming your provider quota and symbols.")
with tabs[1]:
    st.markdown("### Multi-timeframe consensus · 1m / 5m / 15m / 1h")
    if st.button("Analyze four timeframes",type="primary"):
        frames=["1m","5m","15m","1h"]; rows=[]
        for tf in frames:
            try:
                dd,_=load_data(asset,market_type,tf,api_key); xx=make_features(dd); ss,uu,bb,_,_=rule_signal(xx,-2)
                rows.append({"Timeframe":tf,"Rule decision":ss,"Price":float(xx.close.iloc[-2]),"ADX":float(xx.adx.iloc[-2]),"Data":"OK"})
            except Exception as exc: rows.append({"Timeframe":tf,"Rule decision":"DATA ERROR","Price":None,"ADX":None,"Data":str(exc)})
        mdf=pd.DataFrame(rows); st.dataframe(mdf,use_container_width=True,hide_index=True)
        vals=[v for v in mdf["Rule decision"] if v in ("CALL","PUT")]
        st.metric("Directional agreement",f"{max(vals.count('CALL'),vals.count('PUT'))}/4" if vals else "0/4")
        if len(vals)==4 and len(set(vals))==1: st.success("All four timeframes agree directionally. Still requires risk checks and independent confirmation.")
        else: st.warning("Timeframes disagree or data is missing. NO TRADE is the conservative result.")
with tabs[2]:
    st.markdown("### Walk-forward style directional research")
    st.warning("This is a simplified real-market spot-direction simulation. It is not binary-option backtesting; no broker payout, expiry settlement, OTC prices, latency or execution slippage model is included.")
    h=st.slider("Holding horizon (candles)",1,10,3); fee=st.number_input("Assumed one-way fee (basis points)",min_value=0.0,max_value=100.0,value=10.0,step=1.0)
    if st.button("Run historical strategy test"):
        try:
            trades,stats=backtest_directional(df,h,fee)
            p,q,r,s=st.columns(4); p.metric("Trades",stats["trades"]); q.metric("Directional hit rate",f"{stats['hit_rate']:.1f}%" if stats["hit_rate"] is not None else "N/A"); r.metric("Net simulated return",f"{stats['net_return_pct']:.2f}%"); s.metric("Max drawdown",f"{stats['max_drawdown_pct']:.2f}%")
            if not trades.empty: st.dataframe(trades.tail(100),use_container_width=True,hide_index=True)
            else: st.info("No qualifying signals in the downloaded sample.")
        except Exception as exc: st.error("Backtest failed: "+str(exc))
with tabs[3]:
    if "mira_v10_journal" not in st.session_state: st.session_state.mira_v10_journal=[]
    with st.form("paper_entry",clear_on_submit=True):
        c1,c2,c3=st.columns(3); js=c1.text_input("Asset",value=asset); direction=c2.selectbox("Direction",["CALL","PUT"]); price=c3.number_input("Entry price",min_value=0.0,format="%.8f")
        c4,c5=st.columns(2); outcome=c4.selectbox("Result",["Pending","Win","Loss","Break-even"]); note=c5.text_input("Notes")
        save=st.form_submit_button("Save paper trade")
        if save: st.session_state.mira_v10_journal.append({"UTC":datetime.now(timezone.utc).isoformat(),"Asset":js,"Direction":direction,"Entry":price,"Result":outcome,"Notes":note}); st.success("Saved for this running app session.")
    if st.session_state.mira_v10_journal:
        j=pd.DataFrame(st.session_state.mira_v10_journal); st.dataframe(j,use_container_width=True,hide_index=True); st.download_button("Export journal CSV",j.to_csv(index=False).encode("utf-8-sig"),"mira_v10_journal.csv","text/csv")
        if st.button("Clear journal"): st.session_state.mira_v10_journal=[]; st.rerun()
    else: st.info("No paper trades saved yet.")
with tabs[4]:
    st.markdown("### Honest system diagnostics")
    st.write("**Real data:** Binance Spot public REST candles and top-of-book depth. Optional Twelve Data feed for supported Forex, Metals and selected Stocks with user's own API key.")
    st.write("**Real-market-only policy:** OTC, synthetic broker prices and fabricated quotes are excluded. Unsupported symbols show provider errors instead of substitute prices.")
    st.write("**Payout vs accuracy:** broker payout is not fetched or represented as model accuracy. Historical hit rate, model validation score and model vote share are separate metrics.")
    st.write("**Live behavior:** REST polling with a short cache and Streamlit refresh. This is not a persistent WebSocket stream; exchange/provider timestamps are displayed and data age must be checked.")
    st.write("**Intelligence:** rule-based technical analysis plus a Random Forest model trained on recent downloaded historical candles. This is not a proprietary foundation model or guaranteed predictor.")
    st.write("**Model validation:** chronological holdout classification score shown in the main panel; may overfit and is not a trading win rate.")
    st.write("**Unavailable in this build:** Quotex OTC quote feed (intentionally excluded), broker execution, automatic trade placement, verified payout-adjusted binary backtest, live news sentiment, institutional order-flow / spoofing detection, guaranteed entry-second prediction.")
    st.write("**Persistence:** paper journal is session memory and can reset when the hosted app restarts; export CSV to keep a copy.")
    st.write("**Data failure policy:** if provider data is unavailable, MIRA AI displays an error instead of inventing prices or signals.")

st.caption("MIRA AI V11 · Personal real-market research copilot · No guaranteed accuracy or profit · Not financial advice")
