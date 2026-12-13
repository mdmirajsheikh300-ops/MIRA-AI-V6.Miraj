
import streamlit as st
import pandas as pd
import numpy as np
import requests, time
from datetime import datetime, timezone
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="MIRA AI V8 | Trading Intelligence", page_icon="🧠", layout="wide")

# ---------- Session state: initialize BEFORE any widgets using these keys ----------
if "paper_records" not in st.session_state:
    st.session_state.paper_records = []
if "last_voice_signature" not in st.session_state:
    st.session_state.last_voice_signature = ""

# ---------- Theme / layout ----------
st.markdown("""
<style>
.block-container {padding-top: 1.1rem; padding-bottom: 2.5rem; max-width: 1500px;}
[data-testid="stMetric"] {background: linear-gradient(135deg, rgba(70,90,150,.16), rgba(20,170,150,.08)); border: 1px solid rgba(130,150,190,.25); padding: 13px 15px; border-radius: 14px;}
.hero {padding: 20px 22px; border-radius: 18px; background: linear-gradient(115deg,#101b36,#202b55 55%,#123c4b); border:1px solid #33476c; color:#f4f7ff; margin-bottom: 12px;}
.hero h1 {margin:0; font-size:2rem; letter-spacing:.3px;}
.hero p {margin:.35rem 0 0 0; color:#c7d5ee;}
.small-muted {color:#9aa8bd; font-size:.85rem;}
.signal-call {padding:14px 16px;border-radius:14px;background:rgba(0,170,120,.13);border:1px solid rgba(0,190,130,.45);}
.signal-put {padding:14px 16px;border-radius:14px;background:rgba(220,70,85,.13);border:1px solid rgba(230,80,90,.45);}
.signal-none {padding:14px 16px;border-radius:14px;background:rgba(130,140,160,.12);border:1px solid rgba(150,160,180,.35);}
div[data-testid="stTabs"] button {font-weight:600;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🧠 MIRA AI V8</h1>
  <p>PRO TRADING INTELLIGENCE · LIVE MARKET MONITOR · SMART ENTRY RESEARCH</p>
  <p class="small-muted">Free-first data · Explainable signals · Multi-timeframe · Bengali voice · Manual execution</p>
</div>
""", unsafe_allow_html=True)

st.warning("গুরুত্বপূর্ণ: এটি গবেষণা ও ডেমো সফটওয়্যার। ১০০% accuracy বা profit সম্ভব নয়। কোনো সিগন্যালকে নিশ্চিত ট্রেড নির্দেশ মনে করবে না।")

# ---------- Market configuration ----------
CRYPTO = {
    "Bitcoin (BTCUSDT)": "BTCUSDT", "Ethereum (ETHUSDT)": "ETHUSDT",
    "BNB (BNBUSDT)": "BNBUSDT", "Solana (SOLUSDT)": "SOLUSDT",
    "XRP (XRPUSDT)": "XRPUSDT", "Dogecoin (DOGEUSDT)": "DOGEUSDT",
    "Cardano (ADAUSDT)": "ADAUSDT", "Chainlink (LINKUSDT)": "LINKUSDT",
    "Avalanche (AVAXUSDT)": "AVAXUSDT", "TRON (TRXUSDT)": "TRXUSDT",
    "Litecoin (LTCUSDT)": "LTCUSDT", "Polkadot (DOTUSDT)": "DOTUSDT"
}
FOREX = {"EUR/USD":"EUR/USD","GBP/USD":"GBP/USD","USD/JPY":"USD/JPY","AUD/USD":"AUD/USD","USD/CHF":"USD/CHF","USD/CAD":"USD/CAD"}
METALS = {"Gold (XAU/USD)":"XAU/USD","Silver (XAG/USD)":"XAG/USD"}
TF_SECONDS = {"1m":60,"5m":300,"15m":900,"30m":1800,"1h":3600,"4h":14400}
TD_INTERVAL = {"1m":"1min","5m":"5min","15m":"15min","30m":"30min","1h":"1h","4h":"4h"}

st.sidebar.markdown("## ⚙️ Control Center")
family = st.sidebar.selectbox("Market category", ["Crypto • 24/7 spot", "Forex • Twelve Data", "Metals • Twelve Data"])
if family.startswith("Crypto"):
    asset_map = CRYPTO
elif family.startswith("Forex"):
    asset_map = FOREX
else:
    asset_map = METALS
asset_label = st.sidebar.selectbox("Select market", list(asset_map.keys()))
asset = asset_map[asset_label]
timeframe = st.sidebar.selectbox("Main timeframe", list(TF_SECONDS.keys()), index=1)
refresh_on = st.sidebar.toggle("Auto refresh", value=True)
refresh_secs = st.sidebar.select_slider("Refresh seconds", options=[10,15,30,60,120], value=30)
entry_window = st.sidebar.slider("Entry observation window (seconds)", 3, 30, 12)
signal_threshold = st.sidebar.slider("Minimum alignment score", 60, 95, 75, 5)
td_key = ""
if not family.startswith("Crypto"):
    try:
        td_key = st.secrets.get("TWELVE_DATA_API_KEY", "")
    except Exception:
        td_key = ""
    td_key = st.sidebar.text_input("Twelve Data API key (optional)", value=td_key, type="password",
                                   help="Forex/Gold/Silver data needs a provider key. Do not paste exchange or broker passwords.")
st.sidebar.caption("কোনো broker login/API secret প্রয়োজন নেই।")

if refresh_on:
    try:
        from streamlit_autorefresh import st_autorefresh
        st_autorefresh(interval=refresh_secs*1000, key="mira_v8_refresh")
    except Exception:
        st.sidebar.caption("Auto-refresh package unavailable; use browser refresh.")

# ---------- Data providers ----------
@st.cache_data(ttl=8, show_spinner=False)
def fetch_binance(symbol, interval, limit=350):
    errors=[]
    for endpoint in ["https://data-api.binance.vision/api/v3/klines",
                     "https://api.binance.com/api/v3/klines"]:
        try:
            r=requests.get(endpoint, params={"symbol":symbol,"interval":interval,"limit":limit},
                           timeout=10, headers={"User-Agent":"MIRA-AI-V8/1.0"})
            if r.status_code == 451:
                errors.append("HTTP 451 region/network restriction")
                continue
            r.raise_for_status()
            raw=r.json()
            if not isinstance(raw,list) or len(raw)<80:
                raise ValueError("Insufficient candles")
            cols=["open_time","open","high","low","close","volume","close_time","quote_volume","trades","taker_base","taker_quote","ignore"]
            df=pd.DataFrame(raw,columns=cols)
            for c in ["open","high","low","close","volume"]:
                df[c]=pd.to_numeric(df[c],errors="coerce")
            df["open_time"]=pd.to_datetime(df.open_time,unit="ms",utc=True)
            df["close_time"]=pd.to_datetime(df.close_time,unit="ms",utc=True)
            return df.dropna().reset_index(drop=True), "Binance public spot"
        except Exception as e:
            errors.append(str(e)[:130])
    raise RuntimeError("Binance data unavailable: " + " | ".join(errors))

@st.cache_data(ttl=20, show_spinner=False)
def fetch_twelvedata(symbol, interval, api_key, outputsize=350):
    if not api_key:
        raise RuntimeError("Forex/Metals-এর জন্য Twelve Data API key প্রয়োজন। Crypto category বেছে নিলে key লাগে না।")
    params={"symbol":symbol,"interval":TD_INTERVAL[interval],"outputsize":outputsize,"apikey":api_key,"format":"JSON","timezone":"UTC"}
    r=requests.get("https://api.twelvedata.com/time_series",params=params,timeout=15)
    r.raise_for_status()
    data=r.json()
    if "values" not in data:
        raise RuntimeError(data.get("message",data.get("code","Provider returned no values")))
    df=pd.DataFrame(data["values"]).iloc[::-1].reset_index(drop=True)
    df["open_time"]=pd.to_datetime(df["datetime"],utc=True)
    for c in ["open","high","low","close"]:
        df[c]=pd.to_numeric(df[c],errors="coerce")
    df["volume"]=pd.to_numeric(df.get("volume",0),errors="coerce").fillna(0)
    df["close_time"]=df.open_time + pd.to_timedelta(TF_SECONDS[interval]-1,unit="s")
    return df.dropna(subset=["open","high","low","close"]), "Twelve Data"

def load_data(symbol, tf, market_family, key):
    if market_family.startswith("Crypto"):
        return fetch_binance(symbol,tf)
    return fetch_twelvedata(symbol,tf,key)

# ---------- Indicators ----------
def indicators(df):
    d=df.copy()
    c=d.close
    d["ema9"]=c.ewm(span=9,adjust=False).mean()
    d["ema21"]=c.ewm(span=21,adjust=False).mean()
    d["ema50"]=c.ewm(span=50,adjust=False).mean()
    d["ema200"]=c.ewm(span=200,adjust=False).mean()
    delta=c.diff()
    gain=delta.clip(lower=0).ewm(alpha=1/14,adjust=False).mean()
    loss=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean()
    rs=gain/loss.replace(0,np.nan)
    d["rsi"]=100-100/(1+rs)
    e12=c.ewm(span=12,adjust=False).mean()
    e26=c.ewm(span=26,adjust=False).mean()
    d["macd"]=e12-e26
    d["macd_signal"]=d.macd.ewm(span=9,adjust=False).mean()
    tr=pd.concat([(d.high-d.low),(d.high-c.shift()).abs(),(d.low-c.shift()).abs()],axis=1).max(axis=1)
    d["atr"]=tr.ewm(alpha=1/14,adjust=False).mean()
    up=d.high.diff(); down=-d.low.diff()
    pdm=pd.Series(np.where((up>down)&(up>0),up,0),index=d.index)
    mdm=pd.Series(np.where((down>up)&(down>0),down,0),index=d.index)
    d["plus_di"]=100*pdm.ewm(alpha=1/14,adjust=False).mean()/d.atr.replace(0,np.nan)
    d["minus_di"]=100*mdm.ewm(alpha=1/14,adjust=False).mean()/d.atr.replace(0,np.nan)
    dx=100*(d.plus_di-d.minus_di).abs()/(d.plus_di+d.minus_di).replace(0,np.nan)
    d["adx"]=dx.ewm(alpha=1/14,adjust=False).mean()
    d["vol_avg"]=d.volume.rolling(20).mean()
    d["bb_mid"]=c.rolling(20).mean()
    sd=c.rolling(20).std()
    d["bb_upper"]=d.bb_mid+2*sd
    d["bb_lower"]=d.bb_mid-2*sd
    return d

def make_signal(r):
    bull=[]; bear=[]
    # weighted, explainable points; this is not a probability
    if r.ema9>r.ema21>r.ema50: bull.append(("EMA alignment",2))
    elif r.ema9<r.ema21<r.ema50: bear.append(("EMA alignment",2))
    if r.close>r.ema200: bull.append(("Above EMA200",1))
    elif r.close<r.ema200: bear.append(("Below EMA200",1))
    if r.macd>r.macd_signal: bull.append(("MACD momentum",1))
    elif r.macd<r.macd_signal: bear.append(("MACD momentum",1))
    if r.plus_di>r.minus_di: bull.append(("+DI dominance",1))
    elif r.minus_di>r.plus_di: bear.append(("-DI dominance",1))
    if 52<=r.rsi<=68: bull.append(("RSI bullish zone",1))
    elif 32<=r.rsi<=48: bear.append(("RSI bearish zone",1))
    if pd.notna(r.vol_avg) and r.vol_avg>0 and r.volume>r.vol_avg*1.2:
        if r.close>r.open: bull.append(("Volume + bullish candle",1))
        elif r.close<r.open: bear.append(("Volume + bearish candle",1))
    bp=sum(x[1] for x in bull); sp=sum(x[1] for x in bear)
    denom=max(1,bp+sp)
    bull_score=100*bp/denom; bear_score=100*sp/denom
    if r.adx<16:
        return "NO TRADE",bull_score,bear_score,bull,bear,"Trend strength low (ADX < 16)"
    if bull_score>=75 and bp>=3: return "CALL",bull_score,bear_score,bull,bear,"Bullish weighted confirmations aligned"
    if bear_score>=75 and sp>=3: return "PUT",bull_score,bear_score,bull,bear,"Bearish weighted confirmations aligned"
    return "NO TRADE",bull_score,bear_score,bull,bear,"Mixed or insufficient confirmations"

def get_completed(df, tf):
    now=pd.Timestamp.now(tz="UTC")
    return df[df.close_time < now].copy().reset_index(drop=True)

# ---------- Top-level tabs ----------
tab_overview, tab_scanner, tab_journal, tab_guide = st.tabs(["📊 Overview", "🌐 Market Scanner", "🧪 Paper Journal", "📘 How to use"])

with tab_overview:
    try:
        with st.spinner(f"{asset} market data loading..."):
            raw, provider=load_data(asset,timeframe,family,td_key)
            done=get_completed(raw,timeframe)
            if len(done)<205:
                st.error("যথেষ্ট completed candle data নেই। কিছুক্ষণ পরে আবার চেষ্টা করো।")
                st.stop()
            ind=indicators(done)
            r=ind.iloc[-1]
            sig,bull_score,bear_score,bull,bear,why=make_signal(r)
            now_epoch=time.time()
            tf_sec=TF_SECONDS[timeframe]
            candle_start=int(now_epoch//tf_sec)*tf_sec
            seconds_since=int(now_epoch-candle_start)
            seconds_to_next=max(0,int((candle_start+tf_sec)-now_epoch))
            entry_open=(sig!="NO TRADE" and max(bull_score,bear_score)>=signal_threshold and seconds_since<=entry_window)
            direction_score=max(bull_score,bear_score)
            st.caption(f"{asset_label} · {timeframe} · {provider} · Last completed candle: {r.close_time}")
            m1,m2,m3,m4=st.columns(4)
            m1.metric("Last completed close",f"{r.close:,.5f}")
            m2.metric("RSI",f"{r.rsi:.1f}")
            m3.metric("ADX",f"{r.adx:.1f}")
            m4.metric("ATR",f"{r.atr:.5f}")
            css="signal-call" if sig=="CALL" else "signal-put" if sig=="PUT" else "signal-none"
            state_text=("ENTRY OBSERVATION WINDOW OPEN" if entry_open else "WAIT / NO ENTRY WINDOW" if sig!="NO TRADE" else "NO TRADE")
            st.markdown(f'<div class="{css}"><h3 style="margin:0">Signal: {sig}</h3><b>{state_text}</b><br/>Bull alignment: {bull_score:.0f}% · Bear alignment: {bear_score:.0f}%<br/><span class="small-muted">Score = indicator alignment, not win probability.</span></div>',unsafe_allow_html=True)
            st.subheader("⏱️ Smart timing engine")
            t1,t2,t3=st.columns(3)
            t1.metric("Next candle opens in",f"{seconds_to_next}s")
            t2.metric("Seconds since current candle opened",f"{seconds_since}s")
            t3.metric("Entry observation window",f"{entry_window}s")
            if sig=="NO TRADE":
                st.info("এখন ট্রেড নয়। নতুন completed candle এবং শক্তিশালী confirmation-এর জন্য অপেক্ষা করো।")
            elif entry_open:
                st.success(f"{sig} candidate: configured {entry_window}-second observation window is open. Broker quote/candle must independently agree.")
            else:
                st.warning(f"{sig} candidate পাওয়া গেছে, কিন্তু নির্ধারিত observation window বন্ধ। পরের completed candle পর্যন্ত অপেক্ষা করো।")
            st.caption("সময়টি selected data-provider candle clock। এটি broker-এর entry timer নয় এবং ট্রেডে প্রবেশের নির্দেশ নয়।")

            st.subheader("🎯 Entry & risk research")
            c1,c2,c3=st.columns(3)
            c1.metric("Analysis reference",f"{r.close:,.5f}")
            if sig=="CALL":
                invalid=r.close-1.2*r.atr; target=r.close+1.5*r.atr
            elif sig=="PUT":
                invalid=r.close+1.2*r.atr; target=r.close-1.5*r.atr
            else:
                invalid=np.nan; target=np.nan
            c2.metric("Invalidation reference",f"{invalid:,.5f}" if pd.notna(invalid) else "—")
            c3.metric("ATR target reference",f"{target:,.5f}" if pd.notna(target) else "—")
            st.write("**Bullish evidence:** " + (" · ".join(x[0] for x in bull) if bull else "None"))
            st.write("**Bearish evidence:** " + (" · ".join(x[0] for x in bear) if bear else "None"))
            st.write("**Decision explanation:** " + why)
            st.caption("Reference levels are chart-analysis levels, not binary broker execution prices or guaranteed targets.")

            st.subheader("📈 Interactive real-market chart")
            view=ind.tail(150)
            fig=make_subplots(rows=2,cols=1,shared_xaxes=True,vertical_spacing=.04,row_heights=[.72,.28])
            fig.add_trace(go.Candlestick(x=view.close_time,open=view.open,high=view.high,low=view.low,close=view.close,name="Candles"),row=1,col=1)
            for col,label in [("ema9","EMA 9"),("ema21","EMA 21"),("ema50","EMA 50")]:
                fig.add_trace(go.Scatter(x=view.close_time,y=view[col],mode="lines",name=label),row=1,col=1)
            fig.add_trace(go.Scatter(x=view.close_time,y=view.bb_upper,mode="lines",name="BB Upper",line=dict(dash="dot")),row=1,col=1)
            fig.add_trace(go.Scatter(x=view.close_time,y=view.bb_lower,mode="lines",name="BB Lower",line=dict(dash="dot")),row=1,col=1)
            fig.add_trace(go.Bar(x=view.close_time,y=view.volume,name="Volume"),row=2,col=1)
            fig.update_layout(height=620,template="plotly_dark",xaxis_rangeslider_visible=False,legend_orientation="h",
                              margin=dict(l=10,r=10,t=30,b=10),hovermode="x unified")
            fig.update_yaxes(title_text="Price",row=1,col=1)
            fig.update_yaxes(title_text="Volume",row=2,col=1)
            st.plotly_chart(fig,use_container_width=True)
            st.link_button("Open same market on TradingView",f"https://www.tradingview.com/chart/?symbol=BINANCE%3A{asset}" if family.startswith("Crypto") else f"https://www.tradingview.com/chart/?symbol={asset.replace('/','')}")

            st.subheader("🧭 Multi-timeframe intelligence")
            mtf_rows=[]
            for f in ["1m","5m","15m","1h"]:
                try:
                    md,_=load_data(asset,family.startswith("Crypto") and f or f,family,td_key)
                    md=get_completed(md,f)
                    mi=indicators(md)
                    ms,bs,ss,_,_,_=make_signal(mi.iloc[-1])
                    mtf_rows.append({"Timeframe":f,"Signal":ms,"Bull score":round(bs),"Bear score":round(ss),"ADX":round(float(mi.iloc[-1].adx),1)})
                except Exception as ex:
                    mtf_rows.append({"Timeframe":f,"Signal":"DATA ERROR","Bull score":"—","Bear score":"—","ADX":"—"})
            mtf_df=pd.DataFrame(mtf_rows)
            st.dataframe(mtf_df,use_container_width=True,hide_index=True)
            matching=sum(1 for q in mtf_rows if q["Signal"]==sig and sig in ["CALL","PUT"])
            st.metric("Same-direction timeframe confirmations",f"{matching}/4")
            if matching<3:
                st.warning("৪টির মধ্যে অন্তত ৩টি timeframe একমত নয়। সতর্ক থাকো; NO TRADE বিবেচনা করো।")

            st.subheader("🔊 Bengali voice assistant")
            voice=f"{asset_label}। {sig} সিগন্যাল। RSI {r.rsi:.1f}, ADX {r.adx:.1f}। "
            if sig=="NO TRADE": voice+="এখন ট্রেড নয়।"
            elif entry_open: voice+=f"পর্যবেক্ষণ সময়সীমা খোলা, {entry_window} সেকেন্ড। ব্রোকারের দাম ও ক্যান্ডেল যাচাই করুন।"
            else: voice+="এন্ট্রি পর্যবেক্ষণ সময়সীমা বন্ধ। পরবর্তী completed candle-এর জন্য অপেক্ষা করুন।"
            st.code(voice)
            if st.button("▶️ বাংলা ভয়েস শুনুন",key="voice_overview"):
                voice_js=json.dumps(voice,ensure_ascii=False)
                components.html(f"""<script>
                const t={voice_js};
                if ('speechSynthesis' in window) {{
                  window.speechSynthesis.cancel();
                  const u=new SpeechSynthesisUtterance(t); u.lang='bn-BD'; u.rate=0.9;
                  window.speechSynthesis.speak(u);
                }}
                </script><div>Voice request sent to browser.</div>""",height=42)
            st.caption("Voice depends on browser/device Bengali speech support. It may not speak while the app is in background.")
            st.caption(f"Last refreshed: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    except Exception as e:
        st.error(f"Market data could not be loaded: {e}")
        st.info("Crypto-তে Binance public API restriction হতে পারে। Forex/Metals-এর জন্য Twelve Data API key ও provider quota দরকার।")

with tab_scanner:
    st.subheader("🌐 Multi-market scanner")
    st.write("Crypto watchlist-এর selected বাজারগুলো একই timeframe-এ স্ক্যান করো।")
    watch_labels=st.multiselect("Choose markets",list(CRYPTO.keys()),default=list(CRYPTO.keys())[:5])
    scan_tf=st.selectbox("Scanner timeframe",["1m","5m","15m","1h"],index=1,key="scan_tf")
    if st.button("🔎 Scan selected markets",key="run_scanner"):
        results=[]
        progress=st.progress(0)
        for i,label in enumerate(watch_labels):
            sym=CRYPTO[label]
            try:
                sd,_=fetch_binance(sym,scan_tf,240)
                sd=get_completed(sd,scan_tf)
                si=indicators(sd)
                ss,bs,be,_,_,why=make_signal(si.iloc[-1])
                results.append({"Market":sym,"Signal":ss,"Bull alignment":round(bs),"Bear alignment":round(be),"RSI":round(float(si.iloc[-1].rsi),1),"ADX":round(float(si.iloc[-1].adx),1),"Reason":why})
            except Exception as ex:
                results.append({"Market":sym,"Signal":"DATA ERROR","Bull alignment":"—","Bear alignment":"—","RSI":"—","ADX":"—","Reason":str(ex)[:90]})
            progress.progress((i+1)/max(1,len(watch_labels)))
        if results:
            st.dataframe(pd.DataFrame(results),use_container_width=True,hide_index=True)
            st.caption("Scanner scores are indicator alignment only, not win probability or guaranteed trade recommendations.")
    else:
        st.info("Markets select করে Scan selected markets চাপো।")

with tab_journal:
    st.subheader("🧪 Paper trading journal")
    st.caption("শুধু virtual record; কোনো real order place হয় না।")
    with st.form("paper_record_form",clear_on_submit=True):
        j1,j2,j3=st.columns(3)
        j_market=j1.selectbox("Market",list(CRYPTO.values()),key="journal_market")
        j_direction=j2.selectbox("Direction",["CALL","PUT"],key="journal_direction")
        j_stake=j3.number_input("Virtual stake (USDT)",min_value=0.1,value=5.0,step=0.5,key="journal_stake")
        j4,j5=st.columns(2)
        j_payout=j4.slider("Assumed payout (%)",40,100,85,key="journal_payout")
        j_result=j5.selectbox("Manual result",["WIN","LOSS","DRAW"],key="journal_result")
        submitted=st.form_submit_button("➕ Save paper result")
    if submitted:
        pnl=round(j_stake*j_payout/100,4) if j_result=="WIN" else round(-j_stake,4) if j_result=="LOSS" else 0.0
        st.session_state.paper_records.append({"UTC time":datetime.now(timezone.utc).isoformat(),"Market":j_market,"Direction":j_direction,"Stake":j_stake,"Payout %":j_payout,"Result":j_result,"Virtual P/L":pnl})
        st.success("Paper record saved.")
    if st.session_state.paper_records:
        journal_df=pd.DataFrame(st.session_state.paper_records)
        st.dataframe(journal_df,use_container_width=True,hide_index=True)
        wins=sum(1 for x in st.session_state.paper_records if x["Result"]=="WIN")
        losses=sum(1 for x in st.session_state.paper_records if x["Result"]=="LOSS")
        net=sum(x["Virtual P/L"] for x in st.session_state.paper_records)
        q1,q2,q3=st.columns(3)
        q1.metric("Wins",wins); q2.metric("Losses",losses); q3.metric("Virtual net P/L",f"{net:.2f} USDT")
        st.download_button("⬇️ Download CSV",journal_df.to_csv(index=False).encode("utf-8"),"mira_ai_v8_paper_journal.csv","text/csv")
        if st.button("Clear paper journal",key="clear_paper"):
            st.session_state.paper_records=[]
            st.rerun()
    else:
        st.info("এখনো কোনো paper record নেই।")

with tab_guide:
    st.subheader("📘 MIRA AI V8 কীভাবে ব্যবহার করবে")
    st.markdown("""
**১. Crypto:** কোনো API key ছাড়াই Binance public spot candle ব্যবহার করে। Binance endpoint তোমার সার্ভার/অঞ্চলে ব্লক হলে data error দেখাবে।

**২. Forex / Gold / Silver:** Twelve Data provider key প্রয়োজন। Sidebar-এ key বসাতে হবে, অথবা Streamlit Secrets-এ `TWELVE_DATA_API_KEY` যোগ করতে হবে। Free plan-এ request limit থাকতে পারে।

**৩. Signal:** EMA, RSI, MACD, ADX/DI, volume context মিলিয়ে ব্যাখ্যাযোগ্য weighted alignment তৈরি হয়। এটি machine-learning prediction নয়, এবং score win probability নয়।

**৪. Entry timer:** শেষ সম্পূর্ণ candle-এর signal-কে পরবর্তী candle-এর প্রথম নির্ধারিত কয়েক সেকেন্ডে পর্যবেক্ষণের জন্য দেখায়। Broker candle/quote আলাদা হলে এই সময় ব্যবহার করা যাবে না।

**৫. Binary platform:** Quotex OTC feed, broker payout, spread, expiry settlement বা order execution সংযুক্ত নয়। OTC-কে real global market বলা হয় না।

**৬. নিরাপত্তা:** Broker password, OTP, cookies বা recovery code কখনো দেবে না। আগে দীর্ঘ সময় demo/paper test করো।
""")

st.divider()
st.caption("MIRA AI V8 · Free-first · Explainable research · Demo-first · Manual execution only")
