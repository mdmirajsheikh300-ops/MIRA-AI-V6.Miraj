
import streamlit as st
import pandas as pd
import numpy as np
import requests, time, math
from datetime import datetime, timezone
import streamlit.components.v1 as components

st.set_page_config(page_title="MIRA AI V7", page_icon="🧠", layout="wide")

st.title("🧠 MIRA AI V7 — Smart Entry Intelligence")
st.caption("Free-first • Completed-candle analysis • Multi-timeframe checks • Bengali voice • Manual execution only")
st.warning("গবেষণা/ডেমো টুল। ১০০% নির্ভুলতা বা লাভের নিশ্চয়তা নেই। Quotex OTC বা broker execution-এর সঙ্গে এই ডেটা এক নয়।")

# Sidebar controls
st.sidebar.header("⚙️ Market Controls")
symbols = ["BTCUSDT","ETHUSDT","BNBUSDT","SOLUSDT","XRPUSDT","DOGEUSDT","ADAUSDT","LINKUSDT","AVAXUSDT","TRXUSDT","LTCUSDT","DOTUSDT"]
symbol = st.sidebar.selectbox("Market", symbols)
tf = st.sidebar.selectbox("Analysis timeframe", ["1m","5m","15m","1h"], index=1)
scan_auto = st.sidebar.checkbox("Auto refresh", value=True)
refresh_s = st.sidebar.select_slider("Refresh interval (seconds)", options=[5,10,15,30,60], value=10)
entry_window = st.sidebar.slider("Entry window after candle opens (seconds)", 3, 30, 12)
min_score = st.sidebar.slider("Minimum signal score", 60, 95, 75, 5)
auto_voice = st.sidebar.checkbox("Auto Bengali voice alert", value=False)
st.sidebar.caption("Auto refresh 5–60s; data requests are cached to reduce provider load.")

# optional auto refresh
if scan_auto:
    try:
        from streamlit_autorefresh import st_autorefresh
        st_autorefresh(interval=refresh_s*1000, key="mira_refresh")
    except Exception:
        st.sidebar.info("Auto-refresh package unavailable; use manual refresh.")

INTERVALS = {"1m":"1m","5m":"5m","15m":"15m","1h":"1h"}

@st.cache_data(ttl=8, show_spinner=False)
def get_klines(sym, interval, limit=300):
    urls = [
        "https://data-api.binance.vision/api/v3/klines",
        "https://api.binance.com/api/v3/klines",
    ]
    errors=[]
    for url in urls:
        try:
            r=requests.get(url, params={"symbol":sym,"interval":interval,"limit":limit}, timeout=8,
                           headers={"User-Agent":"MIRA-AI-V7/1.0"})
            if r.status_code == 451:
                errors.append(f"{url}: HTTP 451")
                continue
            r.raise_for_status()
            raw=r.json()
            if not isinstance(raw,list) or len(raw)<80:
                raise ValueError("Insufficient candle data")
            cols=["open_time","open","high","low","close","volume","close_time","quote_volume","trades","taker_base","taker_quote","ignore"]
            df=pd.DataFrame(raw,columns=cols)
            for c in ["open","high","low","close","volume"]:
                df[c]=pd.to_numeric(df[c],errors="coerce")
            df["open_time"]=pd.to_datetime(df["open_time"],unit="ms",utc=True)
            df["close_time"]=pd.to_datetime(df["close_time"],unit="ms",utc=True)
            return df.dropna().reset_index(drop=True), url
        except Exception as e:
            errors.append(f"{url}: {str(e)[:120]}")
    raise RuntimeError(" | ".join(errors))

def calc_indicators(df):
    d=df.copy()
    c=d.close
    d["ema9"]=c.ewm(span=9,adjust=False).mean()
    d["ema21"]=c.ewm(span=21,adjust=False).mean()
    d["ema50"]=c.ewm(span=50,adjust=False).mean()
    d["ema200"]=c.ewm(span=200,adjust=False).mean()
    delta=c.diff()
    gain=delta.clip(lower=0).ewm(alpha=1/14,adjust=False).mean()
    loss=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean()
    rs=gain/(loss.replace(0,np.nan))
    d["rsi"]=100-(100/(1+rs))
    ema12=c.ewm(span=12,adjust=False).mean()
    ema26=c.ewm(span=26,adjust=False).mean()
    d["macd"]=ema12-ema26
    d["macd_signal"]=d.macd.ewm(span=9,adjust=False).mean()
    tr=pd.concat([(d.high-d.low),(d.high-c.shift()).abs(),(d.low-c.shift()).abs()],axis=1).max(axis=1)
    d["atr"]=tr.ewm(alpha=1/14,adjust=False).mean()
    up=d.high.diff()
    down=-d.low.diff()
    plus_dm=np.where((up>down)&(up>0),up,0.0)
    minus_dm=np.where((down>up)&(down>0),down,0.0)
    atr=d.atr.replace(0,np.nan)
    d["plus_di"]=100*pd.Series(plus_dm,index=d.index).ewm(alpha=1/14,adjust=False).mean()/atr
    d["minus_di"]=100*pd.Series(minus_dm,index=d.index).ewm(alpha=1/14,adjust=False).mean()/atr
    dx=100*(d.plus_di-d.minus_di).abs()/(d.plus_di+d.minus_di).replace(0,np.nan)
    d["adx"]=dx.ewm(alpha=1/14,adjust=False).mean()
    d["vol_sma"]=d.volume.rolling(20).mean()
    d["bb_mid"]=c.rolling(20).mean()
    d["bb_std"]=c.rolling(20).std()
    d["bb_upper"]=d.bb_mid+2*d.bb_std
    d["bb_lower"]=d.bb_mid-2*d.bb_std
    return d

def score_signal(row, prev):
    bull=[]; bear=[]
    if row.ema9>row.ema21>row.ema50: bull.append("EMA trend bullish")
    elif row.ema9<row.ema21<row.ema50: bear.append("EMA trend bearish")
    if row.macd>row.macd_signal: bull.append("MACD bullish")
    elif row.macd<row.macd_signal: bear.append("MACD bearish")
    if row.plus_di>row.minus_di: bull.append("+DI confirmation")
    elif row.minus_di>row.plus_di: bear.append("-DI confirmation")
    if 52<=row.rsi<=68: bull.append("RSI bullish zone")
    elif 32<=row.rsi<=48: bear.append("RSI bearish zone")
    if row.close>row.ema200: bull.append("Above EMA200")
    elif row.close<row.ema200: bear.append("Below EMA200")
    if row.volume>row.vol_sma*1.15:
        if row.close>row.open: bull.append("Volume supports bullish candle")
        elif row.close<row.open: bear.append("Volume supports bearish candle")
    if row.adx<16: return "NO TRADE",0,0,bull,bear,"ADX too weak: sideways/low trend strength"
    total=max(1,len(bull)+len(bear))
    bp=len(bull)/total*100; sp=len(bear)/total*100
    if bp>=75 and len(bull)>=3: return "CALL",bp,sp,bull,bear,"Bullish confirmations aligned"
    if sp>=75 and len(bear)>=3: return "PUT",bp,sp,bull,bear,"Bearish confirmations aligned"
    return "NO TRADE",bp,sp,bull,bear,"Mixed or insufficient confirmations"

def timeframe_confirm(sym, frames):
    out=[]
    for f in frames:
        try:
            raw,_=get_klines(sym,f,220)
            # Exclude currently forming candle using UTC time
            now=pd.Timestamp.now(tz="UTC")
            interval_seconds={"1m":60,"5m":300,"15m":900,"1h":3600}[f]
            done=raw[raw.close_time < now]
            if len(done)<80: continue
            ind=calc_indicators(done)
            sig,*_=score_signal(ind.iloc[-1],ind.iloc[-2])
            out.append((f,sig,float(ind.iloc[-1].adx)))
        except Exception:
            out.append((f,"DATA ERROR",0))
    return out

try:
    raw,provider=get_klines(symbol,tf,300)
    now=pd.Timestamp.now(tz="UTC")
    sec={"1m":60,"5m":300,"15m":900,"1h":3600}[tf]
    # Strictly use completed candles only
    data=raw[raw.close_time < now].copy()
    if len(data)<210:
        st.error("পর্যাপ্ত completed candle data পাওয়া যায়নি। কিছুক্ষণ পরে Refresh করো।")
        st.stop()
    ind=calc_indicators(data)
    row=ind.iloc[-1]; prev=ind.iloc[-2]
    signal,bull_pct,bear_pct,bull,bear,reason=score_signal(row,prev)
    # UTC candle boundary and entry window
    current_epoch=time.time()
    next_open=(int(current_epoch//sec)+1)*sec
    secs_to_close=max(0,int(next_open-current_epoch))
    current_open=int(current_epoch//sec)*sec
    secs_since_open=int(current_epoch-current_open)
    # Only allow an entry consideration after completed candle signal and during user-defined window
    entry_allowed=(secs_since_open<=entry_window and signal!="NO TRADE" and max(bull_pct,bear_pct)>=min_score)
    # Need ensure this signal belongs to last completed candle; if at the very beginning, yes.
    st.subheader("📡 Live completed-candle analysis")
    st.caption(f"{symbol} • {tf} • Last completed candle: {row.close_time} • Provider: Binance public spot")
    a,b,c,d=st.columns(4)
    a.metric("Last price",f"{row.close:,.6f}")
    b.metric("RSI",f"{row.rsi:.1f}")
    c.metric("ADX",f"{row.adx:.1f}")
    d.metric("ATR",f"{row.atr:.6f}")
    if signal=="NO TRADE":
        st.error("⛔ NO TRADE — confirmations are not strong/aligned.")
    elif entry_allowed:
        st.success(f"🟢 {signal} candidate — entry window currently OPEN (not a guarantee).")
    else:
        st.warning(f"🕒 {signal} candidate detected, but entry window is CLOSED. Wait for next completed candle.")
    st.subheader("⏱️ Smart timing")
    x,y,z=st.columns(3)
    x.metric("Next candle opens in",f"{secs_to_close}s")
    y.metric("Seconds since current candle opened",f"{secs_since_open}s")
    z.metric("Entry window",f"{entry_window}s")
    if signal!="NO TRADE":
        if entry_allowed:
            st.write(f"**Status:** এই সিগন্যালের জন্য নির্ধারিত {entry_window} সেকেন্ডের সময়সীমা চলছে।")
        else:
            st.write("**Status:** এখন এন্ট্রি-উইন্ডো বন্ধ। পরবর্তী completed candle ও নতুন confirmation না পাওয়া পর্যন্ত অপেক্ষা করো।")
    st.caption("এটি শুধু Binance candle boundary/সময়। Broker-এর candle, quote, payout ও expiry আলাদা হতে পারে।")

    st.subheader("🎯 Entry intelligence")
    st.write(f"**Signal:** {signal} | **Bull score:** {bull_pct:.0f}% | **Bear score:** {bear_pct:.0f}%")
    st.write(f"**Analysis reference price:** {row.close:,.6f}")
    if signal=="CALL":
        st.write(f"**Invalidation reference:** {row.close-row.atr*1.2:,.6f}  |  **ATR target reference:** {row.close+row.atr*1.5:,.6f}")
    elif signal=="PUT":
        st.write(f"**Invalidation reference:** {row.close+row.atr*1.2:,.6f}  |  **ATR target reference:** {row.close-row.atr*1.5:,.6f}")
    st.caption("এই reference level binary broker-এর execution entry/SL/TP নয়। Binary trade-এ payout ও expiry settlement আলাদা; level-গুলোকে সরাসরি broker order হিসেবে ব্যবহার কোরো না।")
    st.write("**Bullish reasons:** " + ("; ".join(bull) if bull else "None"))
    st.write("**Bearish reasons:** " + ("; ".join(bear) if bear else "None"))
    st.write("**Decision reason:** " + reason)

    st.subheader("🧭 Multi-timeframe confirmation")
    with st.spinner("1m / 5m / 15m / 1h completed candles যাচাই হচ্ছে..."):
        mtf=timeframe_confirm(symbol,["1m","5m","15m","1h"])
    if mtf:
        mdf=pd.DataFrame(mtf,columns=["Timeframe","Signal","ADX"])
        st.dataframe(mdf,use_container_width=True,hide_index=True)
        same=sum(1 for _,s,_ in mtf if s==signal and s in ["CALL","PUT"])
        st.write(f"একই দিকের confirmation: {same}/{len(mtf)} timeframe")
    else:
        same=0
        st.info("MTF data পাওয়া যায়নি; এই অবস্থায় trade এড়িয়ে যাও।")

    st.subheader("📈 Recent price chart")
    chart=ind.tail(100).set_index("close_time")[["close","ema9","ema21","ema50"]]
    st.line_chart(chart)
    st.link_button("TradingView-এ চার্ট দেখো",f"https://www.tradingview.com/chart/?symbol=BINANCE%3A{symbol}")

    # voice text; browser TTS runs in iframe. User can use manual or optional auto alert.
    st.subheader("🔊 বাংলা Voice Assistant")
    voice_text=f"{symbol}। {signal} সিগন্যাল। RSI {row.rsi:.1f}, ADX {row.adx:.1f}। "
    if entry_allowed:
        voice_text += f"এন্ট্রি বিবেচনার সময়সীমা চলছে, সর্বোচ্চ {entry_window} সেকেন্ড। ব্রোকারের দাম ও ক্যান্ডেল মিলিয়ে যাচাই করুন।"
    elif signal!="NO TRADE":
        voice_text += "এন্ট্রি সময়সীমা বন্ধ। পরবর্তী completed candle-এর জন্য অপেক্ষা করুন।"
    else:
        voice_text += "এখন ট্রেড নয়।"
    st.code(voice_text)
    if st.button("▶️ বাংলা ভয়েস শুনুন"):
        safe=voice_text.replace("\\"," ").replace("'","")
        components.html(f"""<script>
        const msg = new SpeechSynthesisUtterance('{safe}');
        msg.lang='bn-BD'; msg.rate=0.92; window.speechSynthesis.cancel(); window.speechSynthesis.speak(msg);
        </script><p>ভয়েস চালু করার চেষ্টা করা হয়েছে।</p>""",height=45)
    if auto_voice and signal!="NO TRADE":
        # Auto voice on refresh can repeat; warn user. No background audio guarantee.
        st.info("Auto voice is enabled. Browser may block repeated background speech; tap the voice button if silent.")

    st.subheader("🧪 Manual paper journal")
    with st.form("journal"):
        direction=st.selectbox("Paper direction",["CALL","PUT"])
        stake=st.number_input("Virtual stake (USDT)",min_value=1.0,value=5.0,step=1.0)
        payout=st.slider("Assumed payout (%)",40,100,85)
        result=st.selectbox("Result",["WIN","LOSS","DRAW"])
        submitted=st.form_submit_button("Add paper record")
    if "journal" not in st.session_state: st.session_state.journal=[]
    if submitted:
        pnl=stake*payout/100 if result=="WIN" else (-stake if result=="LOSS" else 0)
        st.session_state.journal.append({"time":datetime.now(timezone.utc).isoformat(),"market":symbol,"timeframe":tf,"direction":direction,"stake":stake,"payout":payout,"result":result,"pnl":round(pnl,4)})
    if st.session_state.journal:
        jdf=pd.DataFrame(st.session_state.journal)
        st.dataframe(jdf,use_container_width=True,hide_index=True)
        st.download_button("Download journal CSV",jdf.to_csv(index=False).encode("utf-8"),"mira_paper_journal.csv","text/csv")

    st.caption(f"Data source endpoint: {provider} • Last update UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}")
except Exception as e:
    st.error(f"Market data could not be loaded: {e}")
    st.info("নেটওয়ার্ক/অঞ্চলভিত্তিক API restriction বা provider limit হতে পারে। কিছুক্ষণ পরে চেষ্টা করো।")

st.divider()
st.subheader("⚠️ গুরুত্বপূর্ণ সীমাবদ্ধতা")
st.markdown("""
- ১০০% accuracy/profit কোনো AI দিতে পারে না; score হলো indicator alignment, win probability নয়।
- এই সংস্করণে Binance public spot candle; tick-by-tick বা broker feed নয়।
- Quotex OTC, broker quote, payout, spread ও expiry settlement সংযুক্ত নয়।
- MTF agreement না থাকলে বা data error হলে trade এড়িয়ে যাও।
- Auto refresh ও countdown browser/server timing-এর উপর নির্ভরশীল; একে broker entry clock মনে কোরো না।
- কোনো broker password, OTP, cookie বা recovery code দেবে না। অটোমেটিক trade placement নেই।
""")
