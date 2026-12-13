"""MIRA AI V11 core: transparent market-data and research functions."""
from __future__ import annotations
import time
from datetime import datetime, timezone
import requests
import numpy as np
import pandas as pd

BINANCE_HOSTS = ["https://data-api.binance.vision", "https://api.binance.com"]
BINANCE_COLUMNS = ["open_time","open","high","low","close","volume","close_time","quote_volume","trades","taker_buy_base","taker_buy_quote","ignore"]

class MarketDataError(RuntimeError):
    pass

def _get_json(url, params=None, timeout=10):
    response = requests.get(url, params=params, timeout=timeout, headers={"User-Agent":"MIRA-AI/10.0"})
    response.raise_for_status()
    return response.json()

def fetch_binance_klines(symbol: str, interval: str, limit: int = 500):
    errors=[]
    for host in BINANCE_HOSTS:
        try:
            raw=_get_json(host+"/api/v3/klines", {"symbol":symbol,"interval":interval,"limit":min(max(int(limit),60),1000)})
            if not isinstance(raw,list) or len(raw)<60:
                raise MarketDataError("Exchange returned too few candles")
            df=pd.DataFrame(raw,columns=BINANCE_COLUMNS)
            for col in ["open","high","low","close","volume","quote_volume","taker_buy_base","taker_buy_quote"]:
                df[col]=pd.to_numeric(df[col],errors="coerce")
            df["open_time"]=pd.to_datetime(df.open_time,unit="ms",utc=True)
            df["close_time"]=pd.to_datetime(df.close_time,unit="ms",utc=True)
            df=df.dropna(subset=["open","high","low","close","volume"]).sort_values("open_time").drop_duplicates("open_time").reset_index(drop=True)
            if len(df)<60 or (df.close<=0).any():
                raise MarketDataError("Invalid or insufficient candle data")
            return df, host
        except Exception as exc:
            errors.append(f"{host}: {type(exc).__name__}: {exc}")
    raise MarketDataError("No live candle source responded. " + " | ".join(errors))

def fetch_orderbook(symbol: str, limit: int = 20):
    errors=[]
    for host in BINANCE_HOSTS:
        try:
            data=_get_json(host+"/api/v3/depth", {"symbol":symbol,"limit":limit})
            bids=np.array([[float(p),float(q)] for p,q in data.get("bids",[])],dtype=float)
            asks=np.array([[float(p),float(q)] for p,q in data.get("asks",[])],dtype=float)
            if not len(bids) or not len(asks): raise ValueError("Empty order book")
            bid=float(bids[0,0]); ask=float(asks[0,0]); mid=(bid+ask)/2
            bid_qty=float(bids[:,1].sum()); ask_qty=float(asks[:,1].sum())
            imbalance=(bid_qty-ask_qty)/(bid_qty+ask_qty) if bid_qty+ask_qty else 0
            return {"bid":bid,"ask":ask,"spread":ask-bid,"spread_bps":((ask-bid)/mid*10000 if mid else 0),"imbalance":imbalance,"bid_qty":bid_qty,"ask_qty":ask_qty,"source":host}
        except Exception as exc: errors.append(str(exc))
    raise MarketDataError("Order book unavailable: "+" | ".join(errors))

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    x=df.copy(); c=x.close; h=x.high; l=x.low
    for period in [9,21,50,100,200]: x[f"ema{period}"]=c.ewm(span=period,adjust=False).mean()
    delta=c.diff(); gain=delta.clip(lower=0).ewm(alpha=1/14,adjust=False).mean(); loss=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean()
    rs=gain/loss.replace(0,np.nan); x["rsi"]= (100-100/(1+rs)).fillna(50)
    fast=c.ewm(span=12,adjust=False).mean(); slow=c.ewm(span=26,adjust=False).mean()
    x["macd"]=fast-slow; x["macd_signal"]=x.macd.ewm(span=9,adjust=False).mean(); x["macd_hist"]=x.macd-x.macd_signal
    prev=c.shift(); tr=pd.concat([(h-l),(h-prev).abs(),(l-prev).abs()],axis=1).max(axis=1)
    x["atr"]=tr.ewm(alpha=1/14,adjust=False).mean()
    up=h.diff(); down=-l.diff(); plus=np.where((up>down)&(up>0),up,0.0); minus=np.where((down>up)&(down>0),down,0.0)
    plus_sm=pd.Series(plus,index=x.index).ewm(alpha=1/14,adjust=False).mean(); minus_sm=pd.Series(minus,index=x.index).ewm(alpha=1/14,adjust=False).mean()
    denom=x.atr.replace(0,np.nan); x["plus_di"]=(100*plus_sm/denom).fillna(0); x["minus_di"]=(100*minus_sm/denom).fillna(0)
    dx=100*(x.plus_di-x.minus_di).abs()/(x.plus_di+x.minus_di).replace(0,np.nan); x["adx"]=dx.ewm(alpha=1/14,adjust=False).mean().fillna(0)
    x["vol_sma20"]=x.volume.rolling(20).mean(); x["bb_mid"]=c.rolling(20).mean(); sd=c.rolling(20).std()
    x["bb_upper"]=x.bb_mid+2*sd; x["bb_lower"]=x.bb_mid-2*sd
    x["roc5"]=c.pct_change(5); x["body_pct"]=(x.close-x.open)/(x.high-x.low).replace(0,np.nan)
    x["range_atr"]=(x.high-x.low)/x.atr.replace(0,np.nan)
    return x

FEATURES=["rsi","macd_hist","adx","plus_di","minus_di","atr_pct","ema9_gap","ema21_gap","ema50_gap","ema200_gap","volume_ratio","roc5","body_pct","range_atr"]

def make_features(df):
    x=add_indicators(df)
    x["atr_pct"]=x.atr/x.close
    for p in [9,21,50,200]: x[f"ema{p}_gap"]=(x.close-x[f"ema{p}"])/x.close
    x["volume_ratio"]=x.volume/x.vol_sma20.replace(0,np.nan)
    return x.replace([np.inf,-np.inf],np.nan)

def rule_signal(x: pd.DataFrame, index: int=-2):
    """Explainable 7-factor direction filter; neutral factors add no points."""
    r=x.iloc[index]; prev=x.iloc[index-1]
    bull=[]; bear=[]
    pairs=[
        (r.ema9>r.ema21, r.ema9<r.ema21, "EMA 9/21 trend"),
        (r.close>r.ema50, r.close<r.ema50, "Price vs EMA50"),
        (r.ema50>r.ema200, r.ema50<r.ema200, "EMA50/200 regime"),
        (r.macd_hist>0 and r.macd_hist>prev.macd_hist,
         r.macd_hist<0 and r.macd_hist<prev.macd_hist, "MACD momentum"),
        (55<=r.rsi<75, 25<r.rsi<=45, "RSI momentum"),
        (r.plus_di>r.minus_di and r.adx>=18,
         r.minus_di>r.plus_di and r.adx>=18, "ADX directional strength"),
        (pd.notna(r.vol_sma20) and r.volume>r.vol_sma20*1.15 and r.close>r.open,
         pd.notna(r.vol_sma20) and r.volume>r.vol_sma20*1.15 and r.close<r.open,
         "Volume expansion")
    ]
    for up_ok, down_ok, label in pairs:
        if up_ok: bull.append(label)
        if down_ok: bear.append(label)
    up_score=len(bull); down_score=len(bear)
    signal="NO TRADE"
    if up_score>=5 and up_score-down_score>=3 and r.adx>=18: signal="CALL"
    elif down_score>=5 and down_score-up_score>=3 and r.adx>=18: signal="PUT"
    return signal,up_score,down_score,bull,bear

def train_ml_direction(x: pd.DataFrame, prediction_index: int=-2, horizon: int=3):
    """Chronological RF model; only matured labels before prediction candle are trained."""
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
    except Exception as exc:
        return {"available":False,"reason":f"scikit-learn unavailable: {exc}"}
    z=x.copy(); future=z.close.shift(-horizon); atr=z.atr
    move=(future-z.close)/z.close
    threshold=(atr/z.close*0.20).clip(lower=0.0002)
    z["target"]=np.where(move>threshold,2,np.where(move< -threshold,0,1))
    pred_pos=len(z)+prediction_index if prediction_index<0 else prediction_index
    train_end=pred_pos-horizon
    train=z.iloc[:train_end].dropna(subset=FEATURES+["target"])
    if len(train)<180:
        return {"available":False,"reason":f"Not enough matured training samples ({len(train)}; need 180)."}
    X=train[FEATURES].astype(float); y=train.target.astype(int)
    if y.nunique()<2:
        return {"available":False,"reason":"Training sample contains fewer than two target classes."}
    split=max(100,int(len(train)*0.8)); split=min(split,len(train)-30)
    model=Pipeline([("imputer",SimpleImputer(strategy="median",keep_empty_features=True)),("rf",RandomForestClassifier(n_estimators=180,max_depth=7,min_samples_leaf=5,class_weight="balanced_subsample",random_state=42,n_jobs=-1))])
    model.fit(X.iloc[:split],y.iloc[:split])
    valid_pred=model.predict(X.iloc[split:]); valid_true=y.iloc[split:]
    validation=float((valid_pred==valid_true).mean()*100) if len(valid_true) else None
    # Refit on all matured history for the latest prediction.
    model.fit(X,y)
    latest=z.iloc[[pred_pos]][FEATURES].astype(float)
    pred=int(model.predict(latest)[0]); probs=model.predict_proba(latest)[0]
    class_map={0:"PUT",1:"NEUTRAL",2:"CALL"}
    shares={class_map[int(k)]:float(v*100) for k,v in zip(model.named_steps["rf"].classes_,probs)}
    importance=dict(zip(FEATURES,model.named_steps["rf"].feature_importances_))
    return {"available":True,"prediction":class_map[pred],"vote_shares":shares,"validation_accuracy":validation,"validation_n":len(valid_true),"train_n":len(train),"feature_importance":sorted(importance.items(),key=lambda q:q[1],reverse=True)[:7]}

def support_resistance(df, lookback=120):
    x=df.tail(lookback); highs=x.high.to_numpy(); lows=x.low.to_numpy()
    resistance=float(np.nanmax(highs)); support=float(np.nanmin(lows))
    return support,resistance

def market_structure(df, lookback=80):
    x=df.tail(lookback).reset_index(drop=True)
    swing_high=[]; swing_low=[]
    for i in range(2,len(x)-2):
        if x.high.iloc[i]>=max(x.high.iloc[i-2:i+3]): swing_high.append(float(x.high.iloc[i]))
        if x.low.iloc[i]<=min(x.low.iloc[i-2:i+3]): swing_low.append(float(x.low.iloc[i]))
    last=float(x.close.iloc[-1]); sh=swing_high[-2:] if len(swing_high)>=2 else swing_high; sl=swing_low[-2:] if len(swing_low)>=2 else swing_low
    trend="RANGE / UNCONFIRMED"
    if len(sh)==2 and len(sl)==2:
        if sh[-1]>sh[-2] and sl[-1]>sl[-2]: trend="HIGHER HIGH + HIGHER LOW"
        elif sh[-1]<sh[-2] and sl[-1]<sl[-2]: trend="LOWER HIGH + LOWER LOW"
    return {"structure":trend,"recent_swing_high":sh[-1] if sh else None,"recent_swing_low":sl[-1] if sl else None,"last_price":last}

def backtest_directional(df, horizon=3, fee_bps=10, threshold_score=5):
    """Simple no-lookahead spot-direction research simulation, not binary options."""
    x=make_features(df).copy()
    future=x.close.shift(-horizon)
    rows=[]
    for i in range(202,len(x)-horizon):
        sig,bu,be,_,_=rule_signal(x,i)
        if sig not in ("CALL","PUT"): continue
        entry=float(x.close.iloc[i]); exitp=float(future.iloc[i])
        gross=(exitp-entry)/entry if sig=="CALL" else (entry-exitp)/entry
        net=gross-(fee_bps/10000*2)
        rows.append({"index":i,"signal":sig,"entry":entry,"exit":exitp,"gross_return_pct":gross*100,"net_return_pct":net*100,"hit":gross>0})
    trades=pd.DataFrame(rows)
    if trades.empty: return trades,{"trades":0,"hit_rate":None,"net_return_pct":0.0,"max_drawdown_pct":0.0}
    equity=(1+trades.net_return_pct/100).cumprod(); peak=equity.cummax(); dd=(equity/peak-1)*100
    stats={"trades":len(trades),"hit_rate":float(trades.hit.mean()*100),"net_return_pct":float((equity.iloc[-1]-1)*100),"max_drawdown_pct":float(dd.min())}
    return trades,stats

def candle_seconds(interval: str):
    units={"m":60,"h":3600,"d":86400,"w":604800}
    n=int(interval[:-1]); return n*units[interval[-1]]

def fetch_twelvedata(symbol: str, interval: str, api_key: str, outputsize: int=500):
    """Optional external provider. Availability/quotas depend on user's provider plan."""
    mapping={"1m":"1min","3m":"3min","5m":"5min","15m":"15min","30m":"30min","1h":"1h","4h":"4h"}
    if interval not in mapping: raise MarketDataError("Unsupported Twelve Data interval")
    payload=_get_json("https://api.twelvedata.com/time_series",{"symbol":symbol,"interval":mapping[interval],"outputsize":outputsize,"apikey":api_key,"timezone":"UTC"},timeout=15)
    if "values" not in payload:
        raise MarketDataError(str(payload.get("message",payload.get("code","Provider returned no values"))))
    raw=pd.DataFrame(payload["values"])
    raw["open_time"]=pd.to_datetime(raw.datetime,utc=True,errors="coerce")
    for c in ["open","high","low","close"]: raw[c]=pd.to_numeric(raw[c],errors="coerce")
    raw["volume"]=pd.to_numeric(raw.get("volume",0),errors="coerce").fillna(0) if isinstance(raw.get("volume",0),pd.Series) else 0.0
    seconds=candle_seconds(interval)
    raw["close_time"]=raw.open_time+pd.to_timedelta(seconds-1,unit="s")
    raw=raw.dropna(subset=["open_time","open","high","low","close"]).sort_values("open_time").reset_index(drop=True)
    if len(raw)<60: raise MarketDataError("Provider returned fewer than 60 candles")
    return raw[["open_time","open","high","low","close","volume","close_time"]],"Twelve Data"
