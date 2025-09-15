
# stock_predictor_pro_ap.py
import streamlit as st, yfinance as yf, pandas as pd, numpy as np, requests, math, time
from datetime import datetime
# Optional libraries
try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    STATS = True
except Exception:
    STATS = False
try:
    from sklearn.linear_model import LinearRegression
    SKL = True
except Exception:
    SKL = False

st.set_page_config(page_title='Stock Predictor Pro — AP', layout='wide')
st.title('Stock Predictor Pro — AP')
st.markdown('Enter Indian ticker (e.g., TCS or TCS.NS). Choose horizon group and press Analyze. Optional: set FMP API key in the box or in Streamlit Secrets FMP_API_KEY.')

col1, col2 = st.columns([3,2])
with col1:
    ticker = st.text_input('Stock ticker (Indian stocks only)', value='TCS')
with col2:
    default_fmp = ''
    try: default_fmp = st.secrets.get('FMP_API_KEY','')
    except: default_fmp = ''
    fmp_key = st.text_input('FMP API Key (optional)', value=default_fmp, type='password')

horizon_choice = st.radio('Choose horizon group', ('Short term (3–15 days)','Mid term (3–6 months)','Long term (1–5 years)'))
own = st.checkbox('I own this stock', value=False)
purchase_price = st.text_input('If owned — purchase price (optional)', value='')

analyze = st.button('Analyze')

def variants(sym):
    s = sym.strip()
    vs = [s]
    if not s.upper().endswith(('.NS','.BO')): vs += [s+'.NS', s+'.BO']
    seen=set(); return [v for v in vs if not (v in seen or seen.add(v))]

def fetch_yf(sym):
    for v in variants(sym):
        try:
            t = yf.Ticker(v); info = t.info or {}
            if info and (info.get('regularMarketPrice') or info.get('previousClose')): return t, info, v
        except: pass
    return None, {}, None

def fetch_fmp(sym, api):
    if not api: return {}
    base = sym.split('.')[0]
    for c in (base, 'NSE:'+base, 'BSE:'+base):
        try:
            url = f'https://financialmodelingprep.com/api/v3/profile/{c}?apikey={api}'
            r = requests.get(url, timeout=8)
            if r.status_code==200:
                j=r.json()
                if isinstance(j,list) and j: out=j[0]; out['_query']=c; return out
        except: time.sleep(0.2); continue
    return {}

def tofloat(x):
    try: return float(x)
    except: return np.nan

def fundamentals(tk, info, fmp):
    pe = info.get('trailingPE') or info.get('forwardPE') or fmp.get('pe')
    eps = info.get('epsTrailingTwelveMonths') or info.get('trailingEps') or fmp.get('eps')
    roe = info.get('returnOnEquity') or (fmp.get('returnOnEquity')/100.0 if fmp.get('returnOnEquity') else None)
    de = info.get('debtToEquity') or fmp.get('debtToEquity')
    net_cagr = np.nan
    try:
        fin = tk.financials
        if isinstance(fin, pd.DataFrame) and fin.shape[0]>0:
            idx = fin.index[0]; s = fin.loc[idx].dropna(); vals=[tofloat(x) for x in s.values if not pd.isna(x)]
            if len(vals)>=4 and vals[3]!=0: net_cagr = ((vals[0]/vals[3])**(1/3.0)-1.0)*100.0
    except: pass
    return {'pe':tofloat(pe),'eps':tofloat(eps),'roe':(tofloat(roe)*100.0) if not np.isnan(tofloat(roe)) else np.nan,'de':tofloat(de),'net_cagr':net_cagr}

def techs(close):
    if close is None or len(close)==0: return {}
    close = close.dropna()
    logret = np.log(close/close.shift(1)).dropna()
    mom = float(logret.tail(21).median()) if len(logret)>=5 else 0.0
    vol = float(logret.rolling(21).std().iloc[-1]) if len(logret)>=21 else np.nan
    ma50 = float(close.rolling(50).mean().iloc[-1]) if len(close)>=50 else None
    ma200 = float(close.rolling(200).mean().iloc[-1]) if len(close)>=200 else None
    # RSI14
    try:
        delta = close.diff().dropna(); up = delta.clip(lower=0).rolling(14).mean(); down = -delta.clip(upper=0).rolling(14).mean()
        rs = up/down; rsi = 100 - (100/(1+rs)); rsi14 = float(rsi.iloc[-1])
    except: rsi14 = None
    return {'mom21':mom,'vol21':vol,'ma50':ma50,'ma200':ma200,'rsi14':rsi14}

def gbm(S0, logret, days):
    mu = float(logret.median()) if len(logret)>0 else 0.0
    return S0*math.exp(mu*days)

def linear_pred(close, days):
    try:
        if SKL and len(close)>10:
            import numpy as np
            from sklearn.linear_model import LinearRegression
            x = np.arange(len(close)).reshape(-1,1); y=close.values.reshape(-1,1)
            m=LinearRegression().fit(x,y); return float(m.predict([[len(x)+days-1]])[0][0])
        else:
            p = np.polyfit(np.arange(len(close)), close.values, 1); return float(np.polyval(p, len(close)+days-1))
    except: return None

def ensemble_forecast(current, close, days, fmp_pe_anchor, tag, arima_vals=None, hw_vals=None):
    """Safe ensemble forecast that avoids np.isnan(None)."""
    try:
        logret = np.log(close / close.shift(1)).dropna() if (close is not None and len(close) > 0) else pd.Series(dtype=float)
    except Exception:
        logret = pd.Series(dtype=float)

    # GBM
    gbm_pred = None
    try:
        gbm_pred = gbm(current, logret.tail(252) if len(logret) >= 252 else logret, days)
    except Exception:
        gbm_pred = None

    # Linear
    lin = None
    try:
        if len(close) > 5:
            lin = linear_pred(close.tail(252) if len(close) >= 252 else close, days)
    except Exception:
        lin = None

    # ARIMA/HW
    arima_p, hw_p = None, None
    try:
        if arima_vals is not None and len(arima_vals) >= days:
            arima_p = float(arima_vals[days - 1])
    except: pass
    try:
        if hw_vals is not None and len(hw_vals) >= days:
            hw_p = float(hw_vals[days - 1])
    except: pass

    # Valuation anchor
    val_anchor = None
    try:
        if fmp_pe_anchor and isinstance(fmp_pe_anchor, (list, tuple)) and len(fmp_pe_anchor) >= 2:
            sector_pe, eps_val = fmp_pe_anchor
            if sector_pe is not None and eps_val is not None:
                sector_pe, eps_val = float(sector_pe), float(eps_val)
                if not (np.isnan(sector_pe) or np.isnan(eps_val)):
                    val_anchor = sector_pe * eps_val
    except Exception:
        val_anchor = None

    # Weights
    if tag == 'short': w = {'ar':0.35,'hw':0.15,'gb':0.35,'li':0.15,'va':0.0}
    elif tag == 'mid': w = {'ar':0.30,'hw':0.15,'gb':0.25,'li':0.15,'va':0.15}
    else: w = {'ar':0.15,'hw':0.10,'gb':0.15,'li':0.10,'va':0.50}

    pieces, tw = [], 0.0
    if arima_p is not None: pieces.append((arima_p,w['ar'])); tw+=w['ar']
    if hw_p is not None: pieces.append((hw_p,w['hw'])); tw+=w['hw']
    if gbm_pred is not None: pieces.append((gbm_pred,w['gb'])); tw+=w['gb']
    if lin is not None: pieces.append((lin,w['li'])); tw+=w['li']
    if val_anchor is not None: pieces.append((val_anchor,w['va'])); tw+=w['va']

    if tw == 0.0:
        return None, 0.35

    try:
        final = sum([p*w for p,w in pieces]) / tw
    except Exception:
        final = None

    base_conf = 0.5 + (0.15 if arima_p is not None else 0.0) + (0.10 if hw_p is not None else 0.0)
    try:
        vol = float(np.log(close / close.shift(1)).dropna().rolling(21).std().iloc[-1]) if (close is not None and len(close) >= 21) else np.nan
        vol_mult = max(0.3, 1.0 - min(0.06, max(0.003, vol)) * 12)
    except:
        vol_mult = 1.0
    conf = max(0.2, min(0.98, base_conf * vol_mult))
    return final, conf


# horizon mapping
groups = {
 'Short term (3–15 days)':[('3 days',3,'short'),('15 days',15,'short')],
 'Mid term (3–6 months)':[('3 months',63,'mid'),('6 months',126,'mid')],
 'Long term (1–5 years)':[('1 year',252,'long'),('3 years',252*3,'long'),('5 years',252*5,'long')]
}
hold_sugg = {'short':1,'mid':6,'long':36}

if analyze:
    if not ticker.strip(): st.error('Enter ticker'); st.stop()
    tk, info, used = fetch_yf(ticker.strip())
    if not info: st.error('Ticker not found; try adding .NS or .BO'); st.stop()
    try: current = float(info.get('regularMarketPrice') or info.get('previousClose')); 
    except: st.error('Current price unavailable'); st.stop()
    fmp = fetch_fmp(ticker.strip(), fmp_key) if fmp_key else {}
    fund = fundamentals(tk, info, fmp)
    try:
        hist = tk.history(period='5y'); close = hist['Close'].dropna()
    except: close = pd.Series(dtype=float)
    t = techs(close)
    fund_score = 50.0
    try:
        # simple fundamental score
        def norm(v,low,high):
            if v is None or (isinstance(v,float) and np.isnan(v)): return 0.5
            return min(1.0,max(0.0,(v-low)/(high-low)))
        s_roe = norm(fund.get('roe'),-10,50); s_pe = 1.0 - norm(fund.get('pe'),5,80); s_de = 1.0 - norm(fund.get('de'),0,3); s_cag = norm(fund.get('net_cagr'),-50,100)
        fund_score = (s_roe*0.35 + s_pe*0.25 + s_de*0.1 + s_cag*0.3)*100
    except: fund_score = 50.0
    mom = min(1.0,max(0.0,(t.get('mom21',0.0)+0.02)/0.04))
    # sector PE from FMP if possible
    sector_pe_med = None; eps_for_anchor = fund.get('eps', np.nan)
    if fmp_key:
        try:
            peers = fmp_peers_pe_median(ticker.strip(), fmp_key)
            if peers.get('pe_list'): sector_pe_med = float(np.median(peers.get('pe_list')))
        except: sector_pe_med = None
    val_score = 0.5
    try:
        if sector_pe_med and not np.isnan(fund.get('pe')): val_score = max(0.0, 1.0 - min(1.0, (fund.get('pe')/sector_pe_med - 0.5)/1.5))
        else:
            p = fund.get('pe'); val_score = 0.7 if (not np.isnan(p) and 5<=p<=30) else 0.5
    except: val_score = 0.5
    # prepare ARIMA/HW if available
    arima_vals = None; hw_vals = None
    if STATS and len(close)>30:
        try:
            arima_vals = ARIMA(close.values, order=(5,1,0)).fit().forecast(steps=252)
        except: arima_vals = None
        try:
            hw_vals = ExponentialSmoothing(close.values, trend='add', seasonal=None).fit().forecast(252)
        except: hw_vals = None
    results = []
    for name,days,tag in groups.get(horizon_choice, []):
        pred, conf = ensemble_forecast(current, close, days, (sector_pe_med, eps_for_anchor), tag, arima_vals, hw_vals)
        implied = (pred/current -1.0)*100 if pred and current>0 else None
        # decision
        eff = (implied or 0.0) * conf * (1.0 if (t.get('vol21') is None) else max(0.2,1.0 - t.get('vol21')*10))
        # compute combined
        if tag=='short': combined = 0.45*mom + 0.15*val_score + 0.4*(fund_score/100.0); buy_th = 3.0
        elif tag=='mid': combined = 0.25*mom + 0.35*val_score + 0.4*(fund_score/100.0); buy_th = 8.0
        else: combined = 0.1*mom + 0.5*val_score + 0.4*(fund_score/100.0); buy_th = 12.0
        score = combined*100.0
        if score>=80 and eff>buy_th*2: rec='STRONG BUY'; action='Buy now'; buy_bool=True
        elif score>=65 and eff>buy_th: rec='BUY'; action='Buy now'; buy_bool=True
        elif score>=55 and eff>buy_th*0.5: rec='CAUTIOUS BUY'; action='Phased buy'; buy_bool=True
        elif eff>0 and score>=45: rec='HOLD'; action='Hold if owned'; buy_bool=False
        elif eff<-8 or score<40: rec='SELL / AVOID'; action='Consider sell'; buy_bool=False
        else: rec='NO CLEAR SIGNAL'; action='Wait'; buy_bool=False
        # own guidance
        own_guid = ''
        if own and purchase_price.strip()!='':
            try:
                pp = float(purchase_price); pl = (current/pp -1.0)*100; own_guid = f'Your P/L: {pl:.2f}%. {action}'
            except: own_guid = action
        else: own_guid = action
        # concise commentary
        if rec in ('STRONG BUY','BUY'): comment='Good fundamentals and model upside.'
        elif rec=='CAUTIOUS BUY': comment='Partial buy suggested; watch volatility.'
        elif rec=='HOLD': comment='Neutral — hold existing position.'
        elif rec=='SELL / AVOID': comment='Weak outlook — consider reducing exposure.'
        else: comment='Mixed signals.'
        results.append({'horizon':name,'predicted':pred,'implied':implied,'rec':rec,'confidence':conf,'action':own_guid,'comment':comment,'hold_months':hold_sugg.get(tag,0)})
    # Display compact UI
    st.success(f'Resolved: {used} | Current price: ₹{current:.2f}')
    rows = []
    for r in results:
        rows.append({'Horizon':r['horizon'],'Current (₹)':f'₹{current:.2f}','Predicted (₹)':(f'₹{r['predicted']:.2f}' if r['predicted'] else 'N/A'),'Implied (%)':(f'{r['implied']:.2f}%' if r['implied'] else 'N/A'),'Recommendation':r['rec']})
    st.table(pd.DataFrame(rows))
    # top-line guidance
    top = max(results, key=lambda x: (x['implied'] or 0.0)*(x['confidence'] or 0.3))
    st.markdown('## Quick recommendation (selected group)')
    st.markdown(f"**{top['horizon']}** — **{top['rec']}** (Confidence {top['confidence']:.2f})")
    st.write(top['comment']); st.write(top['action']); st.write(f"Suggested hold: ~{int(top['hold_months'])} months") 
    st.info('Output simplified for beginner users. For deeper diagnostics add FMP API key. Not financial advice.')
