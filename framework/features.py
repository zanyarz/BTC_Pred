import numpy as np
import pandas as pd


def make_features(df, feature_set='relative'):
    o,h,l,c,v = (df[k] for k in ['Open','High','Low','Close','Volume'])
    if feature_set == 'basic':
        return df[['Open','High','Low','Close','Volume']].copy()
    r = np.log(c).diff()
    f = pd.DataFrame({'return_1':r,'body':(c-o)/o,'range':(h-l)/o,
        'upper_wick':(h-np.maximum(o,c))/o,'lower_wick':(np.minimum(o,c)-l)/o,
        'log_volume':np.log1p(v),'relative_volume':v/(v.rolling(20).mean()+1e-12)})
    if feature_set in ('relative', 'relative_price'):
        if feature_set == 'relative_price':
            f['close_price'] = c
        return f
    if feature_set not in ('extended', 'extended_price'): raise ValueError('Unknown feature set')
    for w in (5,15,30,60):
        f[f'return_{w}'] = np.log(c/c.shift(w))
        f[f'volatility_{w}'] = r.rolling(w).std()
    macd = c.ewm(span=12,adjust=False,min_periods=12).mean()-c.ewm(span=26,adjust=False,min_periods=26).mean()
    f['macd_relative']=macd/c
    f['macd_hist_relative']=(macd-macd.ewm(span=9,adjust=False,min_periods=9).mean())/c
    d=c.diff(); gain=d.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean(); loss=(-d.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    f['rsi']=(gain/(gain+loss).replace(0,np.nan)).where(gain+loss!=0,.5)
    mean=c.rolling(20).mean(); std=c.rolling(20).std()
    f['bollinger_position']=((c-mean)/(2*std).replace(0,np.nan)).where(std!=0,0)
    f['bollinger_width']=4*std/mean
    if feature_set == 'extended_price':
        f['close_price'] = c
    return f
