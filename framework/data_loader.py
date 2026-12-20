from pathlib import Path
import numpy as np
import pandas as pd

COLUMNS = ['Timestamp', 'Open', 'High', 'Low', 'Close', 'Volume']

def load_data(path: Path, historical_days: int | None = 365):
    df = pd.read_csv(path, usecols=COLUMNS, dtype={c:'float64' for c in COLUMNS})[COLUMNS]
    if df.empty or not np.isfinite(df.to_numpy()).all():
        raise ValueError('Empty dataset or non-finite values')
    ts = df.Timestamp.to_numpy()
    if np.any(ts != np.floor(ts)) or np.any(ts % 60):
        raise ValueError('Expected integer Unix timestamps on minute boundaries')
    df['Timestamp'] = df.Timestamp.astype('int64')
    if df.Timestamp.duplicated().any() or not df.Timestamp.is_monotonic_increasing:
        raise ValueError('Duplicate or unordered timestamps; inspect source before repairing')
    if (df[['Open','High','Low','Close']] <= 0).any().any() or (df.Volume < 0).any():
        raise ValueError('Nonpositive prices or negative volume')
    if ((df.High < df[['Open','Close','Low']].max(axis=1)) | (df.Low > df[['Open','Close','High']].min(axis=1))).any():
        raise ValueError('Invalid OHLC relationships')
    if historical_days is not None:
        df = df.loc[df.Timestamp > df.Timestamp.iloc[-1] - historical_days*86400].copy()
    df = df.reset_index(drop=True)
    gaps = df.Timestamp.diff().dropna()
    if (gaps != 60).any():
        raise ValueError(f'Selected window contains {(gaps != 60).sum()} irregular intervals; do not shift labels across gaps')
    df['Datetime'] = pd.to_datetime(df.Timestamp, unit='s', utc=True)
    return df

def inspect_data(df):
    change = df.Close.diff().dropna()
    return {'rows':len(df), 'start_utc':str(df.Datetime.iloc[0]), 'end_utc':str(df.Datetime.iloc[-1]), 'zero_volume':int((df.Volume==0).sum()), 'close_min':float(df.Close.min()), 'close_max':float(df.Close.max()), 'one_minute_persistence_mae':float(change.abs().mean()), 'up':int((change>0).sum()), 'down':int((change<0).sum()), 'flat':int((change==0).sum())}
