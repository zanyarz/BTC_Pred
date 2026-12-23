"""Local Bitstamp synchronization; inspired by supplied dataset updater.
Original CSV is never modified. Each update creates a separate snapshot.
"""
import csv
import hashlib
import os
import tempfile
import time
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from framework.data_loader import COLUMNS, load_data


def fetch(start, end):
    import requests
    for attempt in range(3):
        try:
            r = requests.get('https://www.bitstamp.net/api/v2/ohlc/btcusd/', params={'step':60,'start':start,'end':end,'limit':1000,'exclude_current_candle':'true'}, timeout=60)
            r.raise_for_status()
            return r.json()['data']['ohlc']
        except (requests.RequestException, ValueError, KeyError):
            if attempt == 2: raise
            time.sleep(2**attempt)


def update_dataset(source, run, buffer_minutes=10, fetcher=fetch, now=None, *, source_fingerprint=None, source_sha256=None):
    source = Path(source).resolve()
    fingerprint = run.fingerprint() if source_fingerprint is None else source_fingerprint
    df = load_data(source, None)
    last = int(df.Timestamp.iloc[-1]); del df
    cutoff = (int(time.time() if now is None else now)//60-buffer_minutes-1)*60
    report = {'source':str(source),'last_timestamp':last,'cutoff':cutoff,'added':0}
    if cutoff <= last:
        run.save('dataset_update.json', report); run.logger.info('Dataset already current'); return source
    rows=[]
    for start in range(last+60, cutoff+1, 999*60):
        end=min(start+998*60,cutoff)
        raw=fetcher(start,end)
        chunk=pd.DataFrame(raw).rename(columns={c.lower():c for c in COLUMNS})[COLUMNS].apply(pd.to_numeric,errors='raise')
        chunk=chunk.loc[chunk.Timestamp.between(start,end)].sort_values('Timestamp')
        if not np.array_equal(chunk.Timestamp.to_numpy(),np.arange(start,end+1,60)):
            raise ValueError(f'Missing or duplicate candles in {start}..{end}; original retained')
        if not np.isfinite(chunk.to_numpy()).all() or (chunk[COLUMNS[1:5]]<=0).any().any() or (chunk.Volume<0).any() or (chunk.High<chunk[['Open','Low','Close']].max(axis=1)).any() or (chunk.Low>chunk[['Open','High','Close']].min(axis=1)).any():
            raise ValueError('Invalid fetched OHLCV')
        chunk['Timestamp']=chunk.Timestamp.astype('int64'); rows.append(chunk)
        run.logger.info('Fetched %d candles through %s',len(chunk),datetime.fromtimestamp(end,timezone.utc))
        if end<cutoff: time.sleep(1)
    new=pd.concat(rows,ignore_index=True)
    root=source.parent
    while root.name == 'snapshots': root=root.parent
    dest=root/'snapshots'/f'btcusd_1-min_{cutoff}_{run.id}.csv'; dest.parent.mkdir(exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=dest.parent,suffix='.tmp'); os.close(fd)
    try:
        digest=hashlib.sha256()
        with source.open('rb') as inp, open(tmp,'wb') as out:
            tail=b''
            for block in iter(lambda:inp.read(1024*1024),b''):
                digest.update(block); out.write(block); tail=block[-1:]
            if tail!=b'\n': out.write(b'\n')
        if digest.hexdigest()!=(source_sha256 if source_sha256 is not None else __import__('json').loads((run.path/'data_source.json').read_text())['sha256']) or fingerprint!=(source.stat().st_size,source.stat().st_mtime_ns):
            raise RuntimeError('Source changed during update')
        with open(tmp,'a',newline='') as out:
            new.to_csv(out,index=False,header=False); out.flush(); os.fsync(out.fileno())
        # Experiment IDs are local to their experiment root. Publish without overwrite.
        base = dest
        number = 1
        while True:
            try:
                os.link(tmp, dest)
                break
            except FileExistsError:
                number += 1
                dest = base.with_name(f'{base.stem}_{number:03d}{base.suffix}')
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    report.update(added=len(new),snapshot=str(dest),last_timestamp_after=cutoff)
    run.save('dataset_update.json',report); run.logger.info('Snapshot saved: %s',dest)
    return dest
