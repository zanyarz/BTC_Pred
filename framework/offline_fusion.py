"""Build stacking data from frozen experts' reserved historical test windows."""
from framework.device import device_call, device_scope, on_device, model_inputs
from pathlib import Path
import numpy as np
import pandas as pd
from framework.registry import read, digest
from framework.data_loader import load_data
from framework.dataset import prepare_dataset, reconstruct, price_output


def split_rows(frame, horizon):
    frame = frame.sort_index()
    if not frame.index.is_unique or horizon < 1:
        raise ValueError('Invalid fusion timestamps or horizon')
    cut = int(len(frame)*.8)
    if not 0 < cut < len(frame):
        raise ValueError('Insufficient common held-out fusion observations')
    val = frame.iloc[cut:]
    train = frame.iloc[:cut]
    train = train[train.index + 60*horizon < val.index[0]]
    if len(train)<100 or len(val)<30:
        raise ValueError('Need 100 training and 30 validation rows after purge; use more common held-out history')
    def arrays(d):
        c = d.current.to_numpy()
        return d.filter(regex=r'^expert_').to_numpy()/c[:,None]-1, d.actual.to_numpy()/c-1, c
    return arrays(train), arrays(val)


def build_predict_fn(model, input_shape):
    """Compile one inference graph with a flexible batch dimension."""
    import tensorflow as tf

    @tf.function(input_signature=[tf.TensorSpec(
        shape=(None, *input_shape), dtype=tf.float32)])
    def predict_fn(x):
        with device_scope('historical inference'):
            return model(model_inputs(model, x), training=False)

    return predict_fn


def predict_batches(model, x, batch_size=256):
    """Preserve historical row order and bound inference batch memory."""
    x = np.asarray(x, dtype=np.float32)
    if len(x) == 0 or batch_size < 1:
        raise ValueError('Need nonempty prediction inputs and positive batch size')
    predict_fn = build_predict_fn(model, x.shape[1:])
    return np.concatenate([
        np.asarray(device_call('historical inference', predict_fn, x[start:start+batch_size]))
        for start in range(0, len(x), batch_size)
    ], axis=0)


def heldout_rows(root, experts, horizon):
    joined = None
    sources = []
    cache = {}
    for i, e in enumerate(experts):
        from framework.experiment_resolver import resolve
        folder = resolve(root,e.id)
        source = read(folder/'data_source.json')
        path = Path(source['path'])
        if not path.is_file():
            raise ValueError(f'Original snapshot unavailable: {path}')
        key = (path, source['sha256'], e.cfg.historical_days)
        if key not in cache:
            before = path.stat()
            if digest(path)!=source['sha256']:
                raise ValueError(f'Original snapshot hash mismatch: {path}')
            df = load_data(path, e.cfg.historical_days)
            after = path.stat()
            if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
                raise ValueError('Snapshot changed during reading')
            cache[key] = df
        df = cache[key]
        parts, _ = prepare_dataset(df,e.cfg,e.meta)
        p = parts['test']
        saved = read(folder/'partitions.json')['test']
        if list(p.X.shape)!=saved['shape'] or int(p.issue_time[0])!=saved['first_issue'] or int(p.target_time[-1])!=saved['last_target']:
            raise ValueError(f'Held-out partition mismatch: {e.id}')
        raw = price_output(predict_batches(e.model, p.X, batch_size=256))
        if len(raw)!=len(p.current):
            raise ValueError('Unexpected expert output shape')
        pred = reconstruct(p.current,raw*e.scale['scale']+e.scale['center'],e.cfg.target)
        prices = pd.Series(df.Close.to_numpy(),index=df.Timestamp.to_numpy()+60)
        actual = prices.reindex(p.issue_time+60*horizon).to_numpy()
        f = pd.DataFrame({'current':p.current,'actual':actual,f'expert_{i}':pred},index=p.issue_time)
        f = f[np.isfinite(f).all(axis=1)&(f>0).all(axis=1)]
        if joined is None:
            joined = f
        else:
            common = joined.index.intersection(f.index)
            if not np.allclose(joined.loc[common,['current','actual']],f.loc[common,['current','actual']],rtol=0,atol=1e-8):
                raise ValueError('Expert snapshots disagree on common prices')
            joined = joined.join(f[[f'expert_{i}']],how='inner')
        sources.append(dict(id=e.id,sha256=source['sha256'],partition='test'))
    if joined is None or joined.empty:
        raise ValueError('No common held-out expert predictions')
    return joined, sources


def offline_rows(root, experts, horizon, run):
    joined, sources = heldout_rows(root, experts, horizon)
    result = split_rows(joined,horizon)
    run.save('fusion_data.json',dict(source='offline_reserved_base_test',experts=sources,horizon=horizon,common_rows=len(joined),first_issue=int(joined.index.min()),last_issue=int(joined.index.max()),warning='Base test is repurposed for stacking; not an independent final test.'))
    joined.to_csv(run.path/'fusion_observations.csv',index_label='issue_utc')
    return result
