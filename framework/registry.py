"""Discover completed experiment models; never overwrite a parent model."""
import hashlib
import json
import math
from pathlib import Path
from framework.experiment_paths import folders

SUITE_REPORT_DIR = "_suites"

KEYS = ('feature_set','target','normalization','horizon','heads','key_dim','blocks','ff_dim','activation','activation_res','historical_days','train_fraction','validation_fraction')

def read(path):
    return json.loads(path.read_text())

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def creation_key(folder):
    try:
        config = read(folder / 'config.json')
        stamp = config.get('created_utc') or read(folder / 'status.json').get('started_utc', '')
        return (stamp, folder.name)
    except (OSError, ValueError, TypeError):
        return ('', folder.name)


def discover(root, cfg, resume=False):
    found=[]
    for folder in sorted({p for p in folders(root) if (p/'model.keras').is_file() or (resume and (p/'training_state.json').is_file())}, key=creation_key, reverse=True):
        if folder.name == SUITE_REPORT_DIR: continue
        try:
            config=read(folder/'config.json')
            status = read(folder/'status.json')['status']
            if status != 'completed' and not (resume and status in ('interrupted', 'failed') and (folder/'training_state.json').is_file()): continue
            if status != 'completed':
                hashes = read(folder/'training_state.json')['sha256']
                if set(hashes) != {'latest.keras', 'best.keras', 'training_history.csv'}: continue
                if any(digest(folder/k) != v for k,v in hashes.items()): continue
            if config['model'] != cfg.model: continue
            if config.get('lookback',1)!=getattr(cfg,'lookback',1): continue
            if config.get('loss','mse') != cfg.loss: continue
            if any(config[k]!=getattr(cfg,k) for k in KEYS): continue
            meta=read(folder/'preprocessing.json'); scaling=read(folder/'target_scaling.json')
            if meta.get('lookback',1)!=getattr(cfg,'lookback',1): continue
            n=len(meta['features'])
            if not n or len(meta['center'])!=n or len(meta['scale'])!=n: continue
            if not all(math.isfinite(v) for v in meta['center']+meta['scale']): continue
            if min(meta['scale'])<=0 or not math.isfinite(scaling['scale']) or scaling['scale']<=0 or not math.isfinite(scaling['center']): continue
            if any(meta[k]!=getattr(cfg,k) for k in ('target','normalization','horizon')) or scaling['target']!=cfg.target: continue
            manifest=folder/'model_manifest.json'
            if manifest.exists():
                if any(digest(folder/k)!=v for k,v in read(manifest)['sha256'].items()): continue
            found.append(folder)
        except (OSError, ValueError, KeyError, TypeError): continue
    return found

def manifest(run):
    names=('model.keras','preprocessing.json','target_scaling.json','config.json','data_source.json','partitions.json')
    run.save('model_manifest.json', {'sha256':{n:digest(run.path/n) for n in names}})
