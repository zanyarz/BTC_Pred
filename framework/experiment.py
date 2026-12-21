from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import platform
import re
import unicodedata
import sys
import time
import uuid
import numpy as np
import pandas as pd
from framework.logger import create_logger, close_logger

def utc():
    return datetime.now(timezone.utc).isoformat()

def experiment_slug(name):
    if not name or not name.strip(): return ''
    slug = re.sub(r'[^A-Za-z0-9_-]+', '_', unicodedata.normalize('NFKD', name).encode('ascii', 'ignore').decode()).strip('_-')[:64].rstrip('_-')
    return slug or 'experiment'

class Experiment:
    profile_name = None
    profile_yaml = None
    def __init__(self, cfg, prepare, root, train=False, exp_name=None, resume_id=None):
        self.cfg = cfg
        self.prepare = prepare
        self.train = train
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
        self.id = f'{stamp}_{cfg.feature_set}_{cfg.normalization}_{uuid.uuid4().hex[:8]}'
        self.exp_name = exp_name.strip() if exp_name else None
        slug = experiment_slug(self.exp_name)
        if slug:
            self.id = f'{stamp}_{slug}_{cfg.feature_set}_{cfg.normalization}_{uuid.uuid4().hex[:8]}'
        if resume_id is not None:
            self.id = resume_id
        self.resume_id = resume_id
        self.path = Path(root) / self.id
        if resume_id is None: self.path.mkdir(parents=True, exist_ok=False)
        elif not self.path.is_dir(): raise ValueError("Missing recovery directory")
        self.logger = create_logger(self.path / 'experiment.log', self.id)
        self.started = utc()
        self.clock = time.monotonic()
    def save(self, name, data):
        path = self.path / name
        tmp = path.with_suffix(path.suffix + '.tmp')
        tmp.write_text(json.dumps(data, indent=2, default=str, allow_nan=False) + '\n', encoding='utf-8')
        tmp.replace(path)
    def __enter__(self):
        self.save('status.json', {'status':'running','started_utc':self.started})
        if self.resume_id is not None:
            self.logger.info('Resuming experiment %s', self.path)
            return self
        self.save('config.json', {'framework_version':'8.6','config_profile':self.profile_name,'train':self.train,'experiment_id':self.id,'prepare':self.prepare, 'exp_name':self.exp_name, **asdict(self.cfg)})
        if self.profile_yaml is not None:
            (self.path / 'config_source.yaml').write_text(self.profile_yaml, encoding='utf-8')
        self.save('environment.json', {'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'pandas':pd.__version__})
        self.logger.info('Experiment %s', self.path)
        return self
    def fingerprint(self):
        path = self.cfg.data_path.resolve()
        before = path.stat()
        digest = hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(1024*1024), b''): digest.update(chunk)
        after = path.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns): raise RuntimeError('Dataset changed during hashing')
        self.save('data_source.json', {'path':str(path),'bytes':after.st_size,'mtime_ns':after.st_mtime_ns,'sha256':digest.hexdigest()})
        return after.st_size, after.st_mtime_ns
    def __exit__(self, typ, value, tb):
        status = 'completed' if typ is None else ('interrupted' if issubclass(typ,KeyboardInterrupt) else 'failed')
        if typ is KeyboardInterrupt: self.logger.info('Interrupted by user; saved artifacts retained')
        elif typ is not None: self.logger.error('Experiment %s',status,exc_info=(typ,value,tb))
        elapsed = time.monotonic()-self.clock
        self.save('status.json', {'status':status,'started_utc':self.started,'finished_utc':utc(),'elapsed_seconds':elapsed,'error':str(value) if value else None})
        self.logger.info('Status: %s | %.2f seconds',status,elapsed)
        close_logger(self.logger)
        return False
