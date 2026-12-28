from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import platform
import re
import unicodedata
import sys
import time
import numpy as np
import pandas as pd
from framework.experiment_paths import CATEGORIES, folders, allocation_lock
from framework.logger import create_logger, close_logger

def utc():
    return datetime.now(timezone.utc).isoformat()

def experiment_slug(name):
    if not name or not name.strip(): return ''
    slug = re.sub(r'[^A-Za-z0-9_-]+', '_', unicodedata.normalize('NFKD', name).encode('ascii', 'ignore').decode()).strip('_-')[:64].rstrip('_-')
    return slug or 'experiment'

def allocate_id(root, stem, *, continuation=False, report=False, global_root=None):
    """Reserve a name atomically; never overwrite an existing experiment."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    prefix = stem + ('_r' if continuation else '_')
    pattern = re.compile(re.escape(prefix) + r'(\d+)(?:_.*)?' if report else re.escape(prefix) + r'(\d+)')
    numbers = []
    for entry in (folders(global_root) if global_root is not None else root.iterdir()):
        match = pattern.fullmatch(entry.name)
        if match: numbers.append(int(match[1]))
    number = max(numbers, default=0) + 1
    while True:
        name = prefix + str(number).zfill(2 if continuation else 3)
        try:
            if report:
                with (root / (name + '_reservation')).open('x'): pass
            else:
                (root / name).mkdir()
            return name
        except FileExistsError:
            number += 1


class Experiment:
    profile_name = None
    profile_yaml = None
    def __init__(self, cfg, prepare, root, train=False, exp_name=None, resume_id=None, parent_id=None, category=None):
        self.cfg = cfg
        self.prepare = prepare
        self.train = train
        self.exp_name = exp_name.strip() if exp_name else None
        self.resume_id = resume_id
        self.parent_id = parent_id
        self.lineage_id = None
        from framework.experiment_resolver import resolve
        base = Path(root)
        if category is not None and category not in CATEGORIES: raise ValueError("Unknown experiment category")
        destination = base / category if category else base
        if resume_id is not None:
            self.id = resume_id
            existing = resolve(base, resume_id)
            self.id = existing.name
            destination = existing.parent
            config_path = existing / 'config.json'
            if config_path.is_file():
                saved = json.loads(config_path.read_text())
                self.exp_name = saved.get('exp_name') or self.id
                self.lineage_id = saved.get('lineage_id')
                self.parent_id = saved.get('parent_id')
            else:
                self.exp_name = self.id
        elif parent_id is not None:
            parent = resolve(base, parent_id)
            destination = parent.parent
            saved = json.loads((parent / 'config.json').read_text())
            self.lineage_id = saved.get('lineage_id') or parent_id
            # Legacy roots keep their identity in metadata, not in the new name.
            if re.match(r'^\d{8}T\d{6}_', self.lineage_id):
                label = experiment_slug(saved.get('exp_name') or saved.get('config_profile')) or 'train'
                self.lineage_id = label + '_legacy_' + hashlib.sha256(self.lineage_id.encode()).hexdigest()[:8]
            with allocation_lock(base):
                self.id = allocate_id(destination, self.lineage_id, continuation=True, global_root=base if category else None)
        else:
            slug = experiment_slug(self.exp_name) or (experiment_slug(self.profile_name) if train else '') or ('train' if train else 'prepare' if prepare else 'inspect')
            with allocation_lock(base):
                self.id = allocate_id(destination, slug, global_root=base if category else None)
            self.lineage_id = self.id
        self.path = destination / self.id
        if not self.path.is_dir(): raise ValueError("Missing recovery directory")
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
        self.save('config.json', {'framework_version':'12.6','config_profile':self.profile_name,'train':self.train,'experiment_id':self.id,'prepare':self.prepare, 'exp_name':self.exp_name, 'lineage_id':self.lineage_id, 'parent_id':self.parent_id, 'created_utc':self.started, **asdict(self.cfg)})
        if self.profile_yaml is not None:
            (self.path / 'config_source.yaml').write_text(self.profile_yaml, encoding='utf-8')
        self.save('environment.json', {'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'pandas':pd.__version__})
        self.logger.info('Experiment %s', self.path)
        return self
    def refresh_training_dataset(self, buffer_minutes, *, updater=None):
        """Refresh inside the training revision; retain both dataset fingerprints."""
        if updater is None:
            from framework.data_updater import update_dataset
            updater = update_dataset
        # Keep source provenance even if the update fails partway through.
        self.fingerprint()
        self.save('dataset_update_source.json', json.loads((self.path / 'data_source.json').read_text()))
        updated = updater(self.cfg.data_path, self, buffer_minutes).resolve()
        self.cfg = replace(self.cfg, data_path=updated)
        metadata = json.loads((self.path / 'config.json').read_text())
        metadata['data_path'] = str(updated)
        self.save('config.json', metadata)
        return self.cfg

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
