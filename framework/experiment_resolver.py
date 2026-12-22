"""Resolve experiment references and restore saved settings without loading TensorFlow."""
from pathlib import Path
from framework.experiment_paths import folders
from framework.registry import read, SUITE_REPORT_DIR


def resolve(root, reference, required=None):
    root = Path(root).resolve()
    ref = str(reference).strip()
    if not ref:
        raise ValueError('Experiment reference is empty')
    p = Path(ref).expanduser()
    candidates = list(folders(root))
    if p.name != ref or p.is_absolute():
        matches = [p.resolve()] if p.is_dir() else []
    elif any(p.name == ref for p in candidates):
        matches = [p.resolve() for p in candidates if p.name == ref]
    else:
        matches = sorted(p.resolve() for p in candidates if p.is_dir() and p.name.endswith('_' + ref))
    if len(matches) != 1:
        raise ValueError('Unknown experiment: '+ref if not matches else 'Ambiguous experiment: '+', '.join(p.name for p in matches))
    folder = matches[0]
    if folder.name == SUITE_REPORT_DIR:
        raise ValueError("Reserved suite report directory is not an experiment")
    if folder not in {p.resolve() for p in candidates}:
        raise ValueError('Experiment must belong to --experiment-dir: '+str(root))
    if required and not (folder / required).is_file():
        raise ValueError(f'{folder.name} is not a compatible experiment ({required} missing)')
    return folder


def restore_online(args, explicit):
    folder = resolve(args.experiment_dir, args.online_resume, 'online_latest.json')
    settings = read(folder/'online_config.json')
    ids = [e['id'] for e in settings['experts']]
    individual = settings['method'] == 'individual'
    def restore(key, value):
        if key in explicit and getattr(args,key) != value:
            raise ValueError(f'Recovery conflict: --{key.replace("_","-")} must match saved value {value}')
        setattr(args,key,value)
    restore('live_online',individual); restore('live_ensemble_online',not individual)
    for key, saved in [('online_method','online_method'),('online_learning_rate','lr'),('online_interval','interval'),('online_scope','scope'),('horizon','horizon'),('calibration_window','window'),('calibration_minimum','minimum')]:
        restore(key,settings[saved])
    from framework.online_scheduler import DEFAULTS
    for key,default in DEFAULTS.items(): restore(key,settings.get(key,default))
    restore('ensemble_method',None if individual else settings['method']); restore('ensemble_strategy',settings['strategy'])
    restore('model_id',ids[0] if individual else None); restore('ensemble_models',None if individual else ids)
    all_history = [d for i,d in zip(ids,settings['days']) if not read(resolve(args.experiment_dir,i,'model.keras')/'config.json')['historical_days']]
    if all_history:
        if len(set(all_history)) != 1: raise ValueError('Inconsistent saved all-history windows')
        restore('online_days',all_history[0])
    args.online_resume=folder.name
    return settings
