"""Shared lazy architecture discovery, separated by learning objective."""
import importlib
from pathlib import Path


def list_models(deep_rl=False):
    folder = Path(__file__).resolve().parent.parent / 'architectures'
    return sorted(p.stem for p in folder.glob('*.py')
                  if p.is_file() and p.stem.isidentifier()
                  and not p.name.startswith('_')
                  and p.stem.startswith('dqn_') == deep_rl)


def get_builder(model_name, deep_rl=False):
    available = list_models(deep_rl)
    if model_name not in available:
        raise ValueError(f'Unknown model: {model_name}. Available models: {available}')
    module = importlib.import_module(f'architectures.{model_name}')
    builder = getattr(module, 'build_model', None)
    if not callable(builder):
        raise ValueError(f'{model_name} must define build_model(n_features, cfg)')
    return builder
