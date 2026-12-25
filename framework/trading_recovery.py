"""Trading-specific state on top of Experiment.save and experiment resolution."""
import json
import shutil
import uuid
from pathlib import Path
import numpy as np
from framework.registry import read, digest


NEW_DEFAULTS=dict(live_poll_seconds=5,rl_gamma=.95,rl_state_threshold=.001,candle_grace_seconds=5,trading_feature_warmup=300,analytics_dashboard=False,live_price_provider='Coinbase')

def configure(run,args,kind,experts=(),cfg=None):
    keys=('rl_trade_minutes','rl_fee_bps','rl_slippage_bps','rl_funding_bps','rl_drawdown_limit','rl_episodes','rl_alpha','rl_epsilon','seed','days','live_limit','no_live_plot','rl_config','deep_input_mode')
    settings={k:getattr(args,k) for k in keys if hasattr(args,k)}
    settings.update({k:getattr(args,k,v) for k,v in NEW_DEFAULTS.items()})
    value=dict(kind=kind,args=settings,experts=[e.identity for e in experts],cfg=cfg)
    path=run.path/'trading_recovery.json'
    if path.exists():
        original=read(path)
        original['args']={**NEW_DEFAULTS,**original['args']}
        # Duration is an invocation control, not a checkpoint identity.
        for obj in (original,value): obj['args'].pop('live_limit',None)
        if original!=value: raise ValueError('Trading recovery settings mismatch')
    else: run.save(path.name,value)


def checkpoint(run,agent,state,deep=False):
    root=run.path/'trading_snapshots'; root.mkdir(exist_ok=True)
    name=uuid.uuid4().hex; tmp=root/(name+'.tmp'); tmp.mkdir()
    try:
        if deep:
            agent.model.save(tmp/'model.keras'); agent.target.save(tmp/'target.keras')
            rows=list(agent.replay)
            np.savez_compressed(tmp/'replay.npz',**(dict(zip(('states','actions','rewards','next_states','done'),map(np.asarray,zip(*rows)))) if rows else {}))
            state=dict(state,agent=dict(steps=agent.steps,updates=agent.updates,rng=agent.rng.bit_generator.state,lr_controller=agent.lr_state()))
        else: state=dict(state,agent=agent.dump())
        state["csv_sizes"]={name:(run.path/name).stat().st_size if (run.path/name).exists() else 0 for name in (("trading_scores.csv","trading_gaps.csv") if "accounts" in state else ("deep_rl_training.csv",))}
        (tmp/'state.json').write_text(json.dumps(state,allow_nan=False))
        tmp.rename(root/name)
        pointer=run.path/'trading_latest.json'; previous=read(pointer)['generation'] if pointer.exists() else None
        run.save(pointer.name,dict(generation=name,previous=previous))
        for p in root.iterdir():
            if p.is_dir() and p.name not in (name,previous): shutil.rmtree(p)
    finally:
        if tmp.exists(): shutil.rmtree(tmp)


def restore(run,agent=None):
    pointer=run.path/'trading_latest.json'
    if not pointer.exists(): return None
    folder=run.path/'trading_snapshots'/read(pointer)['generation']; state=read(folder/'state.json')
    sizes=dict(state.get("csv_sizes",{}))
    if "accounts" in state: sizes.setdefault("trading_gaps.csv",0)
    for name,size in sizes.items():
        path=run.path/name
        if path.exists():
            if path.stat().st_size<size: raise ValueError("Trading log shorter than checkpoint")
            with path.open("r+b") as f: f.truncate(size)
        elif size: raise ValueError("Missing committed trading log")
    if agent is not None:
        from tensorflow import keras
        if agent.cfg['model'] != 'dqn_dense':
            from architectures import attention_unified  # register custom layers
        agent.model=keras.models.load_model(folder/'model.keras'); agent.target=keras.models.load_model(folder/'target.keras',compile=False)
        agent.bind_training()
        saved=state['agent']; agent.steps=saved['steps']; agent.updates=saved['updates']; agent.rng.bit_generator.state=saved['rng']
        agent.restore_lr(saved.get('lr_controller'))
        with np.load(folder/'replay.npz',allow_pickle=False) as r:
            if r.files: agent.replay.extend(zip(*(r[k] for k in ('states','actions','rewards','next_states','done'))))
    return state


def recover(root,folder,args,profile,limit_override=False):
    from framework.experiment import Experiment
    from framework.live_ensemble import discover_experts
    saved=read(folder/'trading_recovery.json')
    for k,v in {**NEW_DEFAULTS,**saved['args']}.items():
        if k!='live_limit' or not limit_override: setattr(args,k,v)
    if args.live_limit<0: raise ValueError('Invalid live limit')
    experts=[]
    if saved['experts']:
        lookup={e.id:e for e in discover_experts(root)}
        for identity in saved['experts']:
            e=lookup[identity['id']]
            if e.identity!=identity: raise ValueError('Trading expert identity mismatch')
            experts.append(e)
    kind=saved['kind']
    if kind not in ('online_classical','online_deep'): raise ValueError('Not an online trading session')
    if not (folder/'trading_latest.json').exists(): raise ValueError('No committed trading checkpoint')
    with Experiment(profile,False,root,resume_id=folder.name) as run:
        from framework.online_trading_policy import run_online_trading
        run_online_trading(run,args,experts,saved['cfg'])
