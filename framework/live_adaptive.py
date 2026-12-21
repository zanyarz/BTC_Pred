"""Adaptive individual live inference, using the existing live loop."""
from framework.live import run_live

def run_live_adaptive(*args,rl_settings,**kwargs):
    return run_live(*args,rl_settings=rl_settings,**kwargs)
