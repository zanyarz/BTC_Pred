"""Adaptive ensemble online inference and learning."""
from framework.online_learning import run_online

def run_live_ensemble_adaptive(experts,horizon,run,args,method,strategy):
    return run_online(experts,horizon,run,args,method,strategy)
