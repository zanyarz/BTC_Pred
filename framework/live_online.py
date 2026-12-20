from framework.online_learning import run_online

def run_live_online(expert,run,args):
    return run_online([expert],expert.cfg.horizon,run,args)
