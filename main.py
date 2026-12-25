from framework.device import device_call, device_scope, on_device
import argparse
from datetime import datetime, timezone
import csv
import json
import sys
import shlex
import subprocess
import re
from pathlib import Path
from dataclasses import replace
from framework.data_selection import latest_dataset, model_dataset
from config import Config, ACTIVATIONS, MONITORS, load_config, parser_defaults
from framework.losses import LOSS_NAMES
from framework.data_loader import load_data, inspect_data
import math

def show_manual(interactive=False):
    """Display the external command reference without executing commands."""
    path = Path(__file__).resolve().parent / 'command_center.csv'
    try:
        with path.open(encoding='utf-8-sig', newline='') as source:
            reader = csv.DictReader(source)
            if not {'number', 'description', 'command'}.issubset(reader.fieldnames or []):
                raise ValueError('Expected number, description and command columns')
            rows = list(reader)
            if not rows or any(not all(row.get(k) for k in ('number', 'description', 'command')) for row in rows):
                raise ValueError('Manual contains missing entries')
        print('\nBTC OHLCV Framework — Command Center\n')
        for row in rows:
            print(f"{row['number']}. {row['description']}\n   {row['command']}\n")
        if interactive:
            return command_menu(rows)
        return True
    except (OSError, ValueError, csv.Error) as exc:
        print(f'Cannot display manual: {exc}', file=sys.stderr)
        return False


def command_menu(rows):
    """Run selected reference commands in a child process, never through a shell."""
    root = Path(__file__).resolve().parent
    choices = {row['number']: row for row in rows}
    while True:
        try:
            choice = input('Enter command number (0 = exit, m = show menu): ').strip().lower()
            if choice in ('0', 'q', 'quit', 'exit'):
                return True
            if choice == 'm':
                for row in rows:
                    print(f"{row['number']}. {row['description']}\n   {row['command']}\n")
                continue
            if choice not in choices:
                print('Invalid command number. Please try again.')
                continue
            row = choices[choice]
            argv = shlex.split(row['command'])
            if argv == ['conda', 'activate', 'tf-arm']:
                print('Run conda activate tf-arm in your terminal before starting the framework.')
                continue
            if argv in (['python', 'main.py'], ['python', 'main.py', '--manual']):
                print('You are already in the command center. Select m to display it again.')
                continue
            if any('EXPERIMENT_ID' in arg for arg in argv):
                identifier = input('Enter experiment ID: ').strip()
                if not identifier or identifier == 'EXPERIMENT_ID':
                    print('Invalid experiment ID.')
                    continue
                argv = [arg.replace('EXPERIMENT_ID', identifier) for arg in argv]
            if argv[0] == 'python':
                argv[0] = sys.executable
            elif argv[0] != 'conda':
                print('Unsupported command executable.')
                continue
            output = None
            if '>' in argv:
                if argv.count('>') != 1 or argv.index('>') != len(argv)-2:
                    print('Unsupported output redirection.')
                    continue
                output = argv[-1]
                if output not in ('requirements.txt', 'environment.yml', 'conda-lock-osx-arm64.txt'):
                    print('Unsupported output file.')
                    continue
                argv = argv[:-2]
            print(f"\nSelected {choice}: {row['description']}\n{shlex.join(argv)}")
            if input('Execute? [y/N]: ').strip().lower() not in ('y', 'yes'):
                continue
            try:
                if output:
                    result = subprocess.run(argv, cwd=root, capture_output=True, text=True)
                    if result.returncode == 0:
                        (root / output).write_text(result.stdout, encoding='utf-8')
                        print(f'Saved {output}')
                    if result.stderr:
                        print(result.stderr, file=sys.stderr)
                else:
                    result = subprocess.run(argv, cwd=root)
                print(f'Command finished (exit code {result.returncode}).\n')
            except OSError as exc:
                print(f'Cannot execute command: {exc}', file=sys.stderr)
        except EOFError:
            print()
            return True
        except KeyboardInterrupt:
            print('\nInterrupted. Returning to command center.')



def append_command_history():
    """Record each invocation, including failed or interrupted commands."""
    path = Path(__file__).resolve().parent / 'logs' / 'exp_cmds_log.txt'
    command = shlex.join(['python', 'main.py', *sys.argv[1:]])
    timestamp = datetime.now(timezone.utc).isoformat(timespec='seconds')
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a', encoding='utf-8') as stream:
            stream.write(f'\n# {timestamp} UTC invocation\n{command}\n')
    except OSError as exc:
        print(f'Warning: cannot append command history: {exc}', file=sys.stderr)


def write_suite_receipt(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(value, encoding='utf-8')
    tmp.replace(path)


if __name__ == '__main__':
    append_command_history()
    p = argparse.ArgumentParser(description='V11.7 BTC OHLCV research framework')
    p.add_argument('--live-adaptive', action='store_true')
    p.add_argument('--live-online-adaptive', action='store_true')
    p.add_argument('--live-ensemble-adaptive', action='store_true')
    p.add_argument('--live-rl-recover', dest='rl_resume', nargs="?", const="", help='Recover an adaptive RL or online trading session; omit ID to select')
    p.add_argument('--offline-trading-policy', action='store_true')
    p.add_argument('--offline-deep-trading-policy', action='store_true')
    p.add_argument('--online-trading-policy', action='store_true', help='Online tabular Q-learning paper trading')
    p.add_argument('--online-deep-trading-policy', action='store_true', help='Online Deep RL paper trading (Double DQN by default)')
    p.add_argument('--rl-config', default=None, help='Deep RL YAML profile or path; select interactively when omitted')
    p.add_argument('--deep-rl-episodes', type=int)
    p.add_argument('--deep-rl-learning-rate', type=float)
    p.add_argument('--rl-alpha', type=float, default=.1)
    p.add_argument('--rl-epsilon', type=float, default=.1)
    p.add_argument('--rl-cap', type=float, default=.002)
    p.add_argument('--rl-trade-minutes', type=int, default=None)
    p.add_argument('--rl-episodes', type=int, default=20)
    p.add_argument('--rl-fee-bps', type=float, default=5.)
    p.add_argument('--rl-slippage-bps', type=float, default=2.)
    p.add_argument('--rl-funding-bps', type=float, default=1.)
    p.add_argument('--rl-drawdown-limit', type=float, default=.1)
    p.add_argument('--live-online', action='store_true')
    p.add_argument('--live-ensemble-online', action='store_true')
    p.add_argument('--online-method', choices=('incremental','epoch'), default='incremental')
    p.add_argument('--online-learning-rate', type=float, default=1e-5)
    from framework.online_scheduler import DEFAULTS as lr_defaults, CHOICES as lr_choices
    for key,value in lr_defaults.items():
        p.add_argument('--'+key.replace('_','-'), default=value, type=type(value), **({'choices':lr_choices} if key=='online_lr_scheduler' else {}))
    p.add_argument('--online-interval', type=int)
    p.add_argument('--live-online-recover', dest='online_resume', nargs="?", const="", help="Recover online session; omit ID to select")
    p.add_argument('--online-scope', choices=('experts','fusion','both'))
    p.add_argument('--online-days', type=int)
    p.add_argument('--config', default='main', help='YAML profile name in configs/')
    p.add_argument('--data', type=Path, default=None, help="Override automatic dataset selection")
    p.add_argument('--days', type=int, default=365, help='0 selects full history')
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--features', choices=['basic','relative','extended','relative_price','extended_price'], default='relative')
    p.add_argument('--target', choices=['absolute','difference','return','log_return'], default='log_return')
    p.add_argument('--normalization', choices=['none','standard','robust'], default='standard')
    p.add_argument('--horizon', type=int, default=1)
    p.add_argument('--model', default=Config().model, help='Architecture name registered in framework/model.py')
    p.add_argument('--activation', choices=ACTIVATIONS, default=Config().activation, help='Dense activation (swish = SiLU)')
    p.add_argument('--activation-res', choices=ACTIVATIONS, default=Config().activation_res, help='Residual branch activation')
    p.add_argument('--exp-name', help='Experiment name; for suite recovery, exact suite ID or unique original name')
    p.add_argument('--suite-child-receipt', type=Path, help=argparse.SUPPRESS)
    p.add_argument('--experiment-dir', type=Path, default=Path(__file__).resolve().parent / 'experiments')
    p.add_argument('--train', action='store_true')
    p.add_argument('--epochs', type=int, default=Config().epochs)
    p.add_argument('--batch-size', type=int, default=Config().batch_size)
    p.add_argument('--checkpoint-monitor', choices=MONITORS, default=Config().checkpoint_monitor)
    p.add_argument('--lr-monitor', choices=MONITORS, default=Config().lr_monitor)
    p.add_argument('--early-stopping-monitor', choices=MONITORS, default=Config().early_stopping_monitor)
    p.add_argument('--patience', type=int, default=Config().patience)
    p.add_argument('--learning-rate', type=float, default=Config().learning_rate)
    p.add_argument('--loss', choices=LOSS_NAMES, default=Config().loss, help='Training objective for expert models; online sessions inherit saved expert losses')
    p.add_argument('--optimizer', choices=('adam','adamw'), type=str, default=Config().optimizer)
    p.add_argument('--weight-decay', type=float, default=Config().weight_decay)
    p.add_argument('--clipnorm', type=float, default=Config().clipnorm)
    p.add_argument('--lr-scheduler', choices=('none','plateau','cosine','reinforcement'), type=str, default=Config().lr_scheduler)
    p.add_argument('--lr-patience', type=int, default=Config().lr_patience)
    p.add_argument('--lr-factor', type=float, default=Config().lr_factor)
    p.add_argument('--min-lr', type=float, default=Config().min_lr)
    p.add_argument('--warmup-epochs', type=int, default=Config().warmup_epochs)
    p.add_argument('--seed', type=int, default=Config().seed)
    p.add_argument('--shuffle', action=argparse.BooleanOptionalAction, default=True)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--from-scratch', action='store_true')
    modes.add_argument('--load', action='store_true')
    modes.add_argument('--resume', action='store_true')
    p.add_argument('--evaluate', choices=['validation','test'], help='Evaluate saved model; test is reserved for final assessment')
    p.add_argument('--model-id', help='Select exact experiment ID; individual live modes prompt when omitted')
    p.add_argument('--update-data', action='store_true', help='Create updated immutable dataset snapshot')
    p.add_argument('--buffer-minutes', type=int, default=10)
    p.add_argument("--calibrate", action="store_true")
    p.add_argument("--calibration-window", type=int, default=60)
    p.add_argument("--calibration-minimum", type=int, default=12)
    p.add_argument("--plot", action="store_true", help="Open unified interactive evaluation dashboard")
    p.add_argument("--live", action="store_true")
    p.add_argument("--live-ensemble", action="store_true")
    p.add_argument("--ensemble-method", choices=("mean","learned"))
    p.add_argument("--ensemble-strategy", choices=("architectural","temporal","hybrid"))
    p.add_argument("--ensemble-models", nargs="+", help="Exact expert experiment IDs")
    p.add_argument("--no-live-plot", action="store_true")
    p.add_argument("--live-limit", type=int, default=0, help="Elapsed minutes for online trading; forecast count for live forecasting; 0 unlimited")
    p.add_argument("--live-recover", dest="live_resume", nargs="?", const="", help="Recover individual or ensemble live session; omit ID to select")
    p.add_argument('--suite', action='store_true')
    p.add_argument('--suite-resume', action='store_true', help='Select a saved suite and restore its plan; choose continuation or fine-tuning interactively')
    p.add_argument('--sift', action='store_true', help='Rank offline experiments and interactively retain the top 25, 50 or 75 percent')
    p.add_argument('--suite-configs', nargs='+', help='Compare YAML profiles in one validation suite')
    p.add_argument('--suite-features', nargs='+', choices=['basic','relative','extended','relative_price','extended_price'])
    p.add_argument('--suite-normalizations', nargs='+', choices=['none','standard','robust'])
    p.add_argument('--suite-seeds', nargs='+', type=int)
    p.add_argument('--suite-losses', nargs='+', choices=LOSS_NAMES, help='Compare selected losses in a fresh-model validation suite; defaults to configured loss')
    p.add_argument('--suite-calibrate', action='store_true')
    p.add_argument('--manual', action='store_true', help='Display command center; select commands interactively in a terminal')
    for key in ('heads','key_dim','blocks','ff_dim','train_fraction','validation_fraction'):
        p.add_argument('--'+key.replace('_','-'), type=type(getattr(Config(),key)))
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument('--config', default='main')
    pre.add_argument('--suite-configs', nargs='+')
    selected, _ = pre.parse_known_args()
    try:
        profile, raw_yaml = load_config(selected.suite_configs[0] if selected.suite_configs else selected.config)
        p.set_defaults(**parser_defaults(profile))
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    args = p.parse_args()
    if args.sift:
        # Sifting is an independent operation, not a training modifier.
        sift_parser = argparse.ArgumentParser(prog='main.py --sift')
        sift_parser.add_argument('--sift', action='store_true')
        sift_parser.add_argument('--experiment-dir', type=Path, default=Path(__file__).resolve().parent / 'experiments')
        sift_args = sift_parser.parse_args()
        from test_utils.test_mae_analysis import main as sift_main
        try:
            sift_main(sift_args.experiment_dir.resolve())
        except (KeyboardInterrupt, EOFError):
            print('\nCancelled.')
        sys.exit(0)
    if args.suite_resume and args.suite: p.error("Choose --suite or --suite-resume")
    args.suite = args.suite or args.suite_resume
    if args.suite_configs and any(x == "--config" or x.startswith("--config=") for x in sys.argv[1:]):
        p.error("Use either --config or --suite-configs, not both")
    from framework.recovery_selection import select_recovery
    recovery_options = [('live_resume','live','--live-recover'), ('online_resume','online','--live-online-recover'), ('rl_resume','rl','--live-rl-recover')]
    if sum(getattr(args, dest) is not None for dest, _, _ in recovery_options) > 1:
        p.error('Choose one recovery operation')
    for dest, kind, flag in recovery_options:
        if getattr(args, dest) == '':
            try: setattr(args, dest, select_recovery(args.experiment_dir, kind, flag))
            except ValueError as exc: p.error(str(exc))
            except (EOFError, KeyboardInterrupt): sys.exit(130)
    args.rl_settings=None
    modes=[args.live_adaptive,args.live_online_adaptive,args.live_ensemble_adaptive,args.offline_trading_policy,bool(args.rl_resume),args.offline_deep_trading_policy,args.online_trading_policy,args.online_deep_trading_policy]
    if sum(modes)>1: p.error('Choose one RL operation')
    if any(modes) and any((args.live,args.live_online,args.live_ensemble,args.live_ensemble_online,args.online_resume,args.live_resume,args.train,args.load,args.resume,args.from_scratch,args.evaluate,args.prepare,args.update_data,args.suite,args.plot,args.calibrate)): p.error('RL is a separate operation')
    if any(modes[:3]):
        args.rl_settings=dict(seed=args.seed,alpha=args.rl_alpha,epsilon=args.rl_epsilon,cap=args.rl_cap,threshold=args.rl_state_threshold)
        if args.live_online_adaptive or args.live_ensemble_adaptive: args.rl_settings['control_gamma']=args.rl_gamma
        from framework.rl_agent import ForecastPolicy
        try: ForecastPolicy(**{k:v for k,v in args.rl_settings.items() if k!='control_gamma'})
        except ValueError as exc: p.error(str(exc))
        args.live=args.live_adaptive; args.live_online=args.live_online_adaptive; args.live_ensemble_online=args.live_ensemble_adaptive
    if args.rl_resume:
        from framework.experiment_resolver import resolve
        from framework.registry import read
        try:
            folder=resolve(args.experiment_dir,args.rl_resume)
            if (folder/'trading_recovery.json').exists():
                from framework.trading_recovery import recover
                if any(t.startswith('--') and t.split('=')[0] not in ('--live-rl-recover','--experiment-dir','--live-limit') for t in sys.argv[1:]): raise ValueError('Trading recovery uses saved settings')
                recover(args.experiment_dir,folder,args,profile,limit_override=any(t.split('=')[0]=='--live-limit' for t in sys.argv[1:])); sys.exit(0)
            elif (folder/'online_config.json').exists():
                args.rl_settings=read(folder/'online_config.json')['rl_settings']; args.online_resume=folder.name
            else:
                args.rl_settings=read(folder/'live_state.json')['rl_settings']; args.live=True; args.live_resume=folder.name
        except (ValueError,OSError,KeyError) as exc: p.error(str(exc))

    if not args.suite and any((args.suite_configs, args.suite_features, args.suite_normalizations, args.suite_seeds, args.suite_losses, args.suite_calibrate)):
        p.error("Suite options require --suite")
    if args.suite and any((args.update_data, args.live_ensemble, args.live_online, args.live_ensemble_online, args.online_resume, args.live_resume)):
        p.error("--suite is a separate operation")
    from framework.experiment_resolver import resolve, restore_online
    explicit = {p._option_string_actions[token.split('=')[0]].dest for token in sys.argv[1:] if token.split('=')[0] in p._option_string_actions}
    # Profile decisions are scoped to their applicable operations; recovery uses saved IDs.
    if args.online_resume or args.live_resume:
        for key in ('model_id','ensemble_models','ensemble_method','ensemble_strategy','online_scope'):
            if key not in explicit: setattr(args,key,None)
    elif not (args.live_ensemble or args.live_ensemble_online or args.offline_deep_trading_policy or args.online_deep_trading_policy):
        for key in ('ensemble_models','ensemble_method','ensemble_strategy'):
            if key not in explicit: setattr(args,key,None)
    if not (args.live_ensemble_online or args.online_resume) and 'online_scope' not in explicit: args.online_scope=None
    if not any((args.live,args.live_online,args.load,args.resume,args.evaluate,args.offline_deep_trading_policy,args.online_deep_trading_policy,args.online_resume,args.live_resume)) and 'model_id' not in explicit: args.model_id=None
    try:
        if args.model_id: args.model_id=resolve(args.experiment_dir,args.model_id,None if args.resume else 'model.keras').name
        if args.ensemble_models: args.ensemble_models=[resolve(args.experiment_dir,i,'model.keras').name for i in args.ensemble_models]
        if args.online_resume:
            saved_online=restore_online(args,explicit)
            if saved_online.get('rl_settings') and not args.rl_settings: p.error('Use --live-rl-recover for adaptive sessions')
        if args.live_resume: args.live_resume=resolve(args.experiment_dir,args.live_resume,'live_state.json').name
    except (ValueError,OSError,KeyError) as exc: p.error(str(exc))
    from framework.experiment import Experiment
    Experiment.profile_name = args.config
    Experiment.profile_yaml = raw_yaml
    if args.manual:
        sys.exit(0 if show_manual(interactive=sys.stdin.isatty()) else 1)
    if len(sys.argv) == 1 and sys.stdin.isatty():
        try:
            if input('Show framework manual? [y/N]: ').strip().lower() in ('y', 'yes'):
                sys.exit(0 if show_manual(interactive=True) else 1)
        except (EOFError, KeyboardInterrupt):
            print()
            sys.exit(0)
    if any((args.offline_trading_policy,args.online_trading_policy,args.offline_deep_trading_policy,args.online_deep_trading_policy)):
        if args.rl_trade_minutes is None:
            if not sys.stdin.isatty(): p.error('Missing required configuration: rl_trade_minutes (YAML or --rl-trade-minutes)')
            from framework.deep_trading_policy import choose_trading_minutes
            args.rl_trade_minutes=choose_trading_minutes()
        if args.rl_trade_minutes < 1: p.error('Trading interval must be positive')
    if args.offline_deep_trading_policy or args.online_deep_trading_policy:
        from framework.deep_rl_models import load_rl_config, CONFIG_DIR
        import sys

        if args.rl_config is None:
            profiles = []

            for path in sorted(CONFIG_DIR.glob('*.yaml')):
                try:
                    rl_profile = load_rl_config(path.stem)
                    profiles.append((path.stem, rl_profile['model']))
                except Exception as exc:
                    print(f'Skipping invalid Deep RL profile {path.name}: {exc}')

            if not profiles:
                raise ValueError('No valid Deep RL configurations found')

            default = next(
                (i for i, item in enumerate(profiles, 1)
                 if item[0] == 'dqn01'), 1
            )

            if sys.stdin.isatty():
                print('Available Deep RL configurations:')
                for i, (name, model) in enumerate(profiles, 1):
                    print(f'{i}. {name} | {model}' +
                          (' (default)' if i == default else ''))

                while True:
                    choice = input(
                        f'Select Deep RL configuration [{default}]: '
                    ).strip() or str(default)

                    if choice.isdecimal() and 1 <= int(choice) <= len(profiles):
                        args.rl_config = profiles[int(choice)-1][0]
                        break

                    print('Invalid selection; please try again.')
            else:
                p.error('Missing required configuration: rl_config (YAML or --rl-config)')

            print(f'Selected Deep RL configuration: {args.rl_config}')
        from framework.live_ensemble import discover_experts
        from framework.deep_trading_policy import run_deep_trading
        try:
            cfg=load_rl_config(args.rl_config,{k:v for k,v in [('episodes',args.deep_rl_episodes),('learning_rate',args.deep_rl_learning_rate)] if v is not None})
            from framework.deep_trading_policy import choose_input_mode
            if args.deep_input_mode is None:
                if not sys.stdin.isatty(): raise ValueError('Missing required configuration: deep_input_mode (YAML)')
                args.deep_input_mode=choose_input_mode()
            if args.rl_trade_minutes < 1: raise ValueError('Trading horizon must be positive')
            if args.deep_input_mode=='market':
                experts=[]
                path=profile.data_path if args.online_deep_trading_policy else (args.data or latest_dataset(Config().data_path))
            else:
                experts=discover_experts(args.experiment_dir)
                ids=args.ensemble_models or ([args.model_id] if args.model_id else None)
                if ids is None:
                    if not sys.stdin.isatty(): raise ValueError('Specify --model-id or --ensemble-models')
                    for i,e in enumerate(experts,1): print(i,e.id)
                    choice=input('Expert numbers (space separated, Enter = all): ').strip()
                    if choice:
                        indices=[int(x) for x in choice.split()]
                        if min(indices)<1 or max(indices)>len(experts): raise ValueError('Invalid expert number')
                        ids=[experts[i-1].id for i in indices]
                if ids:
                    lookup={e.id:e for e in experts}
                    if len(set(ids))!=len(ids) or any(i not in lookup for i in ids): raise ValueError('Invalid expert IDs')
                    experts=[lookup[i] for i in ids]
                path=profile.data_path if args.online_deep_trading_policy else Path(__import__('framework.registry',fromlist=['read']).read(resolve(args.experiment_dir,experts[0].id)/'data_source.json')['path'])
            with Experiment(replace(profile,data_path=path,rl_trade_minutes=args.rl_trade_minutes),False,args.experiment_dir,category='trading/deep',exp_name=args.exp_name or ('online_deep_trading_policy' if args.online_deep_trading_policy else 'deep_trading_policy')) as run:
                if args.online_deep_trading_policy:
                    from framework.online_trading_policy import run_online_trading
                    run_online_trading(run,args,experts,cfg)
                else:
                    run.fingerprint(); run_deep_trading(args.experiment_dir,experts,run,args,cfg,path=path)
        except (ValueError,OSError,KeyError) as exc: p.error(str(exc))
        sys.exit(0)
    if args.online_trading_policy:
        from framework.online_trading_policy import run_online_trading
        with Experiment(replace(profile,rl_trade_minutes=args.rl_trade_minutes),False,args.experiment_dir,category='trading/classical',exp_name=args.exp_name or "online_trading_policy") as run:
            run_online_trading(run,args)
        sys.exit(0)
    if args.offline_trading_policy:
        from framework.trading_policy import run_trading_policy
        path=args.data or latest_dataset(Config().data_path)
        with Experiment(replace(profile,data_path=path,historical_days=args.days or None,rl_trade_minutes=args.rl_trade_minutes),False,args.experiment_dir,category='trading/classical',exp_name=args.exp_name or 'trading_policy') as run:
            run.fingerprint(); run_trading_policy(load_data(path,args.days or None),run,args)
        sys.exit(0)
    if args.live_online or args.live_ensemble_online:
        if 'loss' in explicit: print('Note: --loss does not override saved expert losses in online mode.', file=sys.stderr)
        import math
        if args.live_online==args.live_ensemble_online or any((args.live,args.live_ensemble,args.live_resume,args.train,args.load,args.resume,args.from_scratch,args.evaluate,args.prepare,args.update_data,args.suite,args.plot,args.calibrate,args.data)):
            p.error('Online mode is a separate operation')
        if not math.isfinite(args.online_learning_rate) or args.online_learning_rate<=0 or (args.online_interval is not None and args.online_interval<1) or (args.online_method=='incremental' and args.online_interval not in (None,1)) or args.live_limit<0 or not 2<=args.calibration_minimum<=args.calibration_window: p.error('Invalid online settings')
        if args.online_resume and Path(args.online_resume).name!=args.online_resume: p.error('Expected online experiment ID')
        from framework.live_ensemble import discover_experts,choose_settings
        from framework.online_scheduler import options, validate
        try: validate(options(args))
        except ValueError as exc: p.error(str(exc))
        from framework.online_learning import choose_scope
        from framework.live_online import run_live_online
        from framework.live_ensemble_online import run_live_ensemble_online
        if args.rl_settings:
            from framework.live_online_adaptive import run_live_online_adaptive as run_live_online
            from framework.live_ensemble_adaptive import run_live_ensemble_adaptive as run_live_ensemble_online
        try:
            experts=discover_experts(args.experiment_dir, offline_only=True) if args.live_online and not args.model_id else discover_experts(args.experiment_dir)
            if args.live_ensemble_online:
                if args.model_id: raise ValueError('Use --ensemble-models')
                explicit_horizon=args.online_resume or 'horizon' in explicit
                h,method,strategy,experts=choose_settings(experts,args.horizon,args.ensemble_method,profile.horizon,args.ensemble_strategy,args.ensemble_models)
                args.online_scope=choose_scope(method,args.online_scope,sys.stdin.isatty() and not args.online_resume)
                with Experiment(replace(profile,horizon=h,**options(args)),False,args.experiment_dir,category='ensemble',resume_id=args.online_resume,exp_name=args.exp_name or ('ensemble_adaptive' if args.rl_settings else 'ensemble_online')) as run:
                    run_live_ensemble_online(experts,h,run,args,method,strategy)
            else:
                if args.ensemble_method or args.ensemble_strategy or args.ensemble_models: raise ValueError('Ensemble options require ensemble mode')
                if args.model_id: experts=[e for e in experts if e.id==args.model_id]
                if not experts: raise ValueError('No matching expert')
                if not args.model_id:
                    from framework.model_selection import choose_individual
                    experts=[choose_individual(experts)]
                args.online_scope=choose_scope('individual',args.online_scope)
                with Experiment(replace(profile,horizon=experts[0].cfg.horizon,**options(args)),False,args.experiment_dir,category='online',resume_id=args.online_resume,exp_name=args.exp_name or ('online_adaptive' if args.rl_settings else 'online')) as run:
                    run_live_online(experts[0],run,args)
        except ValueError as exc: p.error(str(exc))
        except (EOFError,KeyboardInterrupt): sys.exit(130)
        sys.exit(0)
    from framework.online_scheduler import DEFAULTS as online_lr_defaults
    if explicit.intersection(online_lr_defaults) and not args.live_ensemble: p.error('Online LR options require online mode or learned live ensemble')
    if args.online_scope or args.online_days is not None or args.online_resume or args.online_interval is not None or args.online_method!='incremental' or (args.online_learning_rate!=1e-5 and not args.live_ensemble): p.error('Online options require online mode')
    if args.live_resume and not args.rl_settings:
        from framework.registry import read
        folder=resolve(args.experiment_dir,args.live_resume)
        try:
            state=read(folder/'live_state.json')
            if state.get('live_mode')=='ensemble_rolling_v1':
                if explicit - {'live_resume','live_ensemble','experiment_dir','live_limit','no_live_plot'}: raise ValueError('Ensemble recovery uses saved settings; only live limit and no-live-plot may be overridden')
                if args.live_limit<0: raise ValueError('Invalid live limit')
                from framework.live_ensemble import discover_experts, run_live_ensemble
                identity=state['identity']; saved=read(folder/'live_config.json')
                available={e.id:e for e in discover_experts(args.experiment_dir)}
                experts=[available[e['id']] for e in identity['experts']]
                if [e.identity for e in experts]!=identity['experts']: raise ValueError('Ensemble expert identity mismatch')
                cfg=replace(profile,horizon=identity['horizon'])
                with Experiment(cfg,False,args.experiment_dir,resume_id=folder.name) as run:
                    run_live_ensemble(experts,cfg,run,saved['calibration_window'],saved['calibration_minimum'],identity['method'],args.experiment_dir,plot=saved['plot'] and not args.no_live_plot,limit=args.live_limit,strategy=identity['strategy'],recovery=state,saved_config=saved)
                sys.exit(0)
            if not args.live_ensemble: args.live=True
        except (ValueError,OSError,KeyError) as exc: p.error(str(exc))
    if args.live_ensemble:
        if any((args.live,args.live_resume,args.model_id,args.train,args.load,args.resume,args.from_scratch,args.evaluate,args.prepare,args.update_data,args.suite,args.plot,args.calibrate)):
            p.error("Ensemble live is a separate operation")
        if args.live_limit<0 or not 2<=args.calibration_minimum<=args.calibration_window: p.error("Invalid live settings")
        from framework.live_ensemble import discover_experts, choose_settings, run_live_ensemble
        try:
            experts=discover_experts(args.experiment_dir)
            explicit_horizon=any(a=="--horizon" or a.startswith("--horizon=") for a in sys.argv[1:])
            horizon,method,strategy,experts=choose_settings(experts,args.horizon,args.ensemble_method,profile.horizon,args.ensemble_strategy,args.ensemble_models)
            from framework.online_scheduler import options, validate
            policy=options(args); validate(policy)
            if method=='mean' and (explicit.intersection(online_lr_defaults) or 'online_learning_rate' in explicit): raise ValueError('Mean fusion has no optimizer')
            if not math.isfinite(args.online_learning_rate) or args.online_learning_rate<=0: raise ValueError('Invalid fusion LR')
            profile=replace(profile,**policy)
            with Experiment(replace(profile,horizon=horizon),False,args.experiment_dir,category='ensemble',exp_name=args.exp_name or "ensemble") as run:
                run_live_ensemble(experts,replace(profile,horizon=horizon),run,args.calibration_window,args.calibration_minimum,method,args.experiment_dir,plot=not args.no_live_plot,limit=args.live_limit,strategy=strategy,lr_base=args.online_learning_rate if (profile.online_lr_scheduler!='constant' or 'online_learning_rate' in explicit) else None)
        except ValueError as exc: p.error(str(exc))
        except (EOFError, KeyboardInterrupt): sys.exit(130)
        sys.exit(0)
    if args.ensemble_method or args.ensemble_strategy or args.ensemble_models: p.error("Ensemble options require --live-ensemble")
    recovery=None
    if args.live_resume:
        if not args.live: p.error("--live-recover requires --live")
        from framework.registry import read
        if Path(args.live_resume).name != args.live_resume: p.error("Expected experiment ID")
        recovery=read(resolve(args.experiment_dir,args.live_resume)/"live_state.json")
        if recovery.get("rl_settings") and not args.rl_settings: p.error("Use --live-rl-recover for adaptive sessions")
        if args.model_id and args.model_id != recovery["identity"]["model_id"]: p.error("Recovery model mismatch")
        args.model_id=recovery["identity"]["model_id"]
        args.calibration_window=recovery["identity"]["window"]
        args.calibration_minimum=recovery["identity"]["minimum"]
    if args.live:
        if any((args.evaluate,args.train,args.resume,args.from_scratch,args.update_data,args.prepare,args.plot,args.calibrate)): p.error("Live mode is separate")
        args.load=True
    if args.live and not args.model_id:
        from framework.live_ensemble import discover_experts
        from framework.model_selection import choose_individual
        try:
            args.model_id = choose_individual(discover_experts(args.experiment_dir, offline_only=True)).id
        except ValueError as exc: p.error(str(exc))
        except (EOFError, KeyboardInterrupt): sys.exit(130)
    if args.live_limit<0: p.error("Invalid live limit")
    if args.plot and not args.evaluate: p.error("--plot requires --evaluate")
    if args.calibrate and args.evaluate != "validation": p.error("Calibration requires --evaluate validation")
    if not 2 <= args.calibration_minimum <= args.calibration_window: p.error("Invalid calibration window/minimum")
    if args.resume and not args.model_id and not args.suite and sys.stdin.isatty():
        from framework.registry import read, discover
        from dataclasses import fields

        offline = Path(args.experiment_dir) / 'offline'
        candidates = []

        if offline.is_dir():
            for folder in sorted(offline.iterdir()):
                if not folder.is_dir() or folder.is_symlink():
                    continue
                if folder.name.startswith(('.', '_')):
                    continue

                try:
                    saved = read(folder / 'config.json')
                    values = {
                        f.name: saved[f.name]
                        for f in fields(Config)
                        if f.name in saved and f.name != 'data_path'
                    }
                    candidate_cfg = replace(profile, **values)

                    if folder in discover(
                        args.experiment_dir,
                        candidate_cfg,
                        resume=True
                    ):
                        candidates.append(folder)

                except (OSError, ValueError, KeyError, TypeError):
                    continue

        if not candidates:
            p.error('No resumable offline models found')

        print('Available resumable offline models:')
        for i, folder in enumerate(candidates, 1):
            print(f'{i}. {folder.name}')

        try:
            while True:
                choice = input('Model number [1]: ').strip() or '1'

                if choice.isdigit() and 1 <= int(choice) <= len(candidates):
                    args.model_id = candidates[int(choice) - 1].name
                    print(f'Selected model: {args.model_id}')
                    break

                print('Invalid model number. Please try again.')

        except (EOFError, KeyboardInterrupt):
            sys.exit(130)

    if args.suite_resume:
        from framework.suite import SuiteReport, select_suite
        from framework.registry import read
        try:
            if args.exp_name is None:
                args.exp_name = select_suite(args.experiment_dir)
            report = SuiteReport(args.experiment_dir, args.exp_name, resume=True)
            saved_suite_plan = read(report.file('suite_plan.json'))
        except (ValueError, OSError, KeyError) as exc:
            p.error(str(exc))
        except (EOFError, KeyboardInterrupt):
            sys.exit(130)
    restore_saved_suite = args.suite_resume and not (explicit - {'suite_resume', 'exp_name', 'experiment_dir'})
    explicit_data = args.data is not None
    fine_tune = False
    if args.resume or args.suite_resume:
        if args.suite_child_receipt:
            # Private suite receipt protocol: never prompt or update in a child.
            marker = args.suite_child_receipt.parent / 'fine_tune.json'
            if marker.exists():
                from framework.registry import read, digest
                request = read(marker)
                if not args.resume or args.model_id != request['parent'] or not explicit_data or digest(args.data) != request['sha256']:
                    p.error('Invalid suite fine-tuning request')
                fine_tune = True
        elif sys.stdin.isatty():
            session = 'suite' if args.suite_resume else 'training session'
            fine_tune = input(
                'Train on latest available data (fine-tune)?\n'
                f'To resume an interrupted {session}, choose No.\n'
                '(y/N): '
            ).strip().lower() == 'y'

    def refresh_snapshot(source, report):
        from framework.data_updater import update_dataset
        if args.buffer_minutes < 0:
            p.error('Buffer must be nonnegative')
        return report.refresh_dataset(source, args.buffer_minutes)
    if args.suite_resume:
        from framework.suite import SuiteReport
        from framework.registry import read
        pinned = Path(saved_suite_plan['dataset'])
        if explicit_data and args.data.resolve() != pinned:
            p.error('Suite dataset differs from original')
        args.data = pinned
    elif not explicit_data:
        args.data = latest_dataset(Config().data_path)
    if args.update_data:
        if any((args.train,args.load,args.resume,args.from_scratch,args.evaluate,args.prepare,args.model_id)):
            p.error('--update-data is a separate operation')
        if args.buffer_minutes < 0: p.error('Buffer must be nonnegative')
        from framework.experiment import Experiment
        from framework.data_updater import update_dataset
        with Experiment(replace(profile,data_path=args.data),False,args.experiment_dir,category='offline', exp_name=args.exp_name or "update") as run:
            update_dataset(args.data,run,args.buffer_minutes)
        sys.exit(0)
    if args.evaluate:
        if args.train or args.resume or args.from_scratch: p.error('Evaluation is separate from training')
        args.load=True
    elif args.model_id and not (args.live or args.load or args.resume): p.error('--model-id requires load, resume, evaluation or live')
    if args.from_scratch or args.resume: args.train=True
    args.prepare = args.prepare or args.train
    def effective_config(args, profile):
        return replace(profile,lookback=getattr(args,"lookback",profile.lookback), heads=args.heads, key_dim=args.key_dim, blocks=args.blocks, ff_dim=args.ff_dim, train_fraction=args.train_fraction, validation_fraction=args.validation_fraction, data_path=args.data, historical_days=args.days or None, feature_set=args.features, target=args.target, normalization=args.normalization, horizon=args.horizon, epochs=args.epochs, batch_size=args.batch_size, patience=args.patience, checkpoint_monitor=args.checkpoint_monitor, early_stopping_monitor=args.early_stopping_monitor, lr_monitor=args.lr_monitor, learning_rate=args.learning_rate, seed=args.seed, shuffle=args.shuffle, activation=args.activation, activation_res=args.activation_res, model=args.model, loss=args.loss, optimizer=args.optimizer, weight_decay=args.weight_decay, clipnorm=args.clipnorm, lr_scheduler=args.lr_scheduler, lr_patience=args.lr_patience, lr_factor=args.lr_factor, min_lr=args.min_lr, warmup_epochs=args.warmup_epochs, rl_lr_factors=profile.rl_lr_factors, rl_lr_max_ratio=profile.rl_lr_max_ratio, rl_lr_alpha=profile.rl_lr_alpha, rl_lr_epsilon=profile.rl_lr_epsilon, **{k:getattr(profile,k) for k in online_lr_defaults})
    cfg = effective_config(args, profile)
    if args.suite:
        if not args.suite_configs and not restore_saved_suite:
            try: cfg.validate_fresh_training()
            except ValueError as exc: p.error(str(exc))
        if any((args.train,args.load,args.resume,args.from_scratch,args.prepare,args.evaluate,args.live,args.update_data,args.model_id,args.plot,args.calibrate)): p.error('--suite is a separate operation')
        from framework.experiment import Experiment
        from framework.suite import run_suite, SuiteReport
        if not args.suite_resume:
            report = SuiteReport(args.experiment_dir, args.exp_name)
        profiles = None
        if restore_saved_suite:
            from framework.suite import restore_suite_profiles
            cfg, profiles = restore_suite_profiles(args, saved_suite_plan)
        elif args.suite_configs:
            profiles = []
            canonical_source = args.data if args.suite_resume else latest_dataset(Config().data_path)
            try:
                for name in dict.fromkeys(args.suite_configs):
                    selected_profile, _ = load_config(name)
                    p.set_defaults(**parser_defaults(selected_profile))
                    child_args = p.parse_args()
                    child_args.config = name
                    if args.suite_resume or child_args.data is None:
                        child_args.data = canonical_source
                    profiles.append((child_args, effective_config(child_args, selected_profile).validate_fresh_training()))
            except (OSError, ValueError) as exc:
                p.error(str(exc))
        if fine_tune:
            run_suite(args, cfg, report, profiles=profiles, fine_tune=True,
                      refresh=lambda report: refresh_snapshot(latest_dataset(Config().data_path), report))
        else:
            with report as run:
                run_suite(args,cfg,run,profiles=profiles)
        sys.exit(0)
    from framework.registry import discover, read, manifest
    parent=None
    if args.model_id:
        from dataclasses import fields
        from config import CLI_FIELDS
        folder=resolve(args.experiment_dir,args.model_id,None if args.resume else 'model.keras')
        saved=read(folder/'config.json')
        changes={}
        if 'loss' not in explicit:
            changes['loss'] = saved.get('loss', 'mse')
        elif args.loss != saved.get('loss', 'mse'):
            p.error('Requested loss differs from saved model; use from-scratch to change loss')
        for field in fields(Config):
            k=field.name; cli=CLI_FIELDS.get(k,k)
            if k=='data_path' or k not in saved: continue
            if args.live and k in ('live_poll_seconds','analytics_dashboard','live_price_provider','fusion_loss','model_id','ensemble_models','ensemble_strategy','ensemble_method','online_scope','rl_config','deep_input_mode'): continue
            if cli not in explicit: changes[k]=saved[k]
        cfg=replace(cfg,**changes)
    if args.train or args.load or len(sys.argv)==1:
        candidates=discover(args.experiment_dir,cfg,resume=args.resume)
        if args.load or args.resume:
            if not candidates: p.error('No compatible resumable checkpoint found' if args.resume else 'No compatible completed model found')
            parent=next((c for c in candidates if c.name==args.model_id),None) if args.model_id else candidates[0]
            if parent is None: p.error("Requested compatible model not found")
        elif not args.from_scratch and sys.stdin.isatty():
            if candidates:
                print('Compatible models:')
                for i,folder in enumerate(candidates,1): print(f'{i}: {folder.name}')
                choice=input('Load [1], train from scratch [2], continue training [3], exit [4] (default 1): ').strip() or '1'
                if choice=='4': sys.exit(0)
                if choice not in ('1','2','3'): p.error('Invalid selection')
                if choice in ('1','3'):
                    index=int(input('Model number [1]: ').strip() or '1')
                    if not 1<=index<=len(candidates): p.error('Invalid model number')
                    parent=candidates[index-1]; args.load=choice=='1'; args.train=choice=='3'
                else: args.train=True
            elif not args.train:
                args.train=input('No compatible model. Train from scratch? [y/N]: ').lower()=='y'
                if not args.train: sys.exit(0)
    if args.train and parent is None:
        try: cfg.validate_fresh_training()
        except ValueError as exc: p.error(str(exc))
    if parent is not None and not explicit_data and not args.live and not fine_tune:
        cfg = replace(cfg, data_path=model_dataset(parent))
    if fine_tune:
        if parent is None or not args.resume:
            p.error('Fine-tuning requires a parent model')
        cfg.validate_fresh_training()
        if not args.suite_child_receipt:
            if args.buffer_minutes < 0:
                p.error('Buffer must be nonnegative')
            cfg = replace(cfg, data_path=args.data if explicit_data else latest_dataset(Config().data_path))
    if not fine_tune or args.suite_child_receipt:
        print(f"Dataset: {cfg.data_path}")
    if args.load:
        from framework.model import get_builder
        get_builder(cfg.model)
        from tensorflow import keras
        model=device_call('model loading', keras.models.load_model, parent/'model.keras')
        meta=read(parent/'preprocessing.json'); scaling=read(parent/'target_scaling.json')
        from framework.forecast_context import input_shape
        if tuple(model.input_shape[1:])!=input_shape(len(meta['features']),cfg): raise ValueError('Model input mismatch')
        print(f'Loaded {parent.name}: {model.count_params()} parameters')
        if args.live:
            from framework.experiment import Experiment
            from framework.live import run_live
            if args.rl_settings:
                from framework.live_adaptive import run_live_adaptive as run_live
            from framework.registry import digest
            identity=dict(model_id=parent.name, model_sha256=digest(parent/"model.keras"), preprocessing_sha256=digest(parent/"preprocessing.json"), scaling_sha256=digest(parent/"target_scaling.json"), horizon=cfg.horizon, window=args.calibration_window, minimum=args.calibration_minimum)
            if recovery and recovery["identity"] != identity: p.error("Recovery identity mismatch")
            try:
                with Experiment(cfg,False,args.experiment_dir,category='live', resume_id=args.live_resume, exp_name=args.exp_name or ("adaptive" if args.rl_settings else "live")) as run:
                    run.save('parent_model.json',{'experiment':str(parent.resolve())})
                    run.save('preprocessing.json',meta); run.save('target_scaling.json',scaling)
                    run_live(model,cfg,meta,scaling,run,args.calibration_window,args.calibration_minimum,plot=not args.no_live_plot,limit=args.live_limit,identity=identity,recovery=recovery,previous=read(run.path/'live_config.json').get('previous_session') if recovery else None,rl_settings=args.rl_settings)
            except KeyboardInterrupt:
                print("Live session stopped. Checkpoint saved.")
                sys.exit(130)
        elif args.evaluate:
            from framework.experiment import Experiment
            from framework.dataset import prepare_dataset
            from framework.evaluator import evaluate
            with Experiment(cfg, True, parent / "evaluations" / args.evaluate, exp_name=args.exp_name or args.evaluate) as run:
                if args.suite_child_receipt:
                    write_suite_receipt(args.suite_child_receipt, str(run.path.resolve()))
                fingerprint=run.fingerprint()
                if read(parent/'data_source.json')['sha256'] != read(run.path/'data_source.json')['sha256']:
                    raise ValueError('Evaluation requires identical original dataset content')
                df=load_data(cfg.data_path,cfg.historical_days)
                stat=cfg.data_path.stat()
                if fingerprint!=(stat.st_size,stat.st_mtime_ns): raise RuntimeError('Dataset changed during loading')
                parts, fitted=prepare_dataset(df,cfg,meta)
                for name, part in parts.items():
                    old=read(parent/'partitions.json')[name]
                    if list(part.X.shape)!=old['shape'] or int(part.issue_time[0])!=old['first_issue'] or int(part.target_time[-1])!=old['last_target']: raise ValueError('Partition mismatch')
                run.save('parent_model.json',{'experiment':str(parent.resolve())})
                run.save('preprocessing.json',fitted)
                run.save('target_scaling.json',scaling)
                evaluate(model,parts[args.evaluate],cfg,scaling,run,args.evaluate)
                if args.calibrate:
                    import pandas as pd
                    from framework.calibration import evaluate_calibration
                    frame=pd.read_csv(run.path/"predictions.csv",parse_dates=["issue_utc","target_utc"])
                    evaluate_calibration(frame,cfg,run,args.calibration_window,args.calibration_minimum)
                from framework.dashboard import save_dashboard
                save_dashboard(run.path)
                dashboard_path=run.path.resolve()
            if args.suite_child_receipt:
                write_suite_receipt(args.suite_child_receipt, str(dashboard_path))
            if args.plot:
                import subprocess, os
                env=os.environ.copy(); env.pop("MPLBACKEND",None)
                subprocess.run([sys.executable,"-m","framework.dashboard",str(dashboard_path)],cwd=Path(__file__).resolve().parent,env=env,check=True)
        else:
            print('Saved preprocessing and target scaling loaded.')
        sys.exit(0)
    args.prepare=args.prepare or args.train
    from framework.experiment import Experiment
    import numpy as np
    with Experiment(cfg, args.prepare, args.experiment_dir,category='offline', train=args.train, exp_name=args.exp_name, parent_id=parent.name if parent is not None and args.train else None) as run:
        if args.suite_child_receipt:
            write_suite_receipt(args.suite_child_receipt, str(run.path.resolve()))
        if fine_tune and not args.suite_child_receipt:
            cfg = run.refresh_training_dataset(args.buffer_minutes)
            print(f"Dataset: {cfg.data_path}")
        fingerprint = run.fingerprint()
        if parent is not None:
            if not fine_tune and read(parent/'data_source.json')['sha256'] != read(run.path/'data_source.json')['sha256']:
                raise ValueError('Resume requires identical dataset content; use --from-scratch for changed data')
            run.save('parent_model.json', {'experiment':str(parent.resolve())})
            if fine_tune:
                old_sha = read(parent/'data_source.json')['sha256']
                new_sha = read(run.path/'data_source.json')['sha256']
                run.save('fine_tune_info.json', {'parent':parent.name, 'parent_sha256':old_sha, 'sha256':new_sha})
                if old_sha == new_sha:
                    run.logger.warning('Fine-tuning snapshot is unchanged')
        run.logger.info('Loading dataset')
        df = load_data(cfg.data_path, cfg.historical_days)
        stat = cfg.data_path.stat()
        if fingerprint != (stat.st_size, stat.st_mtime_ns):
            raise RuntimeError('Dataset changed during loading')
        summary = inspect_data(df)
        run.save('dataset_summary.json', summary)
        run.logger.info('Dataset summary:\n%s', json.dumps(summary, indent=2))
        if args.prepare:
            from framework.dataset import prepare_dataset
            run.logger.info('Preparing %s features', cfg.feature_set)
            parts, meta = prepare_dataset(df, cfg, read(parent/'preprocessing.json') if parent else None)
            partitions = {k:{'shape':list(v.X.shape),'persistence_mae':float(np.mean(np.abs(v.future-v.current))), 'first_issue':int(v.issue_time[0]),'last_target':int(v.target_time[-1])} for k,v in parts.items()}
            run.save('preprocessing.json', meta)
            run.save('partitions.json', partitions)
            run.logger.info('Partitions:\n%s', json.dumps(partitions, indent=2))

            if args.train:
                from framework.trainer import train_model
                if fine_tune:
                    train_model(parts, cfg, run, parent, fine_tune=True)
                else:
                    train_model(parts, cfg, run, parent)
                manifest(run)

    if args.suite_child_receipt:
        write_suite_receipt(args.suite_child_receipt, str(run.path.resolve()))
