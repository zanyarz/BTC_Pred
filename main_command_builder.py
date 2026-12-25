
"""Standalone BTC OHLCV command and configuration builder."""

import csv

import math

import shlex
import re
from dataclasses import asdict
import yaml

from pathlib import Path

import tkinter as tk

from tkinter import ttk, filedialog, messagebox, simpledialog

from config import ACTIVATIONS, MONITORS, list_configs, load_config, parser_defaults

from framework.losses import LOSS_NAMES



ROOT = Path(__file__).resolve().parent

ACTIONS = {
    'Download data': '',
    'Update data': '--update-data',

    'Train one model': '--train --from-scratch',
    'Interactive training': '--train',
    'Load model': '--load',
    'Experiment suite': '--suite',
    'Multi-config suite': '--suite',
    'Resume training': '--resume',
    'Resume experiment suite': '--suite-resume',
    'Resume multi-config suite': '--suite-resume',

    'Evaluate validation': '--evaluate validation',
    'Evaluate test': '--evaluate test',
    'Reopen dashboard': '',
    'Experiment sifting': '--sift',

    'Live forecasting': '--live',
    'Online individual': '--live-online',
    'RL live': '--live-adaptive',
    'RL online': '--live-online-adaptive',

    'Live ensemble': '--live-ensemble',
    'Online ensemble': '--live-ensemble-online',
    'RL ensemble': '--live-ensemble-adaptive',

    'Offline classical RL trading': '--offline-trading-policy',
    'Online classical RL trading': '--online-trading-policy',

    'Offline Deep RL trading': '--offline-deep-trading-policy',
    'Online Deep RL trading': '--online-deep-trading-policy',

    'Recover live session': '',
    'Recover online session': '',
    'Recover RL': '--live-rl-recover',

    'Command center': '--manual',
    'Command center preset': '',
    'CLI help': '--help',
    'Regression tests': '',
}

STAGE_NAMES = ('Data management', 'Offline training', 'Evaluation', 'Individual forecasting', 'Ensemble forecasting', 'Classical RL', 'Deep RL', 'Recovery', 'Utilities')
STAGE_STARTS = ('Download data','Train one model','Evaluate validation','Live forecasting','Live ensemble','Offline classical RL trading','Offline Deep RL trading','Recover live session','Command center')
ACTION_LABELS = {}
for action in ACTIONS:
    if action in STAGE_STARTS: stage = STAGE_STARTS.index(action)
    ACTION_LABELS[action] = f'{stage+1:02d} — {STAGE_NAMES[stage]} | {action}'

TRAIN = {'Train one model','Interactive training','Resume training','Experiment suite','Resume experiment suite'}

EVAL = {'Evaluate validation','Evaluate test'}

LIVE = {'Live forecasting','Recover live session'}

MODEL = TRAIN | EVAL | LIVE | {'Load model'}

FEATURES = ('basic','relative','extended','relative_price','extended_price')

NORMS = ('none','standard','robust')

ONLINE = {'Online individual','Online ensemble'}

from framework.online_scheduler import DEFAULTS as ONLINE_LR_DEFAULTS, CHOICES as ONLINE_LR_CHOICES, validate as validate_online_lr

DEFAULTS = dict(online_method='incremental',online_scope='interactive',online_learning_rate='0.00001',online_interval='',online_days='',online_resume='',activation_res='relu',train_fraction='0.8',validation_fraction='0.1',ensemble_strategy='interactive',ensemble_models='',ensemble_method='interactive',ensemble_horizon='',heads='12',key_dim='64',blocks='2',ff_dim='128',config='main',loss='mse',checkpoint_monitor='val_mae',early_stopping_monitor='val_mae',lr_monitor='val_mae',optimizer='adam',weight_decay='0.0',clipnorm='0.0',lr_scheduler='none',lr_patience='10',lr_factor='0.5',min_lr='0.000001',warmup_epochs='0',model='attention_residual_unified',activation='gelu',days='365',features='extended_price',normalization='standard',target='absolute',horizon='1',batch_size='100',epochs='200',patience='50',learning_rate='0.001',seed='42',shuffle=True,data='',experiment_dir='',exp_name='',model_id='',live_resume='',calibrate=False,plot=False,calibration_window='60',calibration_minimum='12',no_live_plot=False,live_limit='0',buffer_minutes='10',suite_configs='',suite_features='',suite_normalizations='',suite_seeds='',suite_losses='',suite_calibrate=False,dashboard='',preset='')
DEFAULTS['lookback'] = '1'
DEFAULTS['recovery_limit'] = ''
DEFAULTS.update(rl_lr_factors='0.25 0.5 0.8 1 1.2 2 4',rl_lr_max_ratio='2.0',rl_lr_alpha='0.1',rl_lr_epsilon='0.1')
DEFAULTS['suite_epochs'] = ''
DEFAULTS.update(rl_config='',rl_trade_minutes='',deep_rl_episodes='',deep_rl_learning_rate='',rl_resume='',rl_episodes='20',rl_alpha='',rl_epsilon='',rl_cap='',rl_fee_bps='',rl_slippage_bps='',rl_funding_bps='',rl_drawdown_limit='')
DEFAULTS.update({k:str(v) for k,v in ONLINE_LR_DEFAULTS.items()})



BUILD_ACTIONS = {'Train one model', 'Interactive training'}
NEW_PROFILE = 'New...'


def config_values(action, v, template):
    """Overlay only settings exposed for this operation; preserve the template."""
    from config import Config, CLI_FIELDS
    if action not in BUILD_ACTIONS:
        raise ValueError('Configuration creation is unavailable for this operation')
    build_command(action, dict(v, config='main'))
    base, raw = load_config(template)
    values = {k:v for k,v in asdict(base).items() if v is not None or k=="historical_days"}
    values['data_path'] = yaml.safe_load(raw).get('data_path', str(base.data_path))
    keys = {'historical_days','horizon','lookback','feature_set','normalization','target',
            'model','heads','key_dim','blocks','ff_dim','activation','activation_res',
            'loss','train_fraction','validation_fraction'}
    if action in TRAIN:
        keys |= {'epochs','batch_size','patience','learning_rate','seed','shuffle',
                 'checkpoint_monitor','early_stopping_monitor','lr_monitor','optimizer',
                 'weight_decay','clipnorm','lr_scheduler','lr_patience','lr_factor','min_lr','warmup_epochs'}
    for k in keys:
        value = v[CLI_FIELDS.get(k,k)]
        if k == 'historical_days': values[k] = int(value) or None
        else: values[k] = type(getattr(base,k))(value)
    values['rl_lr_factors'] = [float(x) for x in v['rl_lr_factors'].split()]
    for k in ('rl_lr_max_ratio','rl_lr_alpha','rl_lr_epsilon'): values[k]=float(v[k])
    if v['data'].strip(): values['data_path'] = v['data'].strip()
    elif base.data_path != Config().data_path: values['data_path'] = str(Config().data_path.relative_to(ROOT))
    if values['lookback'] < 1: raise ValueError('Lookback must be positive')
    Config(**dict(values, data_path=Path(values['data_path']))).validate_fresh_training()
    return values


def build_command(action, v):

    if v.get('config') == NEW_PROFILE:
        raise ValueError('Build the new configuration before copying a command')

    def integer(k, minimum=0):

        try: n=int(v[k])

        except (ValueError, TypeError): raise ValueError(f'{k}: enter an integer') from None

        if n<minimum: raise ValueError(f'{k}: must be at least {minimum}')

        return str(n)

    def required(k):

        s=str(v[k]).strip()

        if not s: raise ValueError(f'{k}: required')

        return s

    if action=='Command center preset': return required('preset')

    if action=='Download data': return 'python data/DL_BTC_Data.py'

    if action=='Regression tests': return 'python -m unittest discover -s test_utils -v'

    if action=='Reopen dashboard': return shlex.join(['python','-m','framework.dashboard',required('dashboard')])

    a=['python','main.py']+ACTIONS[action].split()

    def add(k, value):
        recovery_flags = {'live_resume': '--live-recover', 'online_resume': '--live-online-recover', 'rl_resume': '--live-rl-recover'}
        a.extend([recovery_flags.get(k, '--'+k.replace('_','-')),str(value)])

    if action in {'Resume experiment suite','Resume multi-config suite'}:
        for k in ('exp_name','experiment_dir'):
            if v[k].strip(): add(k,v[k].strip())
        return shlex.join(a)

    if action=='Experiment sifting':
        if v['experiment_dir'].strip(): add('experiment_dir',v['experiment_dir'].strip())
        return shlex.join(a)

    if action in {'Command center','CLI help'}: return shlex.join(a)

    if action=='Recover online session' or (action in ONLINE and v['online_resume'].strip()):

        a=['python','main.py']; a.extend(['--live-online-recover'] + ([v['online_resume'].strip()] if v['online_resume'].strip() else []))

        for k in ('experiment_dir','exp_name'):

            if v[k].strip(): add(k,v[k].strip())

        if v['no_live_plot']: a.append('--no-live-plot')

        add('live_limit',integer('live_limit'))

        return shlex.join(a)

    if action in {'Online Deep RL trading','Online classical RL trading','Offline Deep RL trading','Offline classical RL trading','RL live','RL online','RL ensemble','Recover RL'}:
        if action=='Recover RL':
            a=['python','main.py']; a.extend(['--live-rl-recover'] + ([v['rl_resume'].strip()] if v['rl_resume'].strip() else []))
            if v.get('recovery_limit','').strip(): add('live_limit',integer('recovery_limit'))
        else:
            add('config',required('config'))
            if action in {'Online Deep RL trading','Online classical RL trading','Offline Deep RL trading','Offline classical RL trading'}:
                if v['rl_trade_minutes'].strip(): add('rl_trade_minutes',integer('rl_trade_minutes',1))
                if action in {'Offline Deep RL trading','Online Deep RL trading'}:
                    if v['rl_config'].strip(): add('rl_config',v['rl_config'].strip())
                    for k in (('deep_rl_learning_rate',) if action=='Online Deep RL trading' else ('deep_rl_episodes','deep_rl_learning_rate')):
                        if v[k].strip(): add(k,v[k].strip())
                elif action=='Offline classical RL trading': add('rl_episodes',integer('rl_episodes',1))
            if action in {'Offline Deep RL trading','Online Deep RL trading','RL ensemble'} and v['ensemble_models'].strip(): a.extend(['--ensemble-models',*shlex.split(v['ensemble_models'])])
            if action in {'RL live','RL online','Offline Deep RL trading','Online Deep RL trading'} and v['model_id'].strip(): add('model_id',v['model_id'].strip())
            if action in {'RL live','RL online','RL ensemble'}:
                for k in ('rl_alpha','rl_epsilon','rl_cap'):
                    if v[k].strip(): add(k,v[k].strip())
            if action in {'Online Deep RL trading','Online classical RL trading','Offline Deep RL trading','Offline classical RL trading'}:
                for k in ('rl_fee_bps','rl_slippage_bps','rl_funding_bps','rl_drawdown_limit'):
                    if v[k].strip(): add(k,v[k].strip())
            if action in {'RL online','RL ensemble'}:
                add('online_method',v['online_method'])
                add('online_learning_rate',v['online_learning_rate'])
                policy={k:type(default)(v[k]) for k,default in ONLINE_LR_DEFAULTS.items()}
                validate_online_lr(policy)
                for k,value in policy.items(): add(k,value)
                for k in ('online_interval','online_days'):
                    if v[k].strip(): add(k,integer(k,1))
            if action=='RL ensemble':
                if v['ensemble_horizon'].strip(): add('horizon',integer('ensemble_horizon',1))
                for k in ('ensemble_method','ensemble_strategy','online_scope'):
                    if v[k]!='interactive': add(k,v[k])
        if action in {'RL live','RL online','RL ensemble'}:
            add('live_limit',integer('live_limit'))
            if v['no_live_plot']: a.append('--no-live-plot')
            w=integer('calibration_window',2); m=integer('calibration_minimum',2)
            if int(m)>int(w): raise ValueError('Calibration minimum cannot exceed window')
            add('calibration_window',w); add('calibration_minimum',m)
        if action in {'Offline classical RL trading','Offline Deep RL trading'}:
            if v['data'].strip(): add('data',v['data'].strip())
        if action=='Offline classical RL trading':
            add('days',integer('days'))
            for k in ('rl_alpha','rl_epsilon'):
                if v[k].strip(): add(k,v[k].strip())
        if action in {'Online Deep RL trading','Online classical RL trading'}:
            add('live_limit',integer('live_limit'))
            if v['no_live_plot']: a.append('--no-live-plot')
            if action=='Online classical RL trading':
                for k in ('rl_alpha','rl_epsilon'):
                    if v[k].strip(): add(k,v[k].strip())
        for k in (('experiment_dir',) if action=='Recover RL' else ('experiment_dir','exp_name')):
            if v[k].strip(): add(k,v[k].strip())
        return shlex.join(a)

    if action=='Recover live session':
        a.extend(['--live-recover'] + ([v['live_resume'].strip()] if v['live_resume'].strip() else []))
        if v['experiment_dir'].strip(): add('experiment_dir',v['experiment_dir'].strip())
        if v['no_live_plot']: a.append('--no-live-plot')
        add('live_limit',integer('live_limit'))
        return shlex.join(a)

    if action in EVAL | LIVE | {'Load model','Resume training'} and (v['model_id'].strip() or action=='Recover live session'):

        if action=='Recover live session': a.extend(['--live-recover'] + ([v['live_resume'].strip()] if v['live_resume'].strip() else []))

        elif v['model_id'].strip(): add('model_id',v['model_id'].strip())
        if action=='Live forecasting': add('config',required('config'))

        for k in ('data','experiment_dir','exp_name'):

            if v[k].strip(): add(k,v[k].strip())

        if action in LIVE:

            if v['no_live_plot']: a.append('--no-live-plot')

            add('live_limit',integer('live_limit'))

        if action in EVAL and v['plot']: a.append('--plot')

        if action=='Evaluate validation' and v['calibrate']:
            a.append('--calibrate')
            w=integer('calibration_window',2); m=integer('calibration_minimum',2)
            if int(m)>int(w): raise ValueError('Calibration minimum cannot exceed window')
            add('calibration_window',w); add('calibration_minimum',m)
        if action=='Live forecasting':
            w=integer('calibration_window',2); m=integer('calibration_minimum',2)
            if int(m)>int(w): raise ValueError('Calibration minimum cannot exceed window')
            add('calibration_window',w); add('calibration_minimum',m)

        if action=='Resume training':

            # Saved configuration is authoritative except additional epoch budget.
            add('epochs',integer('epochs',1))

        return shlex.join(a)

    if action in {'Multi-config suite','Resume multi-config suite'}:
        profiles = required('suite_configs').split()
        if len(set(profiles)) != len(profiles) or any(x not in list_configs() for x in profiles):
            raise ValueError('suite_configs: select distinct existing YAML profile names')
        a.extend(['--suite-configs', *profiles])
        if v.get('suite_epochs','').strip(): add('epochs',integer('suite_epochs',1))
        for k, allowed in [('suite_features', FEATURES), ('suite_normalizations', NORMS), ('suite_seeds', None), ('suite_losses', LOSS_NAMES)]:
            items = v.get(k, '').split()
            if not items: continue
            if len(set(items)) != len(items) or (allowed and any(x not in allowed for x in items)) or (allowed is None and any(not x.isdecimal() for x in items)):
                raise ValueError(f'{k}: invalid or duplicate values')
            a.extend(['--'+k.replace('_','-'), *items])
        for k in ('data','experiment_dir','exp_name'):
            if v[k].strip(): add(k,v[k].strip())
        if v['suite_calibrate']:
            w=integer('calibration_window',2); m=integer('calibration_minimum',2)
            if int(m)>int(w): raise ValueError('Calibration minimum cannot exceed window')
            a.append('--suite-calibrate'); add('calibration_window',w); add('calibration_minimum',m)
        return shlex.join(a)

    add('config',v.get('config','main'))

    if action in ONLINE:

        mode=v['online_method']; scope=v['online_scope']

        if mode not in ('incremental','epoch'): raise ValueError('Invalid online method')

        if scope not in ('interactive','experts','fusion','both'): raise ValueError('Invalid online scope')

        if scope in ('fusion','both') and (action=='Online individual' or v['ensemble_method']=='mean'): raise ValueError('Fusion adaptation requires learned ensemble')

        add('online_method',mode)

        lr=float(v['online_learning_rate'])

        if not math.isfinite(lr) or lr<=0: raise ValueError('Online learning rate must be positive and finite')

        add('online_learning_rate',lr)
        policy={k:type(default)(v.get(k,str(default))) for k,default in ONLINE_LR_DEFAULTS.items()}
        validate_online_lr(policy)
        for key,value in policy.items():
            add(key,value)

        if v['online_interval'].strip():

            interval=integer('online_interval',1)

            if mode=='incremental' and interval!='1': raise ValueError('Incremental interval must be 1')

            add('online_interval',interval)

        if v['online_days'].strip(): add('online_days',integer('online_days',1))

        if v['online_resume'].strip():

            rid=v['online_resume'].strip()

            if Path(rid).name!=rid: raise ValueError('Expected online experiment ID')

            add('online_resume',rid)

        if action=='Online ensemble' and scope!='interactive': add('online_scope',scope)

        if action=='Online individual' and v['model_id'].strip(): add('model_id',v['model_id'].strip())

    if action in {'Live ensemble','Online ensemble','Online individual'}:
        if action=='Live ensemble' and v['ensemble_method']=='learned':
            policy={k:type(default)(v.get(k,str(default))) for k,default in ONLINE_LR_DEFAULTS.items()}
            validate_online_lr(policy)
            add('online_learning_rate',v['online_learning_rate'])
            for k,value in policy.items(): add(k,value)

        if action!='Online individual':

            if v['ensemble_horizon'].strip(): add('horizon',integer('ensemble_horizon',1))

            if v['ensemble_method'] not in ('mean','learned','interactive'): raise ValueError('Invalid ensemble method')

            if v['ensemble_method']!='interactive': add('ensemble_method',v['ensemble_method'])

            if v['ensemble_strategy'] not in ('interactive','architectural','temporal','hybrid'): raise ValueError('Invalid ensemble strategy')

            if v['ensemble_strategy']!='interactive': add('ensemble_strategy',v['ensemble_strategy'])

            if v['ensemble_models'].strip(): a.extend(['--ensemble-models',*v['ensemble_models'].split()])

        for k in ('experiment_dir','exp_name'):

            if v[k].strip(): add(k,v[k].strip())

        if v['no_live_plot']: a.append('--no-live-plot')

        add('live_limit',integer('live_limit'))

        w=integer('calibration_window',2); m=integer('calibration_minimum',2)

        if int(m)>int(w): raise ValueError('Calibration minimum cannot exceed window')

        add('calibration_window',w); add('calibration_minimum',m)

        return shlex.join(a)

    if action!='Update data': add('days',integer('days'))

    for k in ('data','experiment_dir','exp_name'):

        if v[k].strip(): add(k,v[k].strip())

    if action=='Update data': add('buffer_minutes',integer('buffer_minutes')); return shlex.join(a)

    if action in MODEL:

        add('features',v['features']); add('normalization',v['normalization'])

        add('target',v['target']); add('horizon',integer('horizon',1))

        activation=v.get('activation','gelu')

        if activation not in ACTIVATIONS: raise ValueError('Invalid activation')

        add('activation',activation)

        if v['activation_res'] not in ACTIVATIONS: raise ValueError('Invalid residual activation')

        add('activation_res',v['activation_res'])

        from config import Config

        Config(train_fraction=float(v['train_fraction']),validation_fraction=float(v['validation_fraction']))

        for k in ('train_fraction','validation_fraction'): add(k,v[k])

        if v['loss'] not in LOSS_NAMES: raise ValueError('Invalid loss')

        add('loss',v['loss'])

        add('model',v.get('model','attention_residual_unified').strip() or 'attention_residual_unified')

        for k in ('heads','key_dim','blocks','ff_dim'): add(k,integer(k,1))

    if action in TRAIN:

        for k in ('checkpoint_monitor', 'early_stopping_monitor', 'lr_monitor'):
            value = v.get(k, 'val_mae')
            if value not in MONITORS: raise ValueError(f'Invalid {k}')
            add(k,value)

        for k,m in [('epochs',1),('batch_size',1),('patience',0),('seed',0)]: add(k,integer(k,m))

        try: lr=float(v['learning_rate'])

        except ValueError: raise ValueError('learning_rate: enter a positive number') from None

        if not math.isfinite(lr) or lr<=0: raise ValueError('learning_rate: enter a positive finite number')

        add('learning_rate',v['learning_rate']); a.append('--shuffle' if v['shuffle'] else '--no-shuffle')

        from config import Config

        settings = {k: (int(v[k]) if k in ('lr_patience','warmup_epochs') else float(v[k]) if k in ('weight_decay','clipnorm','lr_factor','min_lr') else v[k]) for k in ('optimizer', 'weight_decay', 'clipnorm', 'lr_scheduler', 'lr_patience', 'lr_factor', 'min_lr', 'warmup_epochs')}

        training_cfg = Config(epochs=int(v['epochs']),learning_rate=lr,**settings)
        if action != 'Resume training': training_cfg.validate_fresh_training()

        for k,value in settings.items(): add(k,value)

    elif action in EVAL: add('batch_size',integer('batch_size',1))

    if action in EVAL | LIVE and v['model_id'].strip(): add('model_id',v['model_id'].strip())

    if action in EVAL and v['plot']: a.append('--plot')

    if action=='Evaluate validation' and v['calibrate']: a.append('--calibrate')

    if action in LIVE:

        if v['no_live_plot']: a.append('--no-live-plot')

        add('live_limit',integer('live_limit'))

        if action=='Recover live session': a.extend(['--live-recover'] + ([v['live_resume'].strip()] if v['live_resume'].strip() else []))

    if action in {'Experiment suite','Resume experiment suite'}:

        for k,allowed in [('suite_features',FEATURES),('suite_normalizations',NORMS),('suite_seeds',None),('suite_losses',LOSS_NAMES)]:

            items=v.get(k,'').split()
            if not items: continue

            if len(set(items))!=len(items): raise ValueError(f'{k}: duplicate values')

            if allowed and any(x not in allowed for x in items): raise ValueError(f'{k}: invalid choice')

            if allowed is None and any(not x.isdecimal() for x in items): raise ValueError('suite_seeds: use nonnegative integers')

            a.extend(['--'+k.replace('_','-'),*items])

        if v['suite_calibrate']: a.append('--suite-calibrate')

    if (action=='Evaluate validation' and v['calibrate']) or action=='Live forecasting' or (action in {'Experiment suite','Resume experiment suite'} and v['suite_calibrate']):

        w=integer('calibration_window',2); m=integer('calibration_minimum',2)

        if int(m)>int(w): raise ValueError('Calibration minimum cannot exceed window')

        add('calibration_window',w); add('calibration_minimum',m)

    return shlex.join(a)



def diagnostic_preset(command):
    args=shlex.split(command)
    if '--prepare' in args: return True
    if args[:2]==['python','main.py'] and '--days' in args:
        operations={flag for flags in ACTIONS.values() for flag in flags.split() if flag.startswith('--')}
        return not bool(operations.intersection(args))
    return False


class Builder:

    def __init__(self, root):

        self.root=root; root.title('BTC OHLCV | Command Builder'); root.geometry('780x820'); root.minsize(600,500)

        self.vars={k:(tk.BooleanVar(value=v) if isinstance(v,bool) else tk.StringVar(value=v)) for k,v in DEFAULTS.items()}

        self.action=tk.StringVar(value='Download data'); self.command=''

        self.presets={}

        try:

            with (ROOT/'command_center.csv').open(encoding='utf-8-sig',newline='') as f:

                self.presets={f"{r['number']}. {r['description']}":r['command'] for r in csv.DictReader(f) if not diagnostic_preset(r['command'])}

        except (OSError,KeyError,csv.Error): pass

        outer=ttk.Frame(root,padding=18); outer.pack(fill='both',expand=True)

        ttk.Label(outer,text='Command builder',font=('TkDefaultFont',22,'bold')).pack(anchor='w')

        ttk.Label(outer,text='Configure an application, build a YAML profile, or copy its command. Nothing is executed.').pack(anchor='w',pady=(4,12))

        # Stage selector follows the framework execution roadmap.
        stage_labels = [
            f'{i+1:02d} — {name}'
            for i, name in enumerate(STAGE_NAMES)
        ]

        stage_actions = {label: [] for label in stage_labels}

        for action, label in ACTION_LABELS.items():
            category = label.split(' | ', 1)[0]
            stage_actions[category].append(action)

        ttk.Label(outer, text='Execution stage').pack(anchor='w')

        stage_selector = ttk.Combobox(
            outer, values=stage_labels, state='readonly'
        )
        stage_selector.current(0)
        stage_selector.pack(fill='x', pady=(0, 4))

        ttk.Label(outer, text='Operation').pack(anchor='w')

        operation = ttk.Combobox(
            outer,
            values=stage_actions[stage_labels[0]],
            state='readonly'
        )
        operation.current(0)
        operation.pack(fill='x', pady=(0, 4))

        def select_stage(event=None):
            operation.configure(
                values=stage_actions[stage_selector.get()]
            )
            operation.current(0)
            self.action.set(operation.get())

        stage_selector.bind(
            '<<ComboboxSelected>>', select_stage
        )
        operation.bind(
            '<<ComboboxSelected>>',
            lambda e: self.action.set(operation.get())
        )

        ttk.Label(
            outer, text='Configuration profile'
        ).pack(anchor='w')

        self.template = 'main'
        selector=self.selector=ttk.Combobox(outer,textvariable=self.vars['config'],values=list_configs(),state='readonly')

        selector.pack(fill='x',pady=4)

        selector.bind('<<ComboboxSelected>>',lambda e:self.apply_profile())

        area=ttk.Frame(outer); area.pack(fill='both',expand=True,pady=12)

        canvas=tk.Canvas(area,highlightthickness=0); scroll=ttk.Scrollbar(area,orient='vertical',command=canvas.yview)

        canvas.configure(yscrollcommand=scroll.set); scroll.pack(side='right',fill='y'); canvas.pack(side='left',fill='both',expand=True)

        self.form=ttk.Frame(canvas); window=canvas.create_window((0,0),window=self.form,anchor='nw')

        self.form.bind('<Configure>',lambda e:canvas.configure(scrollregion=canvas.bbox('all')))

        canvas.bind('<Configure>',lambda e:canvas.itemconfigure(window,width=e.width))

        self.canvas=canvas

        self.form.columnconfigure(1,weight=1)

        self.output=tk.Text(outer,height=5,wrap='word',font='TkFixedFont'); self.output.pack(fill='x'); self.output.configure(state='disabled')

        self.status=tk.StringVar(); ttk.Label(outer,textvariable=self.status,wraplength=700).pack(anchor='w',pady=5)

        bar=ttk.Frame(outer); bar.pack(fill='x'); self.copy=ttk.Button(bar,text='Copy command',command=self.copy_command); self.copy.pack(side='right'); ttk.Button(bar,text='Reset settings',command=self.reset).pack(side='left')

        self.build=ttk.Button(bar,text='Build config',command=self.save_profile,state='disabled'); self.build.pack(side='right',padx=6)

        self.action.trace_add('write',lambda *_:self.render())

        for var in self.vars.values(): var.trace_add('write',lambda *_:self.refresh())

        self.apply_profile()

        self.render()

    def apply_profile(self):

        try:

            name=self.vars['config'].get()
            if name == NEW_PROFILE:
                self.refresh(); return
            cfg,_=load_config(name)
            self.template=name

            for k,v in parser_defaults(cfg).items():

                if k in self.vars:

                    self.vars[k].set(' '.join(map(str,v)) if isinstance(v,list) and k=='rl_lr_factors' else shlex.join(v) if isinstance(v,list) and k=='ensemble_models' else v if isinstance(v,bool) else str(v) if v is not None else 'interactive' if k in ('ensemble_method','ensemble_strategy','online_scope') else '')

            self.vars['ensemble_horizon'].set(str(cfg.horizon))
            self.refresh()

        except (OSError,ValueError) as exc:

            self.status.set(str(exc))

    def field(self,k,label,choices=None):

        r=self.form.grid_size()[1]; ttk.Label(self.form,text=label).grid(row=r,column=0,sticky='w',padx=(0,16),pady=5)

        v=self.vars[k]

        if isinstance(v,tk.BooleanVar): widget=ttk.Checkbutton(self.form,variable=v)

        elif choices: widget=ttk.Combobox(self.form,textvariable=v,values=choices,state='readonly' if k in ('features','normalization','target','activation','activation_res','loss','checkpoint_monitor','early_stopping_monitor','lr_monitor','ensemble_method','ensemble_strategy','online_method','online_scope','online_lr_scheduler') else 'normal')

        else: widget=ttk.Entry(self.form,textvariable=v)

        widget.grid(row=r,column=1,sticky='ew',pady=5)

        if k in ('model_id','online_resume','live_resume'):

            def browse():

                path=filedialog.askdirectory(initialdir=self.vars['experiment_dir'].get() or str(ROOT/'experiments'))

                if path: v.set(path)

            ttk.Button(self.form,text='Browse',command=browse).grid(row=r,column=2)

    def render(self):

        for w in self.form.winfo_children(): w.destroy()

        a=self.action.get(); f=self.field
        self.selector.configure(values=list_configs()+([NEW_PROFILE] if a in BUILD_ACTIONS else []))
        if a not in BUILD_ACTIONS and self.vars['config'].get()==NEW_PROFILE:
            self.vars['config'].set(self.template); self.apply_profile()

        if a=='Command center preset':

            r=ttk.Combobox(self.form,values=list(self.presets),state='readonly'); r.grid(row=0,column=0,columnspan=2,sticky='ew'); r.bind('<<ComboboxSelected>>',lambda e:self.vars['preset'].set(self.presets[r.get()])); f('preset','Editable command');

        elif a in {'Online Deep RL trading','Online classical RL trading','Offline Deep RL trading','Offline classical RL trading','RL live','RL online','RL ensemble','Recover RL'}:
            if a=='Recover RL':
                f('rl_resume','RL experiment ID (blank = select)'); f('recovery_limit','Limit override (blank = saved; 0 = unlimited)')
            else:
                if a in {'Online Deep RL trading','Online classical RL trading','Offline Deep RL trading','Offline classical RL trading'}:
                    f('rl_trade_minutes','Trading interval (blank = YAML or prompt)')
                    if a in {'Offline Deep RL trading','Online Deep RL trading'}:
                        f('rl_config','Deep RL profile/path (blank = YAML or prompt)'); f('deep_rl_learning_rate','Learning rate override'); f('ensemble_models','Expert IDs (optional)')
                        if a=='Offline Deep RL trading': f('deep_rl_episodes','Episodes override')
                    elif a=='Offline classical RL trading': f('rl_episodes','Training episodes')
                if a in {'RL live','RL online','Offline Deep RL trading','Online Deep RL trading'}: f('model_id','Model ID (optional)')
                if a in {'RL live','RL online','RL ensemble'}:
                    for k in ('rl_alpha','rl_epsilon','rl_cap'): f(k,k.replace('_',' ')+' (optional)')
                if a in {'Online Deep RL trading','Online classical RL trading','Offline Deep RL trading','Offline classical RL trading'}:
                    for k in ('rl_fee_bps','rl_slippage_bps','rl_funding_bps','rl_drawdown_limit'): f(k,k.replace('_',' ')+' (optional)')
                if a in {'RL online','RL ensemble'}:
                    f('online_method','Online method',('incremental','epoch')); f('online_learning_rate','Online learning rate'); f('online_interval','Interval (optional)'); f('online_days','History days (optional)'); f('online_lr_scheduler','Online LR scheduler',ONLINE_LR_CHOICES)
                    for k in ONLINE_LR_DEFAULTS:
                        if k!='online_lr_scheduler': f(k,k.replace('_',' '))
                if a=='RL ensemble':
                    f('ensemble_horizon','Target horizon (optional)'); f('ensemble_models','Expert IDs (optional)'); f('ensemble_method','Method',('mean','learned','interactive')); f('ensemble_strategy','Strategy',('architectural','temporal','hybrid','interactive')); f('online_scope','Scope',('experts','fusion','both','interactive'))
            if a in {'RL live','RL online','RL ensemble'}:
                f('live_limit','Forecast limit (0 = unlimited)'); f('no_live_plot','Disable live dashboard')
                f('calibration_window','Calibration window'); f('calibration_minimum','Calibration minimum')
            if a in {'Offline classical RL trading','Offline Deep RL trading'}: f('data','Dataset override (market input for Deep RL)')
            if a=='Offline classical RL trading':
                f('days','Historical days (0 = all)'); f('rl_alpha','RL alpha'); f('rl_epsilon','RL epsilon')
            if a in {'Online Deep RL trading','Online classical RL trading'}:
                f('live_limit','Elapsed minutes (0 = unlimited)'); f('no_live_plot','Disable live dashboard')
                if a=='Online classical RL trading':
                    for k in ('rl_alpha','rl_epsilon'): f(k,k.replace('_',' ')+' (optional)')
            if a!='Recover RL': f('exp_name','Experiment name (sequential ID)')
            f('experiment_dir','Experiment directory')
        elif a=='Recover online session':

            f('online_resume','Experiment ID (blank = select)'); f('experiment_dir','Experiment directory (optional)'); f('exp_name','Experiment name (optional; sequential ID)'); f('no_live_plot','Disable live dashboard'); f('live_limit','Forecast limit (0 = unlimited)')

        elif a=='Experiment sifting':
            f('experiment_dir','Experiment directory (optional)')

        elif a=='Reopen dashboard': f('dashboard','Evaluation experiment folder')

        elif a in {'Live ensemble','Online ensemble','Online individual'}:

            if a!='Online individual':

                f('ensemble_method','Ensemble method',('mean','learned','interactive'))

                f('ensemble_strategy','Ensemble strategy',('architectural','temporal','hybrid','interactive'))

                f('ensemble_horizon','Target horizon (blank = prompt)',('5','10','15','30','60','120','180'))

                f('ensemble_models','Expert IDs (space-separated, optional)')

            else: f('model_id','Model ID (optional)')

            if a=='Live ensemble':
                f('online_learning_rate','Learned fusion LR'); f('online_lr_scheduler','Learned fusion LR scheduler',ONLINE_LR_CHOICES)
                for key in ONLINE_LR_DEFAULTS:
                    if key!='online_lr_scheduler': f(key,key.replace('_',' ').capitalize())
            if a in ONLINE:

                f('online_method','Online learning method',('incremental','epoch'))

                if a=='Online ensemble': f('online_scope','Adaptation scope',('interactive','experts','fusion','both'))

                f('online_learning_rate','Online learning rate'); f('online_interval','Interval minutes (blank = default)')

                f('online_lr_scheduler','Online LR scheduler',ONLINE_LR_CHOICES)
                for key in ONLINE_LR_DEFAULTS:
                    if key!='online_lr_scheduler': f(key,key.replace('_',' ').capitalize())
                f('online_days','Window for all-history experts (optional)'); f('online_resume','Previous online experiment ID (optional)')

            f('no_live_plot','Disable live dashboard'); f('live_limit','Forecast limit (0 = unlimited)')

            f('calibration_window','Calibration window'); f('calibration_minimum','Calibration minimum')

            f('exp_name','Experiment name (optional; sequential ID)'); f('experiment_dir','Experiment directory (optional)')

        elif a in {'Resume experiment suite','Resume multi-config suite'}:
            f('exp_name','Suite ID (blank = select)'); f('experiment_dir','Experiment directory (optional)')
        elif a=='Multi-config suite':
            f('suite_configs','YAML profiles (space-separated)'); f('suite_epochs','Total epoch budget (blank = inherit)')
            f('suite_features','Suite features (blank = inherit)'); f('suite_normalizations','Suite norms (blank = inherit)'); f('suite_seeds','Suite seeds (blank = inherit)'); f('suite_losses','Suite losses (blank = inherit)'); f('suite_calibrate','Include calibration')
            f('calibration_window','Calibration window'); f('calibration_minimum','Calibration minimum')
            f('exp_name','Experiment name (optional; sequential ID)'); f('data','Dataset override (optional)'); f('experiment_dir','Experiment directory (optional)')
        elif a not in {'Download data','CLI help','Command center','Regression tests'}:

            if a!='Update data': f('days','Historical days (0 = all)',('7','30','60','90','180','365','0'))

            if a in MODEL:

                f('features','Feature set',FEATURES); f('normalization','Normalization',NORMS)

                f('target','Prediction target',('absolute','difference','return','log_return')); f('horizon','Prediction horizon (minutes)',('1','5','10','15','30','60','120','180','240'))

                if a in BUILD_ACTIONS: f('lookback','Lookback (observations; save via Build config)')

                f('model','Architecture name',tuple(sorted(p.stem for p in (ROOT/'architectures').glob('*.py') if not p.name.startswith(('_','dqn_')))))

                for k,l in [('heads','Attention heads'),('key_dim','Key dimension'),('blocks','Attention blocks'),('ff_dim','Feed-forward dimension')]: f(k,l)

                f('activation','Dense activation (swish = SiLU)',ACTIVATIONS)

                f('activation_res','Residual activation',ACTIVATIONS)

                f('loss','Expert loss (saved model ID takes precedence)',LOSS_NAMES)

                f('train_fraction','Training fraction'); f('validation_fraction','Validation fraction')

            if a in TRAIN or a in EVAL: f('batch_size','Batch size',('32','64','100','128','256','512','1024'))

            if a in TRAIN:

                for k,l in [('epochs','Maximum epochs'),('patience','Early stopping patience'),('learning_rate','Learning rate'),('seed','Random seed'),('shuffle','Shuffle training samples')]: f(k,l)

                f('checkpoint_monitor','Best checkpoint metric',MONITORS)
                f('early_stopping_monitor','Early stopping metric',MONITORS)
                f('lr_monitor','Plateau LR metric',MONITORS)

                f('optimizer','Optimizer',('adam','adamw'))

                f('lr_scheduler','LR scheduler',('none','plateau','cosine','reinforcement'))
                if a in BUILD_ACTIONS:
                    for k in ('rl_lr_factors','rl_lr_max_ratio','rl_lr_alpha','rl_lr_epsilon'): f(k,k+' (YAML; Build config)')

                for k,l in [('weight_decay','Weight decay (AdamW)'),('clipnorm','Global gradient clip norm (0 = off)'),('lr_patience','Plateau patience'),('lr_factor','Plateau factor'),('min_lr','Minimum LR'),('warmup_epochs','Warmup epochs')]: f(k,l)

            if a in EVAL: f('plot','Open dashboard')

            if a=='Evaluate validation': f('calibrate','Enable calibration')

            if a in EVAL | LIVE | {'Load model','Resume training'}: f('model_id','Model ID (optional; restores saved settings)')

            if a in LIVE: f('no_live_plot','Disable live dashboard'); f('live_limit','Forecast limit (0 = unlimited)')

            if a=='Recover live session': f('live_resume','Previous live experiment ID (blank = select)')

            if a in {'Experiment suite','Resume experiment suite'}:

                f('suite_features','Suite features (blank = inherit)'); f('suite_normalizations','Suite norms (blank = inherit)'); f('suite_seeds','Suite seeds (blank = inherit)'); f('suite_losses','Suite losses (space-separated; blank = inherit)', LOSS_NAMES); f('suite_calibrate','Include calibration')

            if a in {'Evaluate validation','Live forecasting','Experiment suite','Resume experiment suite'}: f('calibration_window','Calibration window'); f('calibration_minimum','Calibration minimum')

            if a=='Update data': f('buffer_minutes','Update buffer (minutes)')

            f('exp_name','Experiment name (optional; sequential ID)'); f('data','Dataset override (optional)'); f('experiment_dir','Experiment directory (optional)')

        self.canvas.yview_moveto(0); self.refresh()

    def refresh(self):

        a=self.action.get(); v={k:x.get() for k,x in self.vars.items()}

        self.build.configure(state='normal' if a in BUILD_ACTIONS and v['config']==NEW_PROFILE else 'disabled')
        try:

            if a in BUILD_ACTIONS and v['config']!=NEW_PROFILE and int(v['lookback'])!=load_config(v['config'])[0].lookback:
                raise ValueError('Lookback is YAML-only. Select New... and Build config to save changes.')
            if a in BUILD_ACTIONS and v['config']!=NEW_PROFILE:
                cfg=load_config(v['config'])[0]
                if [float(x) for x in v['rl_lr_factors'].split()]!=cfg.rl_lr_factors or any(float(v[k])!=getattr(cfg,k) for k in ('rl_lr_max_ratio','rl_lr_alpha','rl_lr_epsilon')):
                    raise ValueError('RL controller settings are YAML-only. Select New... and Build config.')
            self.command=build_command(a,v); msg='Ready to copy. Run from BTC_Pred in your activated environment.'

            if a=='Multi-config suite': msg=f"{len(v['suite_configs'].split()) * math.prod(max(1,len(v[k].split())) for k in ('suite_features','suite_normalizations','suite_seeds','suite_losses'))} independent models; each YAML retains its settings; top profile selector ignored. "+msg
            if a=='Experiment suite': msg=f"{math.prod(max(1,len(v[k].split())) for k in ('suite_features','suite_normalizations','suite_seeds','suite_losses'))} independent models; prefixed report files in reserved _suites directory; evaluations nested under models. "+msg

            if a in EVAL | LIVE | {'Resume training','Load model'}: msg+=' Explicit model IDs restore saved settings; resume uses the epoch field as additional epochs and accepts intact checkpoints from failed or interrupted runs.'

            if a in {'Resume experiment suite','Resume multi-config suite'}: msg+=' Saved suite settings are restored; choose continuation or fine-tuning in the terminal.'

            if a=='Recover live session': msg+=' Calibration settings are restored from the checkpoint.'

            if (a=='Recover online session' or a in ONLINE) and v['online_resume'].strip():

                from framework.experiment_resolver import resolve

                from framework.registry import read

                folder=resolve(v['experiment_dir'] or ROOT/'experiments',v['online_resume'],'online_config.json')

                saved=read(folder/'online_config.json')

                msg=f"Saved: {saved['method']} / {saved['online_method']} / {saved['scope']} / {saved['horizon']}m / {len(saved['experts'])} expert(s). "+msg

            if a in ONLINE or a in {'RL online','RL ensemble'}: msg+=' Expert losses are inherited from saved models. Fresh learned fusion uses YAML fusion_loss (built-in MSE fallback); recovery retains the saved loss.'
            if a=='Live ensemble': msg+=' Fresh learned fusion uses the selected YAML fusion_loss (built-in MSE fallback).'
            if a in {'Offline Deep RL trading','Online Deep RL trading'}: msg+=' DQN loss is set in the selected Deep RL YAML profile (Huber, MSE or MAE).'

            if a=='Experiment sifting': msg+=' Select 25%, 50% or 75% in the terminal; review and confirm permanent deletion.'

            if a=='Evaluate test': msg+=' Reserve test data for final assessment.'

        except (ValueError,OSError,KeyError) as e: self.command=''; msg=str(e)

        self.output.configure(state='normal'); self.output.delete('1.0','end'); self.output.insert('1.0',self.command); self.output.configure(state='disabled'); self.status.set(msg); self.copy.configure(state='normal' if self.command else 'disabled')

    def save_profile(self):
        action=self.action.get(); v={k:x.get() for k,x in self.vars.items()}
        if action not in BUILD_ACTIONS or v['config']!=NEW_PROFILE: return
        try:
            values=config_values(action,v,self.template)
            name=simpledialog.askstring('Build config','Configuration name:',parent=self.root)
            if name is None: return
            name=name.strip()
            if not re.fullmatch(r'[A-Za-z0-9_-]+',name): raise ValueError('Expected a configuration name, not a path')
            path=ROOT/'configs'/(name+'.yaml')
            exists=path.exists()
            if exists and not messagebox.askyesno('Overwrite configuration?',f'Replace {path.name}?',parent=self.root): return
            with path.open('w' if exists else 'x',encoding='utf-8') as out:
                yaml.safe_dump(values,out,sort_keys=False)
                optional={'model_id':'EXPERIMENT_ID','ensemble_models':'[EXPERT_1, EXPERT_2]','ensemble_strategy':'architectural','ensemble_method':'mean','online_scope':'both','rl_config':'dqn01','deep_input_mode':'hybrid','rl_trade_minutes':'1'}
                out.write('\n# Optional user decisions (uncomment when relevant)\n')
                for key,value in optional.items():
                    if key not in values: out.write(f'# {key}: {value}\n')
            self.vars['config'].set(name); self.apply_profile(); self.render()
            self.status.set(f'Saved configs/{name}.yaml. Ready to copy command.')
        except (ValueError,OSError,KeyError) as exc:
            messagebox.showerror('Build config',str(exc),parent=self.root)

    def copy_command(self):

        if self.command: self.root.clipboard_clear(); self.root.clipboard_append(self.command); self.status.set('Copied to clipboard. Paste into your terminal.')

    def reset(self):

        for k,v in DEFAULTS.items(): self.vars[k].set(v)

        self.apply_profile()

        self.render()



if __name__=='__main__':

    root=tk.Tk(); Builder(root); root.mainloop()

