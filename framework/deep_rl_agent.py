"""Double DQN with bounded replay; frozen target network."""
from framework.device import device_call, device_scope, on_device, model_inputs
from collections import deque
import numpy as np
from framework.deep_rl_models import build_model
from framework.deep_rl_state import state_shape, lookback

def effective_replay_config(cfg, train_bars):
    """Validate episode length and preserve configured replay sizes."""
    transitions = int(train_bars) - max(1, lookback(cfg)-1) - 1
    if transitions < 2:
        raise ValueError('Need at least two training transitions for Deep RL')
    return dict(cfg)

class DeepAgent:
    @on_device('Deep RL construction')
    def __init__(self,width,cfg,online=False):
        import tensorflow as tf
        from tensorflow import keras
        keras.utils.set_random_seed(cfg['seed']); self.cfg=cfg
        self.rng=np.random.default_rng(cfg['seed']); self.model=build_model(width,cfg)
        self.target=keras.models.clone_model(self.model); self.target.set_weights(self.model.get_weights())
        self.replay=deque(maxlen=cfg['replay_capacity']); self.steps=0; self.updates=0
        self.width = width
        self.online = online
        self.lr_controller = self.make_lr_controller()
        self.bind_training()

    def make_lr_controller(self, state=None):
        c = self.cfg
        if c.get('online_lr_scheduler' if self.online else 'lr_scheduler', 'constant') != 'reinforcement':
            if state is not None: raise ValueError('Unexpected LR controller recovery state')
            return None
        from framework.rl_lr_scheduler import ReinforcementLR
        base = c['learning_rate']
        return ReinforcementLR(base, base*c['rl_lr_min_ratio'], base*c['rl_lr_max_ratio'],
                               c['rl_lr_factors'], c['seed'], c['rl_lr_alpha'], c['rl_lr_epsilon'], state=state)

    def lr_feedback(self, mean_reward):
        # Positive lower-is-better transform of signed trading reward.
        if self.lr_controller is not None:
            metric = float(np.exp(-np.clip(mean_reward, -20., 20.)))
            lr = float(self.model.optimizer.learning_rate.numpy())
            self.model.optimizer.learning_rate.assign(self.lr_controller.step(metric, lr))

    def lr_state(self):
        return self.lr_controller.dump() if self.lr_controller is not None else None

    def restore_lr(self, state):
        if self.lr_controller is not None and state is None:
            raise ValueError('Missing reinforcement LR recovery state')
        self.lr_controller = self.make_lr_controller(state)

    def bind_training(self):
        import tensorflow as tf
        cfg = self.cfg
        # Build optimizer slots before tracing and reuse one fixed-shape training graph.
        self.model.optimizer.build(self.model.trainable_variables)
        @tf.function(input_signature=[
            tf.TensorSpec((cfg['batch_size'], *state_shape(self.width, cfg)),tf.float32),
            tf.TensorSpec((cfg['batch_size'],3),tf.float32)])
        def train_step(states,targets):
            with device_scope('Deep RL training'):
                with tf.GradientTape() as tape:
                    inputs=model_inputs(self.model, states)
                    predictions=self.model(inputs,training=True)
                    loss=self.model.compute_loss(x=inputs,y=targets,y_pred=predictions)
                variables=self.model.trainable_variables
                gradients=tape.gradient(loss,variables)
                self.model.optimizer.apply_gradients(zip(gradients,variables))
                return loss
        self._train_step=train_step

    @on_device('Deep RL inference')
    def choose(self,s,training=True):
        c=self.cfg; eps=c['epsilon_end']+(c['epsilon_start']-c['epsilon_end'])*max(0,1-self.steps/c['epsilon_decay_steps'])
        if training and self.rng.random()<eps: return int(self.rng.integers(3))
        return int(np.argmax(np.asarray(self.model(model_inputs(self.model, s[None]),training=False))[0]))
    @on_device('Deep RL training')
    def observe(self,s,a,r,ns,done):
        self.replay.append((s,a,r,ns,done)); self.steps+=1; c=self.cfg
        if len(self.replay)<c['replay_warmup'] or self.steps%c['train_interval']: return None
        rows=[self.replay[i] for i in self.rng.choice(len(self.replay),c['batch_size'],replace=False)]
        s,a,r,ns,d=map(np.asarray,zip(*rows)); idx=np.arange(len(a))
        q=np.asarray(self.model(model_inputs(self.model, s),training=False)).copy(); future=np.asarray(self.target(model_inputs(self.target, ns),training=False))
        v=future[idx,np.argmax(np.asarray(self.model(model_inputs(self.model, ns),training=False)),axis=1)] if c['double_dqn'] else future.max(1)
        q[idx,a]=r+c['gamma']*(1-d.astype(float))*v
        loss=float(self._train_step(s.astype(np.float32,copy=False),q.astype(np.float32,copy=False))); self.updates+=1
        if self.updates%c['target_update_interval']==0: self.target.set_weights(self.model.get_weights())
        return loss
