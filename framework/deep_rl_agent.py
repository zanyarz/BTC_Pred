"""Double DQN with bounded replay; frozen target network."""
from framework.device import device_call, device_scope, on_device, model_inputs
from collections import deque
import numpy as np
from framework.deep_rl_models import build_model
from framework.deep_rl_state import state_shape, lookback

def effective_replay_config(cfg, train_bars):
    """Cap replay sizes for short episodes without mutating the profile.

    TradingEnv starts at bar 1 and ends at the final bar. Reserve roughly
    half of a full episode for updates; early drawdown exits can shorten it.
    """
    transitions = int(train_bars) - max(1, lookback(cfg)-1) - 1
    if transitions < 2:
        raise ValueError('Need at least two training transitions for Deep RL')
    effective = dict(cfg)
    effective['replay_warmup'] = min(cfg['replay_warmup'], max(1, transitions // 2))
    effective['batch_size'] = min(cfg['batch_size'], effective['replay_warmup'])
    return effective

class DeepAgent:
    @on_device('Deep RL construction')
    def __init__(self,width,cfg):
        import tensorflow as tf
        from tensorflow import keras
        keras.utils.set_random_seed(cfg['seed']); self.cfg=cfg
        self.rng=np.random.default_rng(cfg['seed']); self.model=build_model(width,cfg)
        self.target=keras.models.clone_model(self.model); self.target.set_weights(self.model.get_weights())
        self.replay=deque(maxlen=cfg['replay_capacity']); self.steps=0; self.updates=0
        self.width = width
        self.bind_training()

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
