import unittest, threading, time
import numpy as np
from framework.async_training import TrainingWorker
from framework.online_learning import train_generation,choose_scope

class Fake:
    def __init__(self): self.n=0; self.steps=0
    def train_on_batch(self,x,y): self.n+=1; self.steps+=1
    def fit(self,x,y,**kw): self.n+=len(y); self.steps+=1
    def get_weights(self): return [np.array([self.n])]

class AsyncTests(unittest.TestCase):
    def test_nonblocking_single_flight(self):
        w=TrainingWorker(); gate=threading.Event()
        try:
            self.assertTrue(w.submit(lambda: (gate.wait(2),42)[1]))
            self.assertIsNone(w.poll()); self.assertFalse(w.submit(lambda: 0)); gate.set()
            w.close(); self.assertEqual(w.poll(),42)
        finally: gate.set(); w.close()
    def test_failure(self):
        w=TrainingWorker()
        def fail(): raise ValueError('failed')
        w.submit(fail); w.close()
        with self.assertRaises(ValueError): w.poll()
    def test_modes_scopes_strategies(self):
        for strategy in ('architectural','temporal','hybrid'):
            for mode in ('incremental','epoch'):
                for method,scope in [('mean','experts'),('learned','experts'),('learned','fusion'),('learned','both'),('individual','experts')]:
                    with self.subTest(strategy=strategy,mode=mode,method=method,scope=scope):
                        self.assertEqual(choose_scope(method,scope),scope)
                        a,b=Fake(),Fake(); f=Fake(); models=[a,b] if scope!='fusion' else [None,None]; fusion=f if scope!='experts' else None
                        batch=(np.ones((3,1)),np.ones(3)); rows=[([1],1)]*3
                        for _ in range(2): train_generation(models,fusion,[batch,batch],rows,mode,[2,2])
                        self.assertEqual(a.n,6 if scope!='fusion' else 0); self.assertEqual(f.n,6 if scope!='experts' else 0)
                        self.assertEqual(a.steps,(6 if mode=='incremental' else 2) if scope!='fusion' else 0)
    def test_invalid_scope(self):
        with self.assertRaises(ValueError): choose_scope('mean','both')
        with self.assertRaisesRegex(ValueError,'online_scope'): choose_scope('learned')
    def test_consecutive_publication(self):
        a=Fake(); w=TrainingWorker(); serving=Fake()
        try:
            for generation in (1,2):
                self.assertTrue(w.submit(train_generation,[a],None,[(np.ones((1,1)),np.ones(1))],[],'incremental',[1]))
                while not w.job.done(): time.sleep(.001)
                weights=w.poll(); serving.n=int(weights[0][0][0])
                self.assertEqual(serving.n,generation)
                self.assertEqual(a.steps,generation)
        finally: w.close()
    def test_iteration_guard(self):
        from types import SimpleNamespace
        a=Fake(); a.optimizer=SimpleNamespace(iterations=10)
        batch=(np.ones((1,1)),np.ones(1))
        with self.assertRaisesRegex(ValueError,'expected \\+1'):
            train_generation([a],None,[batch],[],'incremental',[1])
        def step(x,y):
            a.train_on_batch(x,y); a.optimizer.iterations+=1
        train_generation([a],None,[batch],[],'incremental',[1],steps={id(a):step})
        self.assertEqual(a.optimizer.iterations,11)
    def test_tensorflow_step_and_recovery(self):
        try: import tensorflow as tf
        except ImportError: self.skipTest('TensorFlow unavailable')
        from framework.online_learning import make_incremental_step,optimizer_iteration
        from tempfile import TemporaryDirectory
        from pathlib import Path
        def model():
            m=tf.keras.Sequential([tf.keras.Input((2,)),tf.keras.layers.Dense(1,kernel_initializer='ones')])
            m.compile(optimizer=tf.keras.optimizers.AdamW(1e-4),loss='mse',metrics=['mae']); return m
        a,b=model(),model(); b.set_weights(a.get_weights())
        x=np.ones((1,2),dtype='float32'); y=np.ones(1,dtype='float32')
        step=make_incremental_step(a,tf)
        for _ in range(6):
            step(x,y); b.train_on_batch(x,y)
        self.assertEqual(optimizer_iteration(a),6)
        for u,v in zip(a.get_weights(),b.get_weights()): np.testing.assert_allclose(u,v,rtol=1e-5,atol=1e-6)
        with TemporaryDirectory() as d:
            path=Path(d)/'model.keras'; a.save(path); c=tf.keras.models.load_model(path)
            self.assertEqual(optimizer_iteration(c),6)
            for u,v in zip(a.optimizer.variables,c.optimizer.variables): np.testing.assert_allclose(u.numpy(),v.numpy())
            make_incremental_step(c,tf)(x,y); step(x,y)
            self.assertEqual(optimizer_iteration(c),7)
            for u,v in zip(a.get_weights(),c.get_weights()): np.testing.assert_allclose(u,v,rtol=1e-5,atol=1e-6)
