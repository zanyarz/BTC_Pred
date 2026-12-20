import unittest, json, shlex
from framework.online_scheduler import DEFAULTS, initial, advance, observe, validate
from main_command_builder import DEFAULTS as GUI, build_command

class OnlineSchedulerTests(unittest.TestCase):
    def test_constant(self):
        s=initial(1e-5)
        for _ in range(100): self.assertEqual(advance(s,[0,0,0],1e-5,DEFAULTS),1e-5)
    def test_cosine_and_resume(self):
        o=dict(DEFAULTS,online_lr_scheduler='cosine_restart',online_lr_cycle=4)
        s=initial(1.)
        rates=[advance(s,[0,0,0],1.,o) for _ in range(4)]
        self.assertTrue(all(a>b for a,b in zip(rates,rates[1:])))
        self.assertEqual(advance(json.loads(json.dumps(s)),[0,0,0],1.,o),1.)
    def test_plateau(self):
        o=dict(DEFAULTS,online_lr_scheduler='plateau',online_lr_window=2,online_lr_patience=1)
        s=initial(1.)
        self.assertEqual(advance(s,[2,2,2],1.,o),1.)
        self.assertEqual(advance(s,[4,4,4],1.,o),.5)
        self.assertEqual(advance(s,[4,4,4],1.,o),.5)
    def test_adaptive(self):
        o=dict(DEFAULTS,online_lr_scheduler='adaptive',online_lr_window=2)
        s=initial(1.)
        self.assertEqual(advance(s,[2,2,2],1.,o),1.)
        self.assertEqual(advance(s,[4,6,4],1.,o),2.)
        self.assertEqual(advance(s,[6,7,6],1.,o),1.)
    def test_observe(self):
        t=[0,0.,0.]; observe(t,105,102,100); self.assertEqual(t,[1,3,2])
    def test_validation(self):
        with self.assertRaises(ValueError): validate(dict(DEFAULTS,online_lr_cycle=0))
    def test_builder(self):
        for mode in ('cosine_restart','plateau','adaptive'):
            cmd=shlex.split(build_command('Online individual',dict(GUI,online_lr_scheduler=mode,online_lr_cycle='12')))
            self.assertEqual(cmd[cmd.index('--online-lr-scheduler')+1],mode)
            self.assertEqual(cmd[cmd.index('--online-lr-cycle')+1],'12')
