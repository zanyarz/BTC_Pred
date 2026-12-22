import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from config import Config
from framework.experiment import Experiment
from framework.experiment_paths import CATEGORIES, folders
from framework.experiment_resolver import resolve

class HierarchyTests(unittest.TestCase):
    def test_categories_and_global_names(self):
        with TemporaryDirectory() as d:
            root=Path(d).resolve()
            for i, category in enumerate(CATEGORIES,1):
                with Experiment(Config(),False,root,exp_name='custom',category=category) as run:
                    self.assertEqual(run.path,root/category/f'custom_{i:03}')
                    self.assertTrue(resolve(root,run.id).samefile(run.path))
                    (run.path/'online_snapshots').mkdir()
            self.assertEqual(len(list(folders(root))),len(CATEGORIES))
            with self.assertRaises(ValueError): resolve(root,root/'offline')
    def test_relocated_parent_and_recovery(self):
        with TemporaryDirectory() as d:
            root=Path(d).resolve()
            with Experiment(Config(),False,root,train=True,exp_name='run05') as run:
                old=run.path; ident=run.id
            (root/'offline').mkdir(); new=old.rename(root/'offline'/ident)
            self.assertTrue(resolve(root,ident).samefile(new))
            with Experiment(Config(),False,root,train=True,parent_id=ident,category='offline') as run:
                self.assertEqual(run.path,new.parent/(ident+'_r01'))
            with Experiment(Config(),False,root,resume_id=ident) as run:
                self.assertEqual(run.path,new)
            with Experiment(Config(),True,new/'evaluations'/'validation',exp_name='validation') as run:
                self.assertEqual(run.path.parent,new/'evaluations'/'validation')
            self.assertEqual(len(list(folders(root))),2)
