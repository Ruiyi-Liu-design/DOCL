import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch

from model import core, ablation_adapter, pair_sampling
from model.paper_studies import load_protocol, recipes, study_methods
from run_unified_benchmark import run_method
from analyze_results import collect, summarize
from utils.records import sha256, write_json


class PaperStudyTests(unittest.TestCase):
    def test_exact_grid_and_shared_anchor(self):
        p = load_protocol()
        self.assertEqual(len(p['datasets']), 24)
        self.assertEqual(len(study_methods(p, 'ablation')), 6)
        self.assertEqual(len(study_methods(p, 'sensitivity')), 56)
        all_methods = study_methods(p, 'paper')
        self.assertEqual(len(all_methods), 61)
        self.assertEqual(all_methods.count('DOCL'), 1)
        self.assertNotIn('l0.1_c0.25', all_methods)
        self.assertEqual(len(set(all_methods)), len(all_methods))
        self.assertEqual(ablation_adapter.fixed_margin(.25), p['fixed_margin_value'])

    def test_curriculum_pair_partition_covers_each_ordered_pair_once(self):
        bands = pair_sampling.canonical_bands()
        self.assertEqual(bands.shape, (3,392,2))
        expected = {(w,s) for w in range(1,50) for s in range(w+1,50)}
        self.assertEqual({tuple(v) for v in bands.reshape(-1,2)}, expected)

    def test_temporary_loss_replacement_restores_after_exception(self):
        old = (core.cosine_order_loss, core.ordered_contrastive_loss, core._EPOCH_SINK)
        with patch.object(core, 'train100', side_effect=RuntimeError('test interruption')):
            with self.assertRaisesRegex(RuntimeError, 'test interruption'):
                ablation_adapter.train100(None,None,42,8,'cpu',.1,.25,
                                          method='fixed_margin',learning_rate=.002)
        self.assertEqual(old, (core.cosine_order_loss, core.ordered_contrastive_loss, core._EPOCH_SINK))

    def test_runner_saves_auditable_control_and_resume_verifies(self):
        p = load_protocol()
        config = dict(paper_study='ablation', method_recipes=recipes(p), datasets=['synthetic'],
                      training_seeds=[42], input_sha256={'synthetic':'source'}, methods=['fixed_margin'],
                      single_score_methods=[], scoring_seed_offsets=p['scoring_seed_offsets'], epochs=100)
        split = dict(dataset='synthetic',seed=42,batch_size=8,test_labels=[0,1,0,1],test_indices=[7,1,8,3],
                     preprocessing={'source_sha256':'source'})
        x = np.zeros((4,5), np.float32)
        fake = torch.nn.Linear(5,5)
        fake.training_record = {'epochs':100}
        fake.optimizer_record = {}
        fake.scoring_rng = {}
        with TemporaryDirectory() as temp:
            root = Path(temp)
            seed_dir = root/'synthetic/seed42'
            seed_dir.mkdir(parents=True)
            split_path = seed_dir/'split.json'
            write_json(split_path,split)
            path = seed_dir/'fixed_margin'
            with patch('run_unified_benchmark.ROOT', root), \
                 patch('model.paper_studies.train',return_value=(fake,None)) as fit, \
                 patch('run_unified_benchmark.reconstruct',return_value=np.array([.1,.8,.3,.9])):
                run_method(path,split_path,'fixed_margin',None,x,x,split,torch.device('cpu'),config,None)
                run_method(path,split_path,'fixed_margin',None,x,x,split,torch.device('cpu'),config,None)
                self.assertEqual(fit.call_count,1)
            # collect recomputes both metrics from the saved score file and validates row IDs.
            rows,times = collect(root,config)
            self.assertEqual(len(rows),2)
            self.assertEqual([r['bank'] for r in rows],['A','B'])
            checkpoint = torch.load(path/'model.pt',map_location='cpu',weights_only=True)
            self.assertIn('training',checkpoint)
            self.assertIn('optimizer',checkpoint)

    def test_control_differences_use_matched_dataset_seed_and_banks(self):
        config = dict(paper_study='ablation', datasets=['d'], training_seeds=[42,43,44],
                      methods=['DOCL','fixed_margin'], scoring_seed_offsets={'A':2,'B':12}, epochs=100)
        rows=[];times=[]
        for method,value in [('DOCL',.6),('fixed_margin',.5)]:
            for seed in config['training_seeds']:
                for bank in ['A','B']:
                    rows.append(dict(dataset='d',seed=seed,method=method,bank=bank,
                                     **{'AP':value,'PR-AUC':value,'ROC-AUC':value}))
                times.append(dict(dataset='d',seed=seed,method=method,train_seconds=1,
                                  score_A_seconds=1,score_B_seconds=1))
        _,pairs,summary=summarize(config,rows,times)
        self.assertEqual(len(pairs),3)
        self.assertAlmostEqual(summary['DOCL_minus_fixed_margin_pp']['AP'],10)


if __name__ == '__main__':
    unittest.main()
