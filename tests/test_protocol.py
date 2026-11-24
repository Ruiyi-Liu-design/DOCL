import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from analyze_results import collect, summarize, audit_coverage
from utils.data import split_indices
from utils.records import metrics_for, score_seeds, sha256, write_json, read_json, method_output


class ProtocolTests(unittest.TestCase):
    def test_failed_attempt_keeps_evidence_and_is_not_retried(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)/'DOCL'
            with self.assertRaisesRegex(RuntimeError, 'synthetic failure'):
                with method_output(path) as work:
                    (work/'evidence.txt').write_text('retained', encoding='utf8')
                    raise RuntimeError('synthetic failure')
            work = path.with_name('.DOCL.inprogress')
            self.assertEqual((work/'evidence.txt').read_text('utf8'), 'retained')
            self.assertEqual(read_json(work/'failure.json')['error_type'], 'RuntimeError')
            with self.assertRaises(FileExistsError):
                with method_output(path): self.fail('A failed attempt was retried')

    def test_missing_and_failed_cases_are_not_complete(self):
        config = dict(datasets=['example'], training_seeds=[42], methods=['DOCL', 'DDAE-C'])
        with TemporaryDirectory() as temp:
            root = Path(temp)
            failed = root/'example/seed42/.DOCL.inprogress'
            failed.mkdir(parents=True)
            write_json(failed/'failure.json', dict(error='retained failure'))
            rows, times, coverage, complete = audit_coverage(root, config)
            self.assertEqual(complete, [])
            self.assertEqual(rows, [])
            self.assertEqual([r['status'] for r in coverage], ['FAILED_PRESERVED', 'MISSING'])

    def test_average_precision_is_distinct_from_trapezoidal_pr(self):
        result = metrics_for(np.array([0, 1, 0, 1]), np.array([.8, .6, .4, .2]))
        self.assertNotEqual(result['AP'], result['PR-AUC'])

    def test_legacy_split_keeps_all_test_rows_in_order(self):
        labels = np.array([0, 1, 0, 0, 1, 0, 0, 1])
        train, test = split_indices(labels, 42)
        np.testing.assert_array_equal(train, [2, 6])
        np.testing.assert_array_equal(test, [3, 0, 5, 1, 4, 7])

    def test_paired_summary_averages_banks_before_seeds(self):
        config = {
            "datasets": ["example"],
            "training_seeds": [42, 43],
            "methods": ["DDAE", "DOCL"],
            "scoring_seed_offsets": {"A": 2000000, "B": 12000000},
            "epochs": 100,
        }
        rows = []
        timings = []
        for method, shift in (("DDAE", 0), ("DOCL", 0.1)):
            for seed, base in ((42, 0.2), (43, 0.4)):
                identity = {"dataset": "example", "seed": seed, "method": method}
                for bank, offset in (("A", 0), ("B", 0.2)):
                    value = base + offset + shift
                    rows.append({**identity, "bank": bank, "AP": value, "ROC-AUC": value, "PR-AUC": value})
                timings.append({**identity, "train_seconds": 3, "score_A_seconds": 1, "score_B_seconds": 2})
        _, paired, summary = summarize(config, rows, timings)
        self.assertAlmostEqual(summary["methods"]["DDAE"]["metrics_percent"]["AP"], 40)
        self.assertAlmostEqual(summary["methods"]["DDAE"]["macro_seed_sd_pp"]["AP"], 2 ** 0.5 * 10)
        self.assertAlmostEqual(summary["methods"]["DOCL"]["mean_score_seconds_per_bank"], 1.5)
        self.assertEqual(len(paired), 2)
        self.assertAlmostEqual(summary["DOCL_minus_DDAE_pp"]["AP"], 10)

    def test_collect_recomputes_metrics_and_detects_tampering(self):
        config = {
            "datasets": ["example"],
            "input_sha256": {"example": "source"},
            "training_seeds": [42],
            "methods": ["DDAE", "DOCL"],
            "scoring_seed_offsets": {"A": 2000000, "B": 12000000},
        }
        labels = np.array([0, 1, 0, 1])
        indices = np.array([3, 7, 4, 8])
        scores = np.array([0.1, 0.3, 0.2, 0.4])
        with TemporaryDirectory() as temp:
            root = Path(temp)
            seed_dir = root / "example" / "seed42"
            seed_dir.mkdir(parents=True)
            split = seed_dir / "split.json"
            write_json(split, {
                "dataset": "example",
                "seed": 42,
                "preprocessing": {"source_sha256": "source"},
                "test_labels": labels.tolist(),
                "test_indices": indices.tolist(),
            })
            for method in config["methods"]:
                path = seed_dir / method
                path.mkdir()
                (path / "model.pt").write_bytes(b"synthetic fixture")
                np.savez(path / "scores.npz", labels=labels, test_indices=indices, scores_A=scores, scores_B=scores)
                write_json(path / "timing.json", {"train_seconds": 1, "score_A_seconds": 1, "score_B_seconds": 1})
                write_json(path / "metrics.json", {
                    "method": method,
                    "split_sha256": sha256(split),
                    "score_seeds": {"A": 2000042, "B": 12000042},
                    "metrics": {bank: metrics_for(labels, scores) for bank in ("A", "B")},
                    "artifacts": {name: sha256(path / name) for name in ("model.pt", "scores.npz", "timing.json")},
                })
            rows, timings = collect(root, config)
            self.assertEqual(len(rows), 4)
            self.assertEqual(len(timings), 2)
            (seed_dir / "DOCL" / "scores.npz").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "Artifact checksum mismatch"):
                collect(root, config)

    def test_method_subset_preserves_native_bank_seeds_and_measured_time(self):
        config = {
            "datasets": ["example"],
            "training_seeds": [42],
            "methods": ["DeepSVDD"],
            "scoring_seed_offsets": {"A": 2000000, "B": 12000000},
            "method_scoring_seed_offsets": {"DeepSVDD": {"A": 3000000, "B": 3000000}},
            "epochs": 100,
        }
        self.assertEqual(score_seeds(config, 42, "DeepSVDD"), {"A": 3000042, "B": 3000042})
        identity = {"dataset": "example", "seed": 42, "method": "DeepSVDD"}
        scores = [{**identity, "bank": bank, "AP": 0.4, "ROC-AUC": 0.7, "PR-AUC": 0.5} for bank in ("A", "B")]
        times = [{**identity, "computed_banks": "A",
                  "train_seconds": 3, "score_A_seconds": 1, "score_B_seconds": 0}]
        _, paired, summary = summarize(config, scores, times)
        self.assertEqual(paired, [])
        self.assertNotIn("DOCL_minus_DDAE_pp", summary)
        self.assertEqual(summary["methods"]["DeepSVDD"]["mean_score_seconds_per_bank"], 1)


if __name__ == "__main__":
    unittest.main()
