"""Experiment runner, split validation and masked evaluation regressions."""

import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src.experiments.runner import run_experiment
from src.experiments.data import load_and_check_data
from src.experiments.evaluation import evaluate_details, summarize, summarize_test_models
from src.preprocessing.pipeline import MISSING_SCENARIOS, BLOCK_LENGTHS


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def fixture(root):
    parameters = {
        "segment_length": 100, "log_columns": ["A", "B"],
        "missing_scenarios": list(MISSING_SCENARIOS),
        "normalization": {"A": {"mean": 10., "std": 2.},
                          "B": {"mean": 20., "std": 3.}},
    }
    root.mkdir()
    (root / "preprocessing_parameters.json").write_text(json.dumps(parameters))
    rng = np.random.default_rng(912)
    for split in ("train", "val", "test"):
        folder = root / split
        folder.mkdir()
        values = rng.normal(size=(4, 100, 2)).astype(np.float32)
        np.save(folder / "segments.npy", values)
        pd.DataFrame({
            "WELL": [split + "_1"] * 2 + [split + "_2"] * 2,
            "START_DEPTH": [1000., 1010., 1200., 1210.],
            "END_DEPTH": [1009.9, 1019.9, 1209.9, 1219.9],
        }).to_csv(folder / "metadata.csv", index=False)
        if split != "train":
            for scenario in MISSING_SCENARIOS:
                mask = np.zeros_like(values, dtype=bool)
                length = BLOCK_LENGTHS.get(scenario, 1 if scenario == "Single" else 100)
                for segment in range(4):
                    mask[segment, :length, segment % 2] = True
                np.save(folder / f"mask_{scenario.lower().replace('-', '_')}.npy", mask)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        fixture(self.data)


    def test_disjoint_wells_and_mask_topology(self):
        load_and_check_data(self.data, True)
        pd.DataFrame({"WELL": ["train_1"] * 4}).to_csv(self.data / "val/metadata.csv", index=False)
        with self.assertRaisesRegex(ValueError, "Well leakage"):
            load_and_check_data(self.data, True)

    def test_invalid_masks_fail_before_training(self):
        path = self.data / "val/mask_block_20.npy"
        mask = np.load(path)
        mask[0, 0, 0], mask[0, 30, 0] = False, True
        np.save(path, mask)
        with self.assertRaisesRegex(ValueError, "gap topology"):
            load_and_check_data(self.data, True)

    def test_test_split_not_opened_when_disabled(self):
        np.save(self.data / "test/segments.npy", np.array([np.nan]))
        _, data, _, hashes = load_and_check_data(self.data, False)
        self.assertNotIn("test", data)
        self.assertFalse(any(Path(name).parts[0] == "test" for name in hashes))

    def test_original_unit_metrics_and_no_target_exposure(self):
        preprocessing, data, metadata, _ = load_and_check_data(self.data, True)

        class Predictor:
            def impute(self, payload):
                assert set(payload) == {"X", "depth"}
                assert payload["depth"].shape == payload["X"].shape[:2]
                intact = data["val"]["Single"]["X_intact"]
                return np.where(np.isnan(payload["X"]), intact + 1, payload["X"])

        rows = evaluate_details(Predictor(), {"Single": data["val"]["Single"]},
                                preprocessing, "locf", 129, "val")
        original = [row for row in rows if row["units"] == "original"]
        self.assertEqual(len(original), 2)
        for row in original:
            self.assertAlmostEqual(row["mae"], preprocessing["normalization"][row["group"]]["std"], places=5)
            self.assertIn("mape", row)
        self.assertTrue(all("mape" not in row for row in rows if row["units"] == "normalized"))
        summary = summarize(rows)
        self.assertTrue(summary["mae_std"].isna().all())

    def test_full_runner_two_seeds_checkpoint_reload_and_stable_paths(self):
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old_threads)
        args = argparse.Namespace(
            models=("locf", "xgboost", "saits", "brits", "flexlognet", "conv_saits"), seeds=(129, 219),
            data_root=self.data, output_dir=self.root / "results", evaluate_test=True,
            xgb_estimators=2,
            saits_epochs=1, saits_patience=1,
            brits_epochs=1, brits_patience=1,
            flexlognet_epochs=1, flexlognet_patience=1,
            conv_saits_epochs=1, conv_saits_patience=1,
        )
        small = {"d_model": 8, "d_inner": 8, "n_heads": 2, "n_layers": 1, "batch_size": 2}
        settings = {"xgboost": {"n_jobs": 1, "max_depth": 2},
                    "saits": small,
                    "brits": {"hidden_size": 4, "batch_size": 2},
                    "flexlognet": {"encoder_channels": (2, 4), "stats_hidden": 8, "batch_size": 3},
                    "conv_saits": {**small, "encoder_channels": 4, "kernel_size": 3}}
        original_evaluate = evaluate_details
        masks_by_seed = {}

        def assert_phase(*positional, **kwargs):
            self.assertEqual(positional[-1], "test")
            manifest_path = self.root / "results" / "experiment_results.json"
            self.assertEqual(len(json.loads(manifest_path.read_text())["runs"]), 12)
            seed = positional[-2]
            mask = positional[1]["Single"]["indicating_mask"]
            np.testing.assert_array_equal(mask, masks_by_seed.setdefault(seed, mask))
            return original_evaluate(*positional, **kwargs)

        with patch("src.experiments.runner.evaluate_details", side_effect=assert_phase):
            output = run_experiment(args, PROJECT_ROOT, settings)
        self.assertEqual(output, args.output_dir.resolve())
        result_text = (output / "experiment_results.json").read_text()
        self.assertNotIn(": NaN", result_text)
        result = json.loads(result_text)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(len(result["runs"]), 12)
        self.assertFalse(np.array_equal(masks_by_seed[129], masks_by_seed[219]))
        self.assertFalse(Path(str(output) + ".zip").exists())  # Notebooks create the final ZIP.
        self.assertIn("src/experiments/runner.py", result["provenance"]["source_sha256"])
        for entry in result["runs"]:
            self.assertTrue((output / entry["artifact"]).is_file())
            self.assertEqual(len(entry["sha256"]), 64)
        summary = pd.read_csv(output / "summary.csv")
        overall = summary["level"] == "overall"
        self.assertTrue((summary.loc[overall, "n_runs"] == 2).all())
        self.assertTrue(np.isfinite(summary.loc[overall, "rmse_std"]).all())
        self.assertEqual(set(summary["split"]), {"test"})
        details = pd.read_csv(output / "metrics_by_seed.csv")
        self.assertEqual(set(details["split"]), {"test"})
        self.assertEqual(set(details["label"]), {"LOCF", "XGBoost", "SAITS", "BRITS", "FlexLogNet", "Conv-SAITS"})
        history = pd.read_csv(output / "training_history.csv")
        self.assertTrue(np.isfinite(history.loc[history['epoch'].notna(), 'validation_rmse']).all())

        expected_files = {
            'summary.csv', 'metrics_by_seed.csv', 'training_history.csv',
            'experiment_results.json', 'preprocessing_parameters.json',
            *[Path(entry['artifact']).as_posix() for entry in result['runs']],
        }
        actual_files = {path.relative_to(output).as_posix() for path in output.rglob('*') if path.is_file()}
        self.assertEqual(actual_files, expected_files)
        self.assertEqual(set(summary['level']), {'overall', 'log'})

        args.output_dir = self.root / 'comparison'
        comparison_path = run_experiment(args, PROJECT_ROOT, settings, summary_only=True)
        self.assertEqual(comparison_path, args.output_dir / 'test_model_comparison.csv')
        self.assertEqual(list(args.output_dir.rglob('*')), [comparison_path])
        comparison = pd.read_csv(comparison_path, keep_default_na=False, dtype=str)
        self.assertEqual(list(comparison.columns),
                         ['Mô hình', 'Kịch bản', 'RMSE', 'MAE', 'MAPE (%)', 'MSE', 'R²', 'Số tham số'])
        self.assertEqual(comparison['Kịch bản'].tolist(),
                         [scenario for scenario in MISSING_SCENARIOS for _ in args.models])
        comparison = comparison.set_index(['Mô hình', 'Kịch bản'])
        overall = summary.query("level == 'overall'").set_index(['label', 'scenario'])
        for key, row in overall.iterrows():
            expected = f"{row['rmse_mean']:.4f}"
            if pd.notna(row['rmse_std']):
                expected += f" ± {row['rmse_std']:.4f}"
            self.assertEqual(comparison.loc[key, 'RMSE'], expected)
        self.assertTrue(comparison.loc['LOCF', 'Số tham số'].eq('0').all())
        self.assertTrue(comparison.loc['XGBoost', 'Số tham số'].eq('').all())
        self.assertTrue((comparison.loc['Conv-SAITS', 'Số tham số'].astype(int) > 0).all())

        args.models = ('locf', 'saits')
        args.output_dir = self.root / 'visualization'
        report_dir = run_experiment(args, PROJECT_ROOT, settings, visualization_only=True)
        self.assertEqual({file.name for file in report_dir.iterdir()}, {
            'summary.csv', 'test_metrics_by_log.csv', 'learning_curves.csv', 'runtime_summary.csv',
        })
        pd.testing.assert_frame_equal(
            pd.read_csv(report_dir / 'summary.csv', keep_default_na=False, dtype=str)
            .set_index(['Mô hình', 'Kịch bản']),
            comparison.loc[comparison.index.get_level_values('Mô hình').isin(['LOCF', 'SAITS'])],
            check_dtype=False,
        )
        logs = pd.read_csv(report_dir / 'test_metrics_by_log.csv')
        self.assertEqual(set(logs['label']), {'LOCF', 'SAITS'})
        self.assertEqual(list(logs), ['model', 'label', 'seed', 'scenario', 'log', 'count', 'rmse', 'mae'])
        self.assertTrue(np.isfinite(logs[['rmse', 'mae']]).all().all())
        curves = pd.read_csv(report_dir / 'learning_curves.csv')
        self.assertEqual(curves[['label', 'seed', 'step', 'selected']].values.tolist(),
                         [['SAITS', 129, 1, True]])
        runtime = pd.read_csv(report_dir / 'runtime_summary.csv').set_index('model')
        self.assertGreater(runtime.at['saits', 'inference_ms_per_sample'], 0)
        self.assertGreater(runtime.at['saits', 'fit_seconds'], 0)
        self.assertTrue(pd.isna(runtime.at['locf', 'inference_ms_per_sample']))
        args.output_dir = self.root / 'visualization_with_checkpoints'
        report_dir = run_experiment(args, PROJECT_ROOT, settings, visualization_only=True,
                                    save_checkpoints=True)
        self.assertEqual(
            {p.relative_to(report_dir).as_posix() for p in report_dir.rglob('*') if p.is_file()},
            {'summary.csv', 'test_metrics_by_log.csv', 'learning_curves.csv', 'runtime_summary.csv',
             'locf/seed_129/config.json', 'locf/seed_219/config.json',
             'saits/seed_129/model.pt', 'saits/seed_219/model.pt'},
        )
        restored = torch.load(report_dir / 'saits/seed_129/model.pt', weights_only=False,
                              map_location='cpu')
        self.assertTrue(restored['state_dict'])
        args.output_dir = output

        artifact_paths = [entry["artifact"] for entry in result["runs"] if entry["model"] == "locf"]
        args.models, args.evaluate_test = ("locf",), False
        second = run_experiment(args, PROJECT_ROOT, settings)
        self.assertEqual(output, second)
        rerun = json.loads((second / "experiment_results.json").read_text())
        self.assertEqual(rerun["status"], "complete")
        self.assertEqual([entry["artifact"] for entry in rerun["runs"]], artifact_paths)
        self.assertEqual(rerun["run_id"], "results")
        self.assertEqual(set(pd.read_csv(second / "summary.csv")["split"]), {"val"})
        self.assertTrue(pd.read_csv(second / "training_history.csv").empty)


    def test_tuning_returns_validation_metrics_without_writing_files(self):
        args = argparse.Namespace(models=("locf",), seeds=(129,),
                                  data_root=self.data, output_dir=self.root / "tuning",
                                  evaluate_test=False)
        metrics = run_experiment(args, PROJECT_ROOT, {}, save_outputs=False)
        self.assertFalse(args.output_dir.exists())
        self.assertEqual(set(metrics["split"]), {"val"})
        self.assertEqual(set(metrics["scenario"]), set(MISSING_SCENARIOS))
        self.assertTrue(np.isfinite(metrics["rmse"]).all())
        output = run_experiment(args, PROJECT_ROOT, {})
        saved = pd.read_csv(output / "metrics_by_seed.csv")
        pd.testing.assert_frame_equal(metrics, saved, check_dtype=False)
        self.assertEqual({path.name for path in output.iterdir()}, {
            "experiment_results.json", "preprocessing_parameters.json",
            "metrics_by_seed.csv", "summary.csv", "training_history.csv", "locf",
        })
        self.assertEqual(set(pd.read_csv(output / "summary.csv")["level"]), {"overall", "log"})

    def test_in_memory_tuning_rejects_test_evaluation(self):
        args = argparse.Namespace(evaluate_test=True)
        with self.assertRaisesRegex(ValueError, "must not evaluate test"):
            run_experiment(args, PROJECT_ROOT, {}, save_outputs=False)

    def test_in_memory_tuning_returns_real_boosting_curves_without_writing_files(self):
        args = argparse.Namespace(models=('xgboost',), seeds=(129,), data_root=self.data,
                                  output_dir=self.root / 'tuning', evaluate_test=False,
                                  xgb_estimators=2)
        scores, curves = run_experiment(args, PROJECT_ROOT, {'xgboost': {'n_jobs': 1}},
                                        save_outputs=False, return_history=True)
        self.assertFalse(args.output_dir.exists())
        self.assertEqual(set(scores['split']), {'val'})
        self.assertEqual(curves[['log', 'iteration']].values.tolist(),
                         [['A', 1], ['A', 2], ['B', 1], ['B', 2]])
        self.assertTrue(np.isfinite(curves['validation_rmse']).all())

    def test_sample_std_and_duplicate_seed_rejection(self):
        row = {"model": "saits", "label": "SAITS", "split": "val", "scenario": "Single",
               "level": "overall", "group": "all", "units": "normalized", "count": 4}
        rows = [{**row, "seed": 129, "rmse": 1.}, {**row, "seed": 219, "rmse": 3.}]
        summary = summarize(rows).iloc[0]
        self.assertEqual(summary["rmse_mean"], 2.)
        self.assertAlmostEqual(summary["rmse_std"], np.sqrt(2.))
        with self.assertRaisesRegex(ValueError, "Duplicate seed"):
            summarize([rows[0], rows[0]])

    def test_comparison_mape_averages_logs_before_seeds(self):
        base = dict(model='saits', label='SAITS', split='test', scenario='Single')
        rows = []
        for seed, offset in [(129, 0.), (219, 3.), (912, 6.)]:
            rows.append(dict(base, seed=seed, level='overall', group='all',
                             units='normalized', count=10, rmse=1.))
            for log, mape in [('GR', 1.), ('RHOB', 2.), ('DTC', 3.), ('NPHI', 1000.)]:
                rows.append(dict(base, seed=seed, level='log', group=log,
                                 units='original', mape=mape + offset))
        row = summarize_test_models(rows, [dict(model='saits', parameters=32)]).iloc[0]
        self.assertEqual(row['mape_mean'], 5.)
        self.assertEqual(row['mape_std'], 3.)
        self.assertEqual(row['n_seeds'], 3)

    def test_failed_scoring_preserves_checkpoint_and_status(self):
        args = argparse.Namespace(models=("locf",), seeds=(129, 219),
                                  data_root=self.data, output_dir=self.root / "failed",
                                  evaluate_test=False)
        with patch("src.experiments.runner.evaluate_details", side_effect=ValueError("Bad prediction")):
            with self.assertLogs("src.experiments.runner", level="ERROR"):
                with self.assertRaisesRegex(ValueError, "Bad prediction"):
                    run_experiment(args, PROJECT_ROOT, {})
        output = args.output_dir
        result = json.loads((output / "experiment_results.json").read_text())
        self.assertEqual(result["status"], "failed")
        self.assertEqual(len(result["runs"]), 1)
        self.assertTrue((output / result["runs"][0]["artifact"]).is_file())


if __name__ == "__main__":
    unittest.main()
