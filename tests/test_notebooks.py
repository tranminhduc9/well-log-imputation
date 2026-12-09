"""Notebook syntax, experiment settings, tuning scores and plotted convergence."""

import argparse
import ast
from base64 import b64decode
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.core.inputtransformer2 import TransformerManager

from src.experiments.registry import make_config

ROOT = Path(__file__).resolve().parents[1]


def code_cells(name):
    notebook = json.loads((ROOT / 'notebook' / f'{name}.ipynb').read_text(encoding='utf-8'))
    return [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']


def code_cell(name, marker):
    return next(source for source in code_cells(name) if marker in source)


def notebook_ast(name):
    transformer = TransformerManager()
    return ast.parse('\n'.join(transformer.transform_cell(source) for source in code_cells(name)))


class NotebookTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.addCleanup(plt.close, 'all')
        self.root = Path(self.temporary.name)

    def test_all_notebook_cells_compile(self):
        transformer = TransformerManager()
        for path in sorted((ROOT / 'notebook').glob('*.ipynb')):
            for index, source in enumerate(code_cells(path.stem)):
                with self.subTest(notebook=path.name, cell=index):
                    compile(transformer.transform_cell(source), f'{path.name}:cell{index}', 'exec')

    def test_saved_visualization_png_outputs_are_base64_strings(self):
        path = ROOT / 'notebook' / 'visualize_results.ipynb'
        notebook = json.loads(path.read_text(encoding='utf-8'))
        sections = [''.join(cell['source']) for cell in notebook['cells']
                    if cell['cell_type'] == 'markdown' and ''.join(cell['source']).startswith('## ')]
        self.assertEqual(sections, ['## 1. EDA', '## 2. Kết quả'])
        images = [output['data']['image/png'] for cell in notebook['cells']
                  for output in cell.get('outputs', []) if 'image/png' in output.get('data', {})]
        self.assertEqual(len(images), 7)
        for image in images:
            self.assertIsInstance(image, str)
            self.assertTrue(b64decode(image, validate=True).startswith(b'\x89PNG\r\n\x1a\n'))
        self.assertEqual(len(set(images)), len(images))

    def test_training_configurations_match_notebook_settings(self):
        tree = notebook_ast('train_models')
        names = {'SEEDS', 'NEURAL_EPOCHS', 'NEURAL_PATIENCE', 'MODEL_SETTINGS', 'MODELS', 'DEVICE'}
        constants = {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
                     if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                     and node.targets[0].id in names}
        assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                          and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'args')
        scope = {'Namespace': argparse.Namespace, 'DATA_ROOT': self.root / 'data',
                 'OUTPUT_ROOT': self.root / 'results', **constants}
        exec(compile(ast.Module(body=[assignment], type_ignores=[]), 'training_args', 'exec'), scope)
        args = scope['args']
        self.assertCountEqual(args.seeds, (912, 219, 129))
        self.assertCountEqual(args.models, ('linear_interpolation', 'xgboost', 'saits', 'conv_saits', 'flexlognet'))
        self.assertEqual(args.xgb_estimators, constants['MODEL_SETTINGS']['xgboost']['n_estimators'])
        for name in args.models:
            with self.subTest(model=name), patch('torch.cuda.is_available', return_value=True):
                config = make_config(name, {'seq_len': 256, 'n_features': 4},
                                     constants['MODEL_SETTINGS'], args.seeds[0], args, self.root)
                self.assertEqual(config.seed, args.seeds[0])
                if name in ('saits', 'flexlognet', 'conv_saits'):
                    self.assertEqual(config.epochs, constants['NEURAL_EPOCHS'])
                    self.assertEqual(config.patience, constants['NEURAL_PATIENCE'])

    def test_training_notebook_requests_visualization_exports_and_checkpoints(self):
        source = code_cell('train_models', 'results_dir =')
        with patch('src.experiments.runner.run_experiment', return_value=self.root) as run:
            scope = dict(run_experiment=run, PROJECT_ROOT=ROOT, MODEL_SETTINGS={'xgboost': {'n_estimators': 2}},
                         Namespace=argparse.Namespace, DATA_ROOT=self.root, OUTPUT_ROOT=self.root,
                         DEVICE='cpu', MODELS=('linear_interpolation',), SEEDS=(129,), NEURAL_EPOCHS=1,
                         NEURAL_PATIENCE=1)
            exec(compile(source, 'training_comparison', 'exec'), scope)
        run.assert_called_once_with(scope['args'], ROOT, scope['MODEL_SETTINGS'],
                                    visualization_only=True, save_checkpoints=True)
        self.assertEqual(scope['results_dir'], self.root)

    def test_tuning_weights_scenarios_and_seeds_equally(self):
        node = next(node for node in notebook_ast('finetune_hyper').body
                    if isinstance(node, ast.FunctionDef) and node.name == 'validation_score')
        scenarios = ['Single', 'Block-20', 'Block-100', 'Entire-Log']
        seeds = (129, 219, 309)
        scope = dict(pd=pd, np=np, SEEDS=seeds, SCENARIOS=scenarios)
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'validation_score', 'exec'), scope)
        rows = [dict(model='brits', split='val', level='overall', units='normalized', seed=seed,
                     scenario=scenario, rmse=value + i, count=count)
                for i, seed in enumerate(seeds)
                for scenario, value, count in zip(scenarios, [1., 1., 1., 9.], [1, 20, 100, 256])]
        # Per-seed means are 3, 4, 5 despite very different gap lengths.
        np.testing.assert_allclose(scope['validation_score'](pd.DataFrame(rows), 'brits'), [4., 1.])
        for invalid, error in [(rows[:-1], AssertionError), (rows + [rows[0]], ValueError)]:
            with self.subTest(error=error.__name__):
                with self.assertRaises(error):
                    scope['validation_score'](pd.DataFrame(invalid), 'brits')

    def test_tuning_archive_includes_only_requested_files(self):
        expected = {'search_trials.csv', 'top3_validation_rmse.csv',
                    'best_model_settings.json', 'search_protocol.json'}
        output = self.root / 'well-log-tuning'
        output.mkdir()
        for name in expected | {'obsolete_details.csv'}:
            (output / name).write_bytes(b'test')
        scope = dict(OUTPUT_DIR=output, ZipFile=ZipFile, ZIP_DEFLATED=ZIP_DEFLATED,
                     display=lambda *args: None, FileLink=lambda path: path)
        exec(code_cell('finetune_hyper', 'result_files ='), scope)
        self.assertEqual(scope['archive_path'], self.root / 'well-log-tuning.zip')
        with ZipFile(scope['archive_path']) as archive:
            self.assertEqual(set(archive.namelist()), expected)

    def test_tuning_exports_compact_trials_and_only_top_curves(self):
        grid = [{'learning_rate': rate} for rate in (0.01, 0.02, 0.03, 0.04)]
        scores = {0.01: 0.4, 0.02: 0.2000002, 0.03: 0.2000001, 0.04: 0.2000002}

        def tune(args, project_root, settings, *, save_outputs, return_history):
            self.assertFalse(save_outputs)
            self.assertTrue(return_history)
            model, = args.models
            score = scores[settings[model]['learning_rate']]
            points = dict(seed=[129, 129], validation_rmse=[score + 0.1, score])
            if model == 'xgboost':
                points.update(iteration=[1, 2], log=['GR', 'GR'])
            else:
                points['epoch'] = [1, 2]
            return score, pd.DataFrame(points)

        scope = dict(Namespace=argparse.Namespace, pd=pd, np=np, json=json,
                     GRIDS={'xgboost': grid, 'saits': grid},
                     FIXED_SETTINGS={'linear_interpolation': {}, 'xgboost': {}, 'saits': {'batch_size': 32}},
                     TRAINING_ARGS={}, SEEDS=(129,), run_experiment=tune,
                     validation_score=lambda score, name: (score, np.nan),
                     save_json=lambda path, data: path.write_text(json.dumps(data)),
                     OUTPUT_DIR=self.root, PROJECT_ROOT=ROOT, display=lambda value: None)
        exec(code_cell('finetune_hyper', 'def export_top_curves'), scope)
        trials = pd.read_csv(self.root / 'search_trials.csv')
        self.assertEqual(list(trials), ['model', 'trial', 'validation_rmse_mean'])
        self.assertEqual(len(trials), 8)
        curves = pd.read_csv(self.root / 'top3_validation_rmse.csv')
        self.assertEqual(len(curves), 12)
        for name, frame in curves.groupby('model'):
            descriptions = frame.dropna(subset=['settings'])
            self.assertEqual(descriptions['rank'].tolist(), [1, 2, 3])
            self.assertEqual(descriptions['trial'].tolist(), [3, 2, 4])
            self.assertEqual(json.loads(descriptions.iloc[0]['settings'])['learning_rate'], 0.03)
            self.assertEqual(frame['step'].tolist(), [1, 2] * 3)
            self.assertTrue(frame['step_type'].eq('iteration' if name == 'xgboost' else 'epoch').all())
        self.assertEqual(curves.query("model == 'xgboost'")['log'].unique().tolist(), ['GR'])

    def test_visualization_uses_saved_results_and_consistent_model_colors(self):
        models_dir = self.root / 'results' / 'models'
        models_dir.mkdir(parents=True)
        pd.DataFrame([
            {'Mô hình': 'Nội suy tuyến tính', 'Kịch bản': 'Single', 'RMSE': '1.2', 'MAE': '0.5'},
            {'Mô hình': 'LOCF', 'Kịch bản': 'Single', 'RMSE': '1.1', 'MAE': '0.4'},
            {'Mô hình': 'SAITS', 'Kịch bản': 'Single', 'RMSE': '0.2 ± 0.03', 'MAE': '0.1 ± 0.02'},
        ]).to_csv(models_dir / 'summary.csv', index=False)
        pd.DataFrame([
            dict(label='Nội suy tuyến tính', scenario='Single', log='GR', seed=129, rmse=3.),
            dict(label='SAITS', scenario='Single', log='GR', seed=129, rmse=2.),
            dict(label='SAITS', scenario='Single', log='RHOB', seed=129, rmse=4.),
            dict(label='SAITS', scenario='Single', log='GR', seed=219, rmse=2.),
        ]).to_csv(models_dir / 'test_metrics_by_log.csv', index=False)
        figures, displays, scope = [], [], {}
        with (patch.object(Path, 'cwd', return_value=self.root / 'notebook'),
              patch.object(sys, 'path', sys.path.copy())):
            exec(code_cell('visualize_results', 'def save_figure'), scope)
        original_close = plt.close

        def capture_figure(fig):
            if isinstance(fig, matplotlib.figure.Figure):
                figures.append(fig)
            original_close(fig)

        scope['display'] = displays.append
        with patch.object(plt, 'close', side_effect=capture_figure):
            for marker in ("MODELS / 'summary.csv'", "MODELS / 'test_metrics_by_log.csv'"):
                exec(code_cell('visualize_results', marker), scope)
        self.assertEqual(scope['MODELS'], models_dir)
        self.assertEqual(len(displays), len(figures))
        self.assertTrue(all(isinstance(image, scope['Image']) and image.data.startswith(b'\x89PNG')
                            for image in displays))
        self.assertEqual([len(fig.axes) for fig in figures], [2, 4])
        self.assertAlmostEqual(figures[0].axes[0].patches[0].get_height(), 1.2)
        self.assertAlmostEqual(figures[1].axes[0].patches[0].get_height(), 3.)
        self.assertEqual([label.get_text() for label in figures[0].legends[0].get_texts()],
                         ['Nội suy tuyến tính', 'SAITS'])
        self.assertTrue(any(getattr(container, 'has_yerr', False)
                            for container in figures[0].axes[0].containers))
        self.assertTrue(all(axis.get_ylabel() == 'RMSE' for axis in figures[1].axes))
        self.assertEqual(figures[0].axes[0].patches[0].get_facecolor(),
                         figures[1].axes[0].patches[0].get_facecolor())
        self.assertEqual({path.name for path in scope['FIG_DIR'].glob('*.png')}, {
            'test_rmse_mae_overall.png', 'test_rmse_by_log.png',
        })
        self.assertFalse((scope['FIG_DIR'] / 'tables').exists())


if __name__ == '__main__':
    unittest.main()
