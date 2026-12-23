"""Train all requested models/seeds, select on validation, then evaluate test."""

from dataclasses import asdict
import gc
import logging
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import joblib
import pandas as pd
import torch

from src.models._training import synchronized_time
from src.preprocessing.pipeline import MISSING_SCENARIOS
from .data import load_data_by_seed
from .evaluation import evaluate_details, format_test_comparison, summarize, summarize_test_models
from .inference import restore_run
from .registry import MODEL_CLASSES, LABELS, make_config
from .utils import runtime_versions, save_json, set_seed

LOGGER = logging.getLogger(__name__)


def _save_checkpoint(model, folder):
    folder.mkdir(parents=True, exist_ok=True)
    config = asdict(model.config)
    if not model.requires_training:
        artifact = folder / 'config.json'
        save_json(artifact, config)
    elif model.name == 'xgboost':
        artifact = folder / 'model.joblib'
        joblib.dump({'config': config, 'models': model.backend.models}, artifact)
    else:
        artifact = folder / 'model.pt'
        torch.save({
            'config': config, 'state_dict': model.backend.network.state_dict(),
            'best_epoch': model.backend.best_epoch,
            'training_history': model.backend.training_history,
        }, artifact)
    return artifact


def _fit_model(model, data, *, evaluation_split):
    if not model.requires_training:
        return None
    # During tuning evaluate_details scores XGBoost on validation after fit.
    # Neural models still need validation during fit for early stopping.
    validation = None
    if model.name != 'xgboost' or evaluation_split != 'val':
        scenarios = data['val']
        validation = {**next(iter(scenarios.values())), 'validation_scenarios': scenarios}
    started = synchronized_time(model.config.device)
    model.fit(data['train'], validation)
    return synchronized_time(model.config.device) - started


def _release_model_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _history_rows(model):
    if not model.requires_training or model.name == 'xgboost':
        return []
    return [{'model': model.name, 'seed': model.config.seed, **point}
            for point in model.backend.training_history]


def _save_results(output_dir, manifest, metrics, history):
    """Persist progress after each checkpoint and evaluation."""
    if output_dir is None:
        return
    save_json(output_dir / 'experiment_results.json', manifest)
    pd.DataFrame(metrics).to_csv(output_dir / 'metrics_by_seed.csv', index=False)
    history_columns = None if history else ['model', 'seed', 'epoch', 'loss']
    pd.DataFrame(history, columns=history_columns).to_csv(output_dir / 'training_history.csv', index=False)
    summarize(metrics).to_csv(output_dir / 'summary.csv', index=False)


def _inference_ms_per_window(model, datasets):
    """Measure one-window inference using the same sampling as the previous report."""
    samples = []
    for dataset in datasets.values():
        for index in range(min(8, len(dataset['X']))):
            inputs = {key: dataset[key][index:index + 1] for key in ('X', 'depth') if key in dataset}
            for _ in range(3):
                model.impute(inputs)
            start = synchronized_time(model.config.device)
            for _ in range(5):
                model.impute(inputs)
            samples.append(1000 * (synchronized_time(model.config.device) - start) / 5)
    return fmean(samples)


def _write_report_tables(output_dir, tables):
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as staging:
        staging_dir = Path(staging)
        for filename, table in tables.items():
            table.to_csv(staging_dir / filename, index=False, encoding='utf-8-sig')
        for filename in tables:
            (staging_dir / filename).replace(output_dir / filename)


def _save_test_report(output_dir, metrics, runs, history, scenarios, curve_seed, *, visualization):
    comparison = format_test_comparison(summarize_test_models(metrics), scenarios)
    if not visualization:
        filename = 'test_model_comparison.csv'
        _write_report_tables(output_dir, {filename: comparison})
        return output_dir / filename

    details = pd.DataFrame(metrics).query("level == 'log' and units == 'original'")
    logs = details.rename(columns={'group': 'log'}).reindex(columns=[
        'model', 'label', 'seed', 'scenario', 'log', 'rmse', 'mae',
    ])
    curves = pd.DataFrame(history, columns=['model', 'seed', 'epoch', 'validation_rmse'])
    curves = curves.query('seed == @curve_seed').dropna(subset=['validation_rmse']).copy()
    curves['label'] = curves['model'].map(LABELS)
    curves = curves[['model', 'label', 'seed', 'epoch', 'validation_rmse']]
    runtime_columns = ['fit_seconds', 'inference_ms_per_sample']
    runtime = pd.DataFrame([run for run in runs if 'inference_ms_per_sample' in run],
                           columns=['model', *runtime_columns])
    runtime[runtime_columns] = runtime[runtime_columns].astype(float)
    runtime = runtime.groupby('model', sort=False)[runtime_columns].mean().reset_index()
    _write_report_tables(output_dir, {
        'summary.csv': comparison,
        'test_metrics_by_log.csv': logs,
        'learning_curves.csv': curves,
        'runtime_summary.csv': runtime,
    })
    return output_dir


def run_experiment(args, settings, *, save_outputs=True, summary_only=False,
                   visualization_only=False, save_checkpoints=False):
    """Select weights on validation and return the output path.

    Tuning (save_outputs=False) returns validation metrics.
    Summary mode writes one test CSV. Visualization mode writes four report CSVs
    and optionally checkpoints.
    """
    if not save_outputs and args.evaluate_test:
        raise ValueError('In-memory tuning must not evaluate test data.')
    if summary_only and visualization_only:
        raise ValueError('Choose one report format.')
    if save_checkpoints and (not save_outputs or not visualization_only):
        raise ValueError('Checkpoint export requires visualization report output.')
    report_only = summary_only or visualization_only
    if report_only and not args.evaluate_test:
        raise ValueError('The test comparison requires test evaluation.')
    save_artifacts = save_outputs and not report_only
    write_checkpoints = save_artifacts or save_checkpoints
    evaluation_split = 'test' if args.evaluate_test else 'val'
    evaluate_checkpoints = args.evaluate_test and save_artifacts
    names, seeds = tuple(args.models), tuple(args.seeds)
    if not names or len(set(names)) != len(names) or set(names) - MODEL_CLASSES.keys():
        raise ValueError('Select unique supported model names.')
    if not seeds or len(set(seeds)) != len(seeds) or any(
        type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds
    ):
        raise ValueError('Seeds must be unique integers in [0, 2**32).')
    curve_seed = 129 if 129 in seeds else seeds[0]

    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir).resolve()
    if save_artifacts:
        output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        'run_id': output_dir.name, 'status': 'validating_data', 'models': names, 'seeds': seeds,
        'data_root': str(data_root.resolve()), 'evaluate_test': args.evaluate_test, 'runs': [],
        'evaluation_splits': [evaluation_split],
        'selection': 'Mean validation RMSE across four scenarios; no seed selection.',
        'evaluation_masks': {
            'base_seeds': seeds, 'scenario_order': MISSING_SCENARIOS,
            'seed_rule': 'Run seed plus zero-based scenario index, applied separately to each split.',
        },
        'std_definition': 'Sample standard deviation across seeds (ddof=1).',
        'test_role': 'Development test split; not an untouched holdout.',
    }
    metrics, history = [], []

    result_dir = output_dir if save_artifacts else None
    logger = logging.getLogger()
    previous_level = logger.level
    logger.setLevel(logging.INFO)
    try:
        # 1. Read data and validate every configuration before training.
        preprocessing, data_by_seed, metadata = load_data_by_seed(
            data_root, args.evaluate_test, seeds,
        )
        manifest['split_counts'] = {
            split: {'segments': len(frame), 'wells': frame['WELL'].nunique()}
            for split, frame in metadata.items()
        }
        if save_artifacts:
            manifest['provenance'] = runtime_versions()
            save_json(output_dir / 'preprocessing_parameters.json', preprocessing)
        common = {'seq_len': preprocessing['segment_length'], 'n_features': len(preprocessing['log_columns'])}
        for name in names:
            make_config(name, common, settings, seeds[0], args)
        manifest['status'] = 'training'
        _save_results(result_dir, manifest, metrics, history)

        # 2. Train and select weights on validation.
        for name in names:
            for seed in seeds:
                data = data_by_seed[seed]
                set_seed(seed)
                folder = output_dir / name / f'seed_{seed}'
                config = make_config(name, common, settings, seed, args)
                model = MODEL_CLASSES[name](config)
                is_neural = model.requires_training and name != 'xgboost'
                LOGGER.info('%s | seed=%d | %s', LABELS[name], seed, asdict(config))
                fit_seconds = _fit_model(model, data, evaluation_split=evaluation_split)
                artifact = _save_checkpoint(model, folder) if write_checkpoints else None
                manifest['runs'].append({
                    'model': name, 'label': LABELS[name], 'seed': seed, 'config': asdict(config),
                    'fit_seconds': fit_seconds, 'best_epoch': getattr(model.backend, 'best_epoch', None),
                    'artifact': str(artifact.relative_to(output_dir)) if artifact else None,
                })
                if save_artifacts or (visualization_only and is_neural and seed == curve_seed):
                    history.extend(_history_rows(model))
                if visualization_only and is_neural:
                    manifest['runs'][-1]['inference_ms_per_sample'] = _inference_ms_per_window(
                        model, data['test'],
                    )
                _save_results(result_dir, manifest, metrics, history)
                if not evaluate_checkpoints:
                    metrics.extend(evaluate_details(
                        model, data[evaluation_split], preprocessing, name, seed, evaluation_split,
                    ))
                    _save_results(result_dir, manifest, metrics, history)
                del model
                _release_model_memory()

        # 3. Evaluate frozen checkpoints on test; test never selects a model.
        if evaluate_checkpoints:
            manifest['status'] = 'test_evaluation'
            _save_results(result_dir, manifest, metrics, history)
            for run in manifest['runs']:
                device = run['config']['device'] if MODEL_CLASSES[run['model']].requires_training else 'cpu'
                model = restore_run({**run, 'artifact': str(output_dir / run['artifact'])},
                                    device=device,
                                    batch_size=run['config']['batch_size'])
                metrics.extend(evaluate_details(model, data_by_seed[run['seed']]['test'], preprocessing,
                                                run['model'], run['seed'], 'test'))
                _save_results(result_dir, manifest, metrics, history)
                del model
                _release_model_memory()
        manifest['status'] = 'complete'
        _save_results(result_dir, manifest, metrics, history)
        if report_only:
            return _save_test_report(
                output_dir, metrics, manifest['runs'], history,
                preprocessing['missing_scenarios'], curve_seed, visualization=visualization_only,
            )
    except Exception as error:
        # Keep completed checkpoints and the reason a partial run stopped.
        manifest.update(status='failed', error=f'{type(error).__name__}: {error}')
        if save_artifacts:
            save_json(output_dir / 'experiment_results.json', manifest)
        LOGGER.exception('Experiment failed')
        raise
    finally:
        logger.setLevel(previous_level)

    if save_outputs:
        return output_dir
    return pd.DataFrame(metrics)
