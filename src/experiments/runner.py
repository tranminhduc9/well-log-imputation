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
from .utils import save_json, set_seed, sha256, source_info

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


def _fit_model(model, data):
    if not model.requires_training:
        return None
    scenarios = data['val']
    if model.name == 'xgboost':
        validation = scenarios['Block-20']
    else:
        validation = {**next(iter(scenarios.values())), 'validation_scenarios': scenarios}
    started = synchronized_time(model.config.device)
    model.fit(data['train'], validation)
    return synchronized_time(model.config.device) - started


def _release_model_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _history_rows(model):
    """One row per neural epoch or per boosting round/target log."""
    identity = {'model': model.name, 'seed': model.config.seed}
    if not model.requires_training:
        return []
    if model.name != 'xgboost':
        return [{**identity, **point} for point in model.backend.training_history]
    rows = []
    for curve in model.backend.training_history:
        validation = curve['validation_rmse']
        for iteration, train_rmse in enumerate(curve['train_rmse'], 1):
            rows.append({
                **identity, 'log_index': curve['log_index'], 'iteration': iteration,
                'train_rmse': train_rmse,
                'validation_rmse': validation[iteration - 1] if validation else None,
            })
    return rows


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
    comparison = format_test_comparison(summarize_test_models(metrics, runs), scenarios)
    if not visualization:
        filename = 'test_model_comparison.csv'
        _write_report_tables(output_dir, {filename: comparison})
        return output_dir / filename

    details = pd.DataFrame(metrics).query("level == 'log' and units == 'original'")
    logs = details.rename(columns={'group': 'log'}).reindex(columns=[
        'model', 'label', 'seed', 'scenario', 'log', 'count', 'rmse', 'mae',
    ])
    curves = pd.DataFrame(history, columns=['model', 'seed', 'epoch', 'validation_rmse'])
    curves = curves.rename(columns={'epoch': 'step'}).merge(
        pd.DataFrame(runs)[['model', 'seed', 'label', 'best_epoch']], on=['model', 'seed'], how='left',
    )
    curves = curves.query('seed == @curve_seed').dropna(subset=['validation_rmse']).assign(
        step_type='epoch', log='', selected=lambda frame: frame['step'].eq(frame['best_epoch']),
    )[['model', 'label', 'seed', 'step_type', 'step', 'log', 'validation_rmse', 'selected']]
    runtime_columns = ['best_epoch', 'fit_seconds', 'parameters', 'epochs_run', 'train_s_per_epoch',
                       'inference_ms_per_sample']
    runtime = pd.DataFrame(runs).reindex(columns=['model', *runtime_columns])
    runtime[runtime_columns] = runtime[runtime_columns].astype(float)
    runtime = runtime.groupby('model', sort=False)[runtime_columns].mean().reset_index()
    _write_report_tables(output_dir, {
        'summary.csv': comparison,
        'test_metrics_by_log.csv': logs,
        'learning_curves.csv': curves,
        'runtime_summary.csv': runtime,
    })
    return output_dir


def run_experiment(args, project_root, settings, *, save_outputs=True, summary_only=False,
                   return_history=False, visualization_only=False, save_checkpoints=False):
    """Select weights on validation and return the output path.

    Tuning (save_outputs=False) returns validation metrics and optional history.
    Summary mode writes one test CSV. Visualization mode writes four report CSVs
    and optionally checkpoints.
    """
    if not save_outputs and args.evaluate_test:
        raise ValueError('In-memory tuning must not evaluate test data.')
    if return_history and (save_outputs or summary_only):
        raise ValueError('Returning training history requires in-memory tuning.')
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
        preprocessing, data_by_seed, metadata, hashes = load_data_by_seed(
            data_root, args.evaluate_test, seeds,
        )
        manifest['data_sha256'] = hashes
        manifest['split_counts'] = {
            split: {'segments': len(frame), 'wells': frame['WELL'].nunique()}
            for split, frame in metadata.items()
        }
        if save_artifacts:
            manifest['provenance'] = source_info(project_root)
            save_json(output_dir / 'preprocessing_parameters.json', preprocessing)
        common = {'seq_len': preprocessing['segment_length'], 'n_features': len(preprocessing['log_columns'])}
        for name in names:
            make_config(name, common, settings, seeds[0], args, output_dir)
        manifest['status'] = 'training'
        _save_results(result_dir, manifest, metrics, history)

        # 2. Train and select weights on validation.
        for name in names:
            for seed in seeds:
                data = data_by_seed[seed]
                set_seed(seed)
                folder = output_dir / name / f'seed_{seed}'
                config = make_config(name, common, settings, seed, args, folder)
                model = MODEL_CLASSES[name](config)
                is_neural = model.requires_training and name != 'xgboost'
                LOGGER.info('%s | seed=%d | %s', LABELS[name], seed, asdict(config))
                fit_seconds = _fit_model(model, data)
                artifact = _save_checkpoint(model, folder) if write_checkpoints else None
                parameters = None if model.requires_training else 0
                if is_neural:
                    parameters = sum(parameter.numel() for parameter in model.backend.network.parameters())
                manifest['runs'].append({
                    'model': name, 'label': LABELS[name], 'seed': seed, 'config': asdict(config),
                    'fit_seconds': fit_seconds, 'best_epoch': getattr(model.backend, 'best_epoch', None),
                    'parameters': parameters,
                    'artifact': str(artifact.relative_to(output_dir)) if artifact else None,
                    'sha256': sha256(artifact) if artifact else None,
                })
                if save_artifacts or return_history:
                    history.extend(_history_rows(model))
                if visualization_only and is_neural:
                    epoch_rows = _history_rows(model)
                    if seed == curve_seed:
                        history.extend(epoch_rows)
                    train_seconds = [point['train_seconds'] for point in epoch_rows if 'train_seconds' in point]
                    manifest['runs'][-1].update(
                        epochs_run=len(epoch_rows),
                        train_s_per_epoch=fmean(train_seconds) if train_seconds else None,
                        inference_ms_per_sample=_inference_ms_per_window(model, data['test']),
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
    scores = pd.DataFrame(metrics)
    if not return_history:
        return scores
    curves = pd.DataFrame(history)
    if 'log_index' in curves:
        curves['log'] = curves['log_index'].map(dict(enumerate(preprocessing['log_columns'])))
    return scores, curves
