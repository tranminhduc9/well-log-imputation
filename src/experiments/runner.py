"""Train all requested models/seeds, select on validation, then evaluate test."""

from dataclasses import asdict
import gc
import logging
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile, TemporaryDirectory

import joblib
import pandas as pd
import torch

from src.models._training import synchronized_time
from src.preprocessing.pipeline import MISSING_SCENARIOS
from .data import load_and_check_data
from .evaluation import evaluate_details, format_test_comparison, summarize, summarize_test_models
from .inference import restore_run
from .registry import MODEL_CLASSES, LABELS, make_config
from .utils import save_json, set_seed, sha256, source_info

LOGGER = logging.getLogger(__name__)


def _save_checkpoint(model, folder):
    """Training-free baselines store config, XGBoost stores trees, neural models store weights."""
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
    summary = summarize(metrics)
    summary.to_csv(output_dir / 'summary.csv', index=False)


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


def _save_visualization_results(output_dir, metrics, runs, history, scenarios, curve_seed):
    summary = format_test_comparison(summarize_test_models(metrics, runs), scenarios)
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
    tables = {'summary.csv': summary, 'test_metrics_by_log.csv': logs,
              'learning_curves.csv': curves, 'runtime_summary.csv': runtime}
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as staging:
        for filename, table in tables.items():
            table.to_csv(Path(staging) / filename, index=False, encoding='utf-8-sig')
        for filename in tables:
            (Path(staging) / filename).replace(output_dir / filename)
    return output_dir


def run_experiment(args, project_root, settings, *, save_outputs=True, summary_only=False,
                   return_history=False, visualization_only=False, save_checkpoints=False):
    """Run fixed settings, selecting model weights on validation before scoring test.

    Paths and device come directly from the notebook. With evaluate_test=False,
    test data is never opened. Training-free baselines are evaluated for each seed's masks.
    Results use args.output_dir directly; reruns overwrite files at stable paths.
    With save_outputs=False, validation metrics are returned as a DataFrame and
    no files are written. This mode is for tuning and forbids test evaluation.
    In tuning mode, return_history=True returns (validation metrics, training history).
    With summary_only=True, each fitted model is scored in memory and the only
    output is the test comparison CSV. The return value is the CSV path.
    With visualization_only=True, evaluate in memory and write the four report CSVs.
    Set save_checkpoints=True to also save the fitted models in visualization mode.
    Test runs save test evaluation metrics only; validation still selects the
    checkpoint and remains in the per-epoch training history.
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
    run_id = output_dir.name
    manifest = {
        'run_id': run_id, 'status': 'validating_data', 'models': names, 'seeds': seeds,
        'data_root': str(data_root.resolve()), 'evaluate_test': args.evaluate_test, 'runs': [],
        'evaluation_splits': ['test'] if args.evaluate_test else ['val'],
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
        preprocessing, data, metadata, hashes = load_and_check_data(
            data_root, args.evaluate_test, mask_seed=seeds[0],
        )
        data_by_seed = {seeds[0]: data}
        for seed in seeds[1:]:
            _, data_by_seed[seed], _, seed_hashes = load_and_check_data(
                data_root, args.evaluate_test, mask_seed=seed,
            )
            if hashes != seed_hashes:
                raise ValueError('Preprocessed data changed between mask generations.')
        manifest.update(data_sha256=hashes)
        if save_artifacts:
            manifest['provenance'] = source_info(project_root)
        manifest['split_counts'] = {
            split: {'segments': len(frame), 'wells': frame['WELL'].nunique()}
            for split, frame in metadata.items()
        }
        if save_artifacts:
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
                if save_artifacts or save_checkpoints:
                    folder.mkdir(parents=True, exist_ok=True)
                config = make_config(name, common, settings, seed, args, folder)
                model = MODEL_CLASSES[name](config)
                is_neural = model.requires_training and name != 'xgboost'
                LOGGER.info('%s | seed=%d | %s', LABELS[name], seed, asdict(config))
                fit_seconds = None
                if model.requires_training:
                    validation = {**next(iter(data['val'].values())), 'validation_scenarios': data['val']}
                    monitor = data['val']['Block-20'] if name == 'xgboost' else validation
                    started = synchronized_time(config.device)
                    model.fit(data['train'], monitor)
                    fit_seconds = synchronized_time(config.device) - started
                artifact = _save_checkpoint(model, folder) if save_artifacts or save_checkpoints else None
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
                if report_only or not args.evaluate_test:
                    split = 'test' if report_only else 'val'
                    metrics.extend(evaluate_details(model, data[split], preprocessing, name, seed, split))
                    _save_results(result_dir, manifest, metrics, history)
                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # 3. Evaluate frozen checkpoints on test; test never selects a model.
        if args.evaluate_test and save_artifacts:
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
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        manifest['status'] = 'complete'
        _save_results(result_dir, manifest, metrics, history)
        if visualization_only:
            return _save_visualization_results(output_dir, metrics, manifest['runs'], history,
                                               preprocessing['missing_scenarios'], curve_seed)
        if summary_only:
            summary = summarize_test_models(metrics, manifest['runs'])
            comparison = format_test_comparison(summary, preprocessing['missing_scenarios'])
            output_dir.mkdir(parents=True, exist_ok=True)
            output = output_dir / 'test_model_comparison.csv'
            with NamedTemporaryFile(dir=output_dir, suffix='.tmp', delete=False) as stream:
                temporary = Path(stream.name)
            try:
                comparison.to_csv(temporary, index=False, encoding='utf-8-sig')
                temporary.replace(output)
            finally:
                temporary.unlink(missing_ok=True)
            return output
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
