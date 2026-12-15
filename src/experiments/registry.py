"""Model names and configuration construction used by the experiment runner."""

from dataclasses import fields

import torch

from src.models.base import ModelConfig
from src.models.linear_interpolation import LinearInterpolation
from src.models.locf import LOCF
from src.models.xgboost import XGBoost, XGBoostConfig
from src.models.brits import BRITS, BRITSConfig
from src.models.saits import SAITS, SAITSConfig
from src.models.conv_saits import ConvSAITS, ConvSAITSConfig
from src.models.flexlognet import FlexLogNet, FlexLogNetConfig

_MODELS = {
    'locf': (LOCF, ModelConfig, 'LOCF'),
    'linear_interpolation': (LinearInterpolation, ModelConfig, 'Nội suy tuyến tính'),
    'xgboost': (XGBoost, XGBoostConfig, 'XGBoost'),
    'brits': (BRITS, BRITSConfig, 'BRITS'),
    'saits': (SAITS, SAITSConfig, 'SAITS'),
    'conv_saits': (ConvSAITS, ConvSAITSConfig, 'Conv-SAITS'),
    'flexlognet': (FlexLogNet, FlexLogNetConfig, 'FlexLogNet'),
}
MODEL_CLASSES = {name: model for name, (model, _, _) in _MODELS.items()}
CONFIG_CLASSES = {name: config for name, (_, config, _) in _MODELS.items()}
LABELS = {name: label for name, (_, _, label) in _MODELS.items()}


def build_config(name, parameters):
    config_class = CONFIG_CLASSES[name]
    if name == "conv_saits":
        # Saved Conv-SAITS settings can contain fields from earlier experiments.
        names = {field.name for field in fields(config_class)}
        parameters = {key: value for key, value in parameters.items() if key in names}
    return config_class(**parameters)


def check_device(device):
    """Use the requested device explicitly; fail if CUDA cannot run."""
    if device not in {'cpu', 'cuda'}:
        raise ValueError('device must be cpu or cuda')
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    return device


def make_config(name, common, settings, seed, args):
    parameters = {**common, **settings.get(name, {}), 'seed': seed}
    device = check_device(getattr(args, 'device', 'cpu'))
    if name == 'xgboost':
        parameters.update(n_estimators=args.xgb_estimators, device=device)
    elif MODEL_CLASSES[name].requires_training:
        parameters.update(epochs=getattr(args, f'{name}_epochs'),
                          patience=getattr(args, f'{name}_patience'), device=device)
    return build_config(name, parameters)
