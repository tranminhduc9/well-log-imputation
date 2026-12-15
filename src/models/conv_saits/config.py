"""Hyperparameters and ablation settings for Conv-SAITS."""

from dataclasses import dataclass
import math

from src.models.base import ModelConfig


@dataclass(frozen=True)
class ConvSAITSConfig(ModelConfig):
    """Configuration for Conv-SAITS.

    The default encoder follows the supplied architecture: multi-scale
    depthwise convolution with kernels (3, 7, 15), channel mixing and variable
    mixing. Set ``multi_scale_conv=False`` for a single-kernel ablation;
    ``kernel_size`` is used only in that mode. Kernels must be odd to preserve
    sequence length.
    """

    n_layers: int = 2
    d_model: int = 256
    d_inner: int = 128
    n_heads: int = 4
    encoder_channels: int = 16
    kernel_size: int = 51
    multi_scale_conv: bool = True
    multi_scale_kernels: tuple[int, ...] = (3, 7, 15)
    conv_expansion: int = 2
    dropout: float = 0.1
    attn_dropout: float = 0.1
    masking_strategy: str = "mixed"
    masking_rate: float = 0.2
    diagonal_attention_mask: bool = True
    ort_weight: float = 1.0
    mit_weight: float = 1.0
    gradient_clip: float | None = None
    mit_reduction: str = "segment"
    min_delta: float = 1e-4
    independent_shuffle: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.mit_reduction not in {"segment", "point"}:
            raise ValueError("mit_reduction must be 'segment' or 'point'.")
        sizes = ("n_layers", "d_model", "d_inner", "n_heads", "encoder_channels", "kernel_size", "conv_expansion")
        invalid = [name for name in sizes if getattr(self, name) <= 0]
        if invalid:
            raise ValueError("Conv-SAITS architecture settings must be positive: " + ", ".join(invalid))
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads.")
        if self.d_model % 2:
            raise ValueError("d_model must be even for sinusoidal positional encoding.")
        if self.kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd to preserve sequence length.")
        kernels = tuple(self.multi_scale_kernels)
        object.__setattr__(self, "multi_scale_kernels", kernels)
        if not kernels or len(set(kernels)) != len(kernels):
            raise ValueError("multi_scale_kernels must contain unique values.")
        if any(type(value) is not int or value <= 0 or value % 2 == 0 for value in kernels):
            raise ValueError("multi_scale_kernels must be positive odd integers.")
        if self.diagonal_attention_mask and self.seq_len < 2:
            raise ValueError("Diagonal attention requires at least two time steps.")
        if not 0 <= self.dropout < 1 or not 0 <= self.attn_dropout < 1:
            raise ValueError("Conv-SAITS dropout rates must be in [0, 1).")
        if not 0 < self.masking_rate < 1:
            raise ValueError("masking_rate must be in (0, 1).")
        if self.masking_strategy not in {"mixed", "random"}:
            raise ValueError("masking_strategy must be 'mixed' or 'random'.")
        if self.ort_weight < 0 or self.mit_weight < 0 or self.min_delta < 0:
            raise ValueError("Conv-SAITS loss weights and min_delta must be non-negative.")
        if self.gradient_clip is not None and (
            not math.isfinite(self.gradient_clip) or self.gradient_clip <= 0
        ):
            raise ValueError("gradient_clip must be None or finite and positive.")
        if self.ort_weight == self.mit_weight == 0:
            raise ValueError("At least one Conv-SAITS loss weight must be positive.")
