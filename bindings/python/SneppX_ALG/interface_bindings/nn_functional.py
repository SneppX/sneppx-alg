"""torch.nn.functional-compatible namespace (``F.*``).

Wraps the differentiable ops defined on ``Tensor`` / in ``advanced_ops`` /
``autograd_ops`` so users can call them in the familiar functional style, e.g.::

    import SneppX_ALG as sx
    from SneppX_ALG.nn import functional as F

    y = F.relu(x)
    out = F.linear(x, w, b)
    loss = F.cross_entropy(logits, targets)

Additive only — re-exports existing op implementations where they exist and adds
thin wrappers for the missing common entries.
"""

from typing import Optional, Tuple, Union
import numpy as np

from .tensor import Tensor
from . import advanced_ops
from . import autograd_ops

__all__ = [
    # activations
    "relu",
    "leaky_relu",
    "elu",
    "selu",
    "gelu",
    "silu",
    "sigmoid",
    "tanh",
    "softmax",
    "log_softmax",
    "softplus",
    "softsign",
    "mish",
    "hardswish",
    "hardtanh",
    "hardsigmoid",
    "hardshrink",
    "softshrink",
    "tanhshrink",
    "threshold",
    "glu",
    "prelu",
    # linear / conv / pool / norm
    "linear",
    "conv1d",
    "conv2d",
    "conv3d",
    "conv_transpose1d",
    "conv_transpose2d",
    "conv_transpose3d",
    "embedding",
    "embedding_bag",
    "max_pool1d",
    "max_pool2d",
    "max_pool3d",
    "avg_pool1d",
    "avg_pool2d",
    "avg_pool3d",
    "adaptive_avg_pool1d",
    "adaptive_avg_pool2d",
    "adaptive_avg_pool3d",
    "adaptive_max_pool1d",
    "adaptive_max_pool2d",
    "adaptive_max_pool3d",
    "layer_norm",
    "batch_norm",
    "group_norm",
    "instance_norm",
    "rms_norm",
    "dropout",
    # padding
    "pad",
    "constant_pad_nd",
    "reflection_pad1d",
    "reflection_pad2d",
    "replication_pad1d",
    "replication_pad2d",
    "zero_pad2d",
    # shape
    "flatten",
    "unflatten",
    "unfold",
    "fold",
    # losses
    "mse_loss",
    "l1_loss",
    "smooth_l1_loss",
    "huber_loss",
    "cross_entropy",
    "nll_loss",
    "kl_div",
    "binary_cross_entropy",
    "binary_cross_entropy_with_logits",
    "margin_ranking_loss",
    "triplet_margin_loss",
    "cosine_embedding_loss",
    "ctc_loss",
    "soft_margin_loss",
    "poisson_nll_loss",
    # misc
    "interpolate",
    "pixel_shuffle",
    "pixel_unshuffle",
    "channel_shuffle",
    "one_hot",
    "pad_sequence",
]


# ---------------------------------------------------------------------------
# Activations
# ---------------------------------------------------------------------------
def relu(input: Tensor, inplace: bool = False) -> Tensor:
    return input.relu()


def relu_(input: Tensor) -> Tensor:
    return input.relu()


def leaky_relu(
    input: Tensor, negative_slope: float = 0.01, inplace: bool = False
) -> Tensor:
    return input.leaky_relu(negative_slope)


def elu(input: Tensor, alpha: float = 1.0, inplace: bool = False) -> Tensor:
    return input.elu(alpha)


def selu(input: Tensor, inplace: bool = False) -> Tensor:
    return input.selu()


def gelu(input: Tensor, approximate: str = "none") -> Tensor:
    return input.gelu()


def silu(input: Tensor, inplace: bool = False) -> Tensor:
    return input.silu()


def mish(input: Tensor, inplace: bool = False) -> Tensor:
    return input.mish()


def sigmoid(input: Tensor) -> Tensor:
    return input.sigmoid()


def tanh(input: Tensor) -> Tensor:
    return input.tanh()


def softmax(
    input: Tensor, dim: Optional[int] = None, _stacklevel: int = 3, dtype=None
) -> Tensor:
    if dim is None:
        dim = -1
    return input.softmax(dim)


def log_softmax(
    input: Tensor, dim: Optional[int] = None, _stacklevel: int = 3, dtype=None
) -> Tensor:
    if dim is None:
        dim = -1
    return input.log_softmax(dim)


def softplus(input: Tensor, beta: float = 1.0, threshold: float = 20.0) -> Tensor:
    return input.softplus(beta, threshold)


def softsign(input: Tensor) -> Tensor:
    return input.softsign()


def hardswish(input: Tensor, inplace: bool = False) -> Tensor:
    return input.hardswish()


def hardtanh(
    input: Tensor, min_val: float = -1.0, max_val: float = 1.0, inplace: bool = False
) -> Tensor:
    return input.hardtanh(min_val, max_val)


def hardsigmoid(input: Tensor, inplace: bool = False) -> Tensor:
    return input.hardsigmoid()


def hardshrink(input: Tensor, lambd: float = 0.5) -> Tensor:
    return input.hardshrink(lambd)


def softshrink(input: Tensor, lambd: float = 0.5) -> Tensor:
    return input.softshrink(lambd)


def tanhshrink(input: Tensor) -> Tensor:
    return input.tanhshrink()


def threshold(
    input: Tensor, threshold: float, value: float, inplace: bool = False
) -> Tensor:
    return input.threshold(threshold, value)


def glu(input: Tensor, dim: int = -1) -> Tensor:
    return input.glu(dim)


def prelu(input: Tensor, weight: Tensor) -> Tensor:
    from .autograd_ops import PReluFn

    return PReluFn.apply(input, weight)


# ---------------------------------------------------------------------------
# Linear / conv / pool / norm / embedding
# ---------------------------------------------------------------------------
def linear(input: Tensor, weight: Tensor, bias: Optional[Tensor] = None) -> Tensor:
    # y = x @ W^T + b — built with differentiable tensor ops (matches
    # advanced_ops.linear values) so the functional form is trainable.
    out = input @ weight.T
    if bias is not None:
        out = out + bias
    return out


def conv1d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    if groups == 1:
        from .autograd_ops import Conv1d as _Conv1dFn

        stride_ = stride if not hasattr(stride, "__getitem__") else stride[0]
        padding_ = padding if not hasattr(padding, "__getitem__") else padding[0]
        dilation_ = dilation if not hasattr(dilation, "__getitem__") else dilation[0]
        y = _Conv1dFn.apply(input, weight, stride_, padding_, dilation_)
        if bias is not None:
            c_out = weight.shape[0]
            y = y + bias.reshape(1, c_out, 1)
        return y
    return advanced_ops.conv1d(input, weight, bias, stride, padding, dilation, groups)


def conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    stride = _pair(stride)
    padding = _pair(padding)
    dilation = _pair(dilation)
    if groups == 1:
        from .autograd_ops import Conv2d as _Conv2dFn

        return _Conv2dFn.apply(input, weight, bias, stride, padding, dilation, groups)
    return advanced_ops.conv2d(input, weight, bias, stride, padding, dilation, groups)


def conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    stride = _triple(stride)
    padding = _triple(padding)
    dilation = _triple(dilation)
    if groups == 1:
        from .autograd_ops import Conv3d as _Conv3dFn

        return _Conv3dFn.apply(input, weight, bias, stride, padding, dilation, groups)
    return advanced_ops.conv3d(input, weight, bias, stride, padding, dilation, groups)


def conv_transpose1d(
    input,
    weight,
    bias=None,
    stride=1,
    padding=0,
    output_padding=0,
    groups=1,
    dilation=1,
):
    from .autograd_ops import ConvTransposeNd as _CTNdFn

    return _CTNdFn.apply(
        input, weight, bias, stride, padding, output_padding, groups, dilation
    )


def conv_transpose2d(
    input,
    weight,
    bias=None,
    stride=1,
    padding=0,
    output_padding=0,
    groups=1,
    dilation=1,
):
    stride = _pair(stride)
    padding = _pair(padding)
    output_padding = _pair(output_padding)
    dilation = _pair(dilation)
    from .autograd_ops import ConvTranspose2d as _CT2dFn

    return _CT2dFn.apply(
        input, weight, bias, stride, padding, output_padding, groups, dilation
    )


def conv_transpose3d(
    input,
    weight,
    bias=None,
    stride=1,
    padding=0,
    output_padding=0,
    groups=1,
    dilation=1,
):
    if groups == 1:
        from .autograd_ops import ConvTransposeNd as _CTNdFn

        return _CTNdFn.apply(
            input, weight, bias, stride, padding, output_padding, groups, dilation
        )
    return advanced_ops.conv_transpose3d(
        input, weight, bias, stride, padding, output_padding, groups, dilation
    )


def embedding(
    input: Tensor,
    weight: Tensor,
    padding_idx=None,
    max_norm=None,
    norm_type=2.0,
    scale_grad_by_freq=False,
    sparse=False,
) -> Tensor:
    from .autograd_ops import EmbeddingFn

    return EmbeddingFn.apply(weight, input, padding_idx, max_norm, norm_type)


def embedding_bag(
    input: Tensor,
    weight: Tensor,
    offsets: Optional[Tensor] = None,
    mode: str = "mean",
    include_last_offset: bool = False,
    sparse: bool = False,
) -> Tensor:
    from .autograd_ops import EmbeddingBagFn

    idx = input.data.astype(np.int64).reshape(-1)
    off = offsets.data.astype(np.int64) if offsets is not None else None
    return EmbeddingBagFn.apply(weight, idx, off, mode, None)


def max_pool1d(
    input: Tensor,
    kernel_size,
    stride=None,
    padding=0,
    dilation=1,
    ceil_mode=False,
    return_indices=False,
):
    if not return_indices:
        from .autograd_ops import MaxPool

        k = _single(kernel_size)
        s = _single(stride) if stride is not None else k
        return MaxPool.apply(input, k, s, _single(padding), _single(dilation))
    x = input.data
    if isinstance(kernel_size, int):
        kernel_size = (kernel_size,)
    if stride is None:
        stride = kernel_size
    if isinstance(stride, int):
        stride = (stride,)
    if isinstance(padding, int):
        padding = (padding,)
    (k,) = kernel_size
    (s,) = stride
    (p,) = padding
    L = x.shape[-1]
    L_out = (L + 2 * p - k) // s + 1
    if p:
        x = np.pad(
            x,
            [(0, 0)] * (x.ndim - 1) + [(p, p)],
            mode="constant",
            constant_values=-np.inf,
        )
    out = np.zeros(x.shape[:-1] + (L_out,), dtype=np.float32)
    idx = np.zeros_like(out, dtype=np.int64)
    for i in range(L_out):
        win = x[..., i * s : i * s + k]
        m = win.max(axis=-1)
        out[..., i] = m
        if return_indices:
            idx[..., i] = i * s + win.argmax(axis=-1)
    if return_indices:
        return Tensor.from_numpy(out), Tensor.from_numpy(idx)
    return Tensor.from_numpy(out)


def max_pool2d(
    input: Tensor,
    kernel_size,
    stride=None,
    padding=0,
    dilation=1,
    ceil_mode=False,
    return_indices=False,
):
    if not return_indices:
        from .autograd_ops import MaxPool

        return MaxPool.apply(
            input,
            _pair(kernel_size),
            _pair(stride) if stride is not None else _pair(kernel_size),
            _pair(padding),
            _pair(dilation),
        )
    return advanced_ops.max_pool2d(
        input,
        kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        return_indices=return_indices,
    )


def max_pool3d(
    input: Tensor,
    kernel_size,
    stride=None,
    padding=0,
    dilation=1,
    ceil_mode=False,
    return_indices=False,
):
    if not return_indices:
        from .autograd_ops import MaxPool

        return MaxPool.apply(
            input,
            _triple(kernel_size),
            _triple(stride) if stride is not None else _triple(kernel_size),
            _triple(padding),
            _triple(dilation),
        )
    x = input.data
    k = _triple(kernel_size)
    s = _triple(stride) if stride is not None else k
    p = _triple(padding)
    kd, kh, kw = k
    sd, sh, sw = s
    pd, ph, pw = p
    if p[0] or p[1] or p[2]:
        x = np.pad(
            x,
            [(0, 0)] * (x.ndim - 3) + [(pd, pd), (ph, ph), (pw, pw)],
            mode="constant",
            constant_values=-np.inf,
        )
    D, H, W = x.shape[-3:]
    od = (D + 2 * pd - kd) // sd + 1
    oh = (H + 2 * ph - kh) // sh + 1
    ow = (W + 2 * pw - kw) // sw + 1
    out = np.zeros(x.shape[:-3] + (od, oh, ow), dtype=np.float32)
    idx = np.zeros_like(out, dtype=np.int64)
    for i in range(od):
        for j in range(oh):
            for kk in range(ow):
                win = x[
                    ...,
                    i * sd : i * sd + kd,
                    j * sh : j * sh + kh,
                    kk * sw : kk * sw + kw,
                ]
                flat = win.reshape(win.shape[:-3] + (-1,))
                m = flat.max(axis=-1)
                out[..., i, j, kk] = m
                if return_indices:
                    idx[..., i, j, kk] = flat.argmax(axis=-1)
    if return_indices:
        return Tensor.from_numpy(out), Tensor.from_numpy(idx)
    return Tensor.from_numpy(out)


def avg_pool1d(
    input: Tensor,
    kernel_size,
    stride=None,
    padding=0,
    ceil_mode=False,
    count_include_pad=True,
) -> Tensor:
    from .autograd_ops import AvgPool

    k = _single(kernel_size)
    s = _single(stride) if stride is not None else k
    return AvgPool.apply(input, k, s, _single(padding))


def avg_pool2d(
    input: Tensor,
    kernel_size,
    stride=None,
    padding=0,
    ceil_mode=False,
    count_include_pad=True,
    divisor_override=None,
) -> Tensor:
    from .autograd_ops import AvgPool

    k = _pair(kernel_size)
    s = _pair(stride) if stride is not None else k
    return AvgPool.apply(input, k, s, _pair(padding))


def avg_pool3d(
    input: Tensor,
    kernel_size,
    stride=None,
    padding=0,
    ceil_mode=False,
    count_include_pad=True,
    divisor_override=None,
) -> Tensor:
    from .autograd_ops import AvgPool

    k = _triple(kernel_size)
    s = _triple(stride) if stride is not None else k
    return AvgPool.apply(input, k, s, _triple(padding))


def adaptive_avg_pool1d(input: Tensor, output_size) -> Tensor:
    from .autograd_ops import AdaptiveAvgPoolFn

    return AdaptiveAvgPoolFn.apply(input, _single(output_size), True)


def adaptive_avg_pool2d(input: Tensor, output_size) -> Tensor:
    from .autograd_ops import AdaptiveAvgPoolFn

    return AdaptiveAvgPoolFn.apply(input, _pair(output_size))


def adaptive_avg_pool3d(input: Tensor, output_size) -> Tensor:
    from .autograd_ops import AdaptiveAvgPoolFn

    return AdaptiveAvgPoolFn.apply(input, _triple(output_size), True)


def adaptive_max_pool1d(input: Tensor, output_size, return_indices=False):
    from .autograd_ops import AdaptiveMaxPoolFn

    return AdaptiveMaxPoolFn.apply(input, _single(output_size), True)


def adaptive_max_pool2d(input: Tensor, output_size, return_indices=False) -> Tensor:
    from .autograd_ops import AdaptiveMaxPoolFn

    return AdaptiveMaxPoolFn.apply(input, _pair(output_size), False)


def adaptive_max_pool3d(input: Tensor, output_size, return_indices=False) -> Tensor:
    from .autograd_ops import AdaptiveMaxPoolFn

    return AdaptiveMaxPoolFn.apply(input, _triple(output_size), True)


def layer_norm(
    input: Tensor, normalized_shape, weight=None, bias=None, eps=1e-5
) -> Tensor:
    if isinstance(normalized_shape, int):
        normalized_shape = (normalized_shape,)
    if weight is None:
        weight = Tensor.ones(normalized_shape, dtype=input.dtype)
    if bias is None:
        bias = Tensor.zeros(normalized_shape, dtype=input.dtype)
    return input.layer_norm(weight, bias, eps)


def rms_norm(input: Tensor, normalized_shape, weight=None, eps=1e-6) -> Tensor:
    if isinstance(normalized_shape, int):
        normalized_shape = (normalized_shape,)
    if weight is None:
        weight = Tensor.ones(normalized_shape, dtype=input.dtype)
    bias = Tensor.zeros(normalized_shape, dtype=input.dtype)
    return input.layer_norm(weight, bias, eps)


def batch_norm(
    input,
    running_mean,
    running_var,
    weight=None,
    bias=None,
    training=False,
    momentum=0.1,
    eps=1e-5,
):
    from .nn import BatchNormFn

    if weight is None:
        C = input.shape[1]
        weight = Tensor.ones((C,), dtype=input.dtype)
    if bias is None:
        C = input.shape[1]
        bias = Tensor.zeros((C,), dtype=input.dtype)
    training = training and running_mean is None and running_var is None
    if running_mean is None:
        C = input.shape[1]
        running_mean = Tensor.zeros((C,))
    if running_var is None:
        C = input.shape[1]
        running_var = Tensor.ones((C,))
    return BatchNormFn.apply(
        input, weight, bias, running_mean, running_var, training, momentum, eps
    )


def group_norm(input, num_groups, weight=None, bias=None, eps=1e-5):
    from .nn import GroupNormFn

    if weight is None:
        C = input.shape[1]
        weight = Tensor.ones((C,), dtype=input.dtype)
    if bias is None:
        C = input.shape[1]
        bias = Tensor.zeros((C,), dtype=input.dtype)
    return GroupNormFn.apply(input, weight, bias, num_groups, eps)


def instance_norm(
    input,
    running_mean=None,
    running_var=None,
    weight=None,
    bias=None,
    use_input_stats=True,
    momentum=0.1,
    eps=1e-5,
) -> Tensor:
    from .nn import InstanceNormFn

    if weight is None:
        C = input.shape[1]
        weight = Tensor.ones((C,), dtype=input.dtype)
    if bias is None:
        C = input.shape[1]
        bias = Tensor.zeros((C,), dtype=input.dtype)
    if running_mean is None:
        C = input.shape[1]
        running_mean = Tensor.zeros((C,))
    if running_var is None:
        C = input.shape[1]
        running_var = Tensor.ones((C,))
    return InstanceNormFn.apply(input, weight, bias, running_mean, running_var, eps)


def dropout(
    input: Tensor, p: float = 0.5, training: bool = True, inplace: bool = False
) -> Tensor:
    if not training or p == 0:
        return input
    return input.dropout(p)


# ---------------------------------------------------------------------------
# Padding
# ---------------------------------------------------------------------------
def pad(
    input: Tensor,
    pad: Tuple[int, ...],
    mode: str = "constant",
    value: Optional[float] = None,
) -> Tensor:
    from .nn import _ConstantPadNd

    m = _pad_mode_to_module(mode, len(pad) // 2)
    if mode == "constant" and value is not None:
        cls = _pad_mode_to_module("constant", len(pad) // 2)
        inst = cls(pad)
        inst.value = value
        return inst(input)
    inst = _pad_mode_to_module(mode, len(pad) // 2)(pad)
    return inst(input)


def _pad_mode_to_module(mode: str, ndim: int):
    from .nn import (
        ConstantPad1d,
        ConstantPad2d,
        ConstantPad3d,
        ReflectionPad1d,
        ReflectionPad2d,
        ReflectionPad3d,
        ReplicationPad1d,
        ReplicationPad2d,
        ReplicationPad3d,
    )

    const = {1: ConstantPad1d, 2: ConstantPad2d, 3: ConstantPad3d}
    refl = {1: ReflectionPad1d, 2: ReflectionPad2d, 3: ReflectionPad3d}
    repl = {1: ReplicationPad1d, 2: ReplicationPad2d, 3: ReplicationPad3d}
    if mode == "constant":
        return const[ndim]
    if mode in ("reflect", "reflection"):
        return refl[ndim]
    if mode in ("replicate", "edge", "replication"):
        return repl[ndim]
    raise ValueError(f"pad mode {mode!r} not supported")


def constant_pad_nd(input: Tensor, padding, value: float = 0.0) -> Tensor:
    return pad(
        input,
        tuple(padding) if not isinstance(padding, int) else (padding,) * 2,
        mode="constant",
        value=value,
    )


def reflection_pad1d(input: Tensor, padding) -> Tensor:
    return _pad_mode_to_module("reflect", 1)(padding)(input)


def reflection_pad2d(input: Tensor, padding) -> Tensor:
    return _pad_mode_to_module("reflect", 2)(padding)(input)


def reflection_pad3d(input: Tensor, padding) -> Tensor:
    return _pad_mode_to_module("reflect", 3)(padding)(input)


def replication_pad1d(input: Tensor, padding) -> Tensor:
    return _pad_mode_to_module("replicate", 1)(padding)(input)


def replication_pad2d(input: Tensor, padding) -> Tensor:
    return _pad_mode_to_module("replicate", 2)(padding)(input)


def replication_pad3d(input: Tensor, padding) -> Tensor:
    return _pad_mode_to_module("replicate", 3)(padding)(input)


def zero_pad2d(input: Tensor, padding) -> Tensor:
    return constant_pad_nd(input, padding, 0.0)


# ---------------------------------------------------------------------------
# Shape transforms
# ---------------------------------------------------------------------------
def flatten(input: Tensor, start_dim: int = 0, end_dim: int = -1) -> Tensor:
    shape = input.shape
    ndim = len(shape)
    if end_dim < 0:
        end_dim = ndim + end_dim
    if start_dim < 0:
        start_dim = ndim + start_dim
    if start_dim == end_dim:
        return input
    pre = int(np.prod(shape[:start_dim])) if start_dim > 0 else 1
    mid = int(np.prod(shape[start_dim : end_dim + 1]))
    post = int(np.prod(shape[end_dim + 1 :])) if end_dim + 1 < ndim else 1
    if post != 1:
        return input.reshape(pre, mid, post)
    return input.reshape(pre, mid)


def unflatten(input: Tensor, dim: int, sizes) -> Tensor:
    sizes = tuple(sizes)
    shape = list(input.shape)
    dim = dim if dim >= 0 else input.ndim + dim
    shape[dim : dim + 1] = list(sizes)
    return input.reshape(*shape)


def unfold(input: Tensor, kernel_size, dilation=1, padding=0, stride=1) -> Tensor:
    from .nn import Unfold

    return Unfold(kernel_size, dilation, padding, stride)(input)


def fold(
    input: Tensor, output_size, kernel_size, dilation=1, padding=0, stride=1
) -> Tensor:
    from .nn import Fold

    return Fold(output_size, kernel_size, dilation, padding, stride)(input)


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------
_VALID_REDUCTIONS = ("none", "sum", "mean")


def _check_reduction(reduction: str) -> None:
    if reduction not in _VALID_REDUCTIONS:
        raise ValueError(
            f"reduction must be one of {_VALID_REDUCTIONS}, got {reduction!r}"
        )


def _numeric_dtype(input: Tensor):
    return np.asarray(input.data).dtype


def _numeric_target(target, input: Tensor) -> Tensor:
    """Return ``target`` as a Tensor with the same floating dtype as ``input``."""
    data = target.data if isinstance(target, Tensor) else target
    return Tensor(np.asarray(data, dtype=_numeric_dtype(input)), dtype=input.dtype)


def _index_target(target) -> np.ndarray:
    data = target.data if isinstance(target, Tensor) else target
    return np.asarray(data, dtype=np.int64)


def _class_weight(weight, input: Tensor) -> np.ndarray:
    data = weight.data if isinstance(weight, Tensor) else weight
    return np.asarray(data, dtype=_numeric_dtype(input))


def _masked_class_loss(
    per_sample: Tensor,
    sample_weights: Optional[np.ndarray],
    valid: np.ndarray,
    input: Tensor,
    reduction: str,
) -> Tensor:
    """Apply per-sample weights and the ignore mask to class-target losses."""
    if sample_weights is not None:
        per_sample = per_sample * Tensor(sample_weights, dtype=input.dtype)
    mask = valid.astype(_numeric_dtype(input))
    masked = per_sample * Tensor(mask, dtype=input.dtype)
    if reduction == "none":
        return masked
    if reduction == "sum":
        return masked.sum()
    if sample_weights is not None:
        denominator = float(np.asarray(sample_weights)[valid].sum())
    else:
        denominator = float(np.count_nonzero(valid))
    return masked.sum() / denominator


def _class_sample_weights(
    weight, indices: np.ndarray, valid: np.ndarray, input: Tensor
):
    if weight is None:
        return None
    weights = _class_weight(weight, input)
    safe = np.where(valid, indices, 0)
    return np.asarray(weights)[safe]


def mse_loss(input: Tensor, target: Tensor, reduction: str = "mean") -> Tensor:
    _check_reduction(reduction)
    diff = input - _numeric_target(target, input)
    return _reduce(diff.square(), reduction)


def l1_loss(input: Tensor, target: Tensor, reduction: str = "mean") -> Tensor:
    _check_reduction(reduction)
    diff = input - _numeric_target(target, input)
    return _reduce(diff.abs(), reduction)


def smooth_l1_loss(
    input: Tensor, target: Tensor, reduction: str = "mean", beta: float = 1.0
) -> Tensor:
    _check_reduction(reduction)
    if beta <= 0:
        raise ValueError(f"beta must be positive, got {beta!r}")
    diff = input - _numeric_target(target, input)
    abs_diff = diff.abs()
    capped = abs_diff.clamp_max(beta)
    loss = 0.5 * capped.square() / beta + (abs_diff - capped)
    return _reduce(loss, reduction)


def huber_loss(
    input: Tensor, target: Tensor, reduction: str = "mean", delta: float = 1.0
) -> Tensor:
    _check_reduction(reduction)
    if delta <= 0:
        raise ValueError(f"delta must be positive, got {delta!r}")
    diff = input - _numeric_target(target, input)
    abs_diff = diff.abs()
    capped = abs_diff.clamp_max(delta)
    loss = 0.5 * capped.square() + delta * (abs_diff - capped)
    return _reduce(loss, reduction)


def cross_entropy(
    input: Tensor,
    target: Tensor,
    weight=None,
    ignore_index=-100,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> Tensor:
    _check_reduction(reduction)
    if not 0.0 <= label_smoothing < 1.0:
        raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing!r}")
    log_probs = input.log_softmax(dim=-1)
    target_data = target.data if isinstance(target, Tensor) else target
    target_array = np.asarray(target_data)
    if target_array.ndim == input.ndim:
        # Probability targets: every class contributes to each sample.
        if label_smoothing:
            raise ValueError(
                "label_smoothing is not supported with probability targets"
            )
        per_sample = -(log_probs * _numeric_target(target, input))
        if weight is not None:
            per_sample = per_sample * Tensor(
                _class_weight(weight, input), dtype=input.dtype
            )
        return _reduce(per_sample.sum(dim=-1), reduction)

    indices = _index_target(target)
    valid = indices != ignore_index
    safe_indices = np.where(valid, indices, 0)
    sample_weights = _class_sample_weights(weight, safe_indices, valid, input)
    if input.ndim == 1:
        loss = -log_probs[safe_indices]
        if sample_weights is not None:
            loss = loss * float(np.asarray(sample_weights))
        if not bool(valid):
            loss = loss * 0.0
        return _reduce(loss, reduction)

    classes = input.shape[-1]
    rows = np.arange(indices.shape[0])
    loss = -log_probs[rows, safe_indices]
    if label_smoothing:
        smooth = -(label_smoothing / classes) * log_probs.sum(dim=-1)
        loss = (1.0 - label_smoothing) * loss + smooth
    return _masked_class_loss(loss, sample_weights, valid, input, reduction)


def nll_loss(
    input: Tensor,
    target: Tensor,
    weight=None,
    ignore_index=-100,
    reduction: str = "mean",
) -> Tensor:
    _check_reduction(reduction)
    target_data = target.data if isinstance(target, Tensor) else target
    target_array = np.asarray(target_data)
    if target_array.ndim == input.ndim:
        # One-hot / probability targets.
        per_sample = -(input * _numeric_target(target, input))
        if weight is not None:
            per_sample = per_sample * Tensor(
                _class_weight(weight, input), dtype=input.dtype
            )
        return _reduce(per_sample.sum(dim=-1), reduction)

    indices = _index_target(target)
    valid = indices != ignore_index
    safe_indices = np.where(valid, indices, 0)
    sample_weights = _class_sample_weights(weight, safe_indices, valid, input)
    if input.ndim == 1:
        loss = -input[safe_indices]
        if sample_weights is not None:
            loss = loss * float(np.asarray(sample_weights))
        if not bool(valid):
            loss = loss * 0.0
        return _reduce(loss, reduction)

    rows = np.arange(indices.shape[0])
    loss = -input[rows, safe_indices]
    return _masked_class_loss(loss, sample_weights, valid, input, reduction)


def kl_div(
    input: Tensor, target: Tensor, reduction: str = "mean", log_target: bool = False
) -> Tensor:
    _check_reduction(reduction)
    target_tensor = _numeric_target(target, input)
    if log_target:
        loss = target_tensor.exp() * (target_tensor - input)
    else:
        loss = target_tensor * (target_tensor.log() - input)
    return _reduce(loss, reduction)


def binary_cross_entropy(
    input: Tensor, target: Tensor, weight=None, reduction: str = "mean"
) -> Tensor:
    _check_reduction(reduction)
    if weight is not None:
        raise NotImplementedError("binary_cross_entropy does not support weight yet")
    target_tensor = _numeric_target(target, input)
    loss = -(target_tensor * input.log() + (1.0 - target_tensor) * (1.0 - input).log())
    return _reduce(loss, reduction)


def binary_cross_entropy_with_logits(
    input: Tensor, target: Tensor, weight=None, pos_weight=None, reduction: str = "mean"
) -> Tensor:
    _check_reduction(reduction)
    if weight is not None or pos_weight is not None:
        raise NotImplementedError(
            "binary_cross_entropy_with_logits does not support weight or "
            "pos_weight yet"
        )
    target_tensor = _numeric_target(target, input)
    loss = input.relu() - input * target_tensor + (1.0 + (-input.abs()).exp()).log()
    return _reduce(loss, reduction)


def margin_ranking_loss(
    input1: Tensor,
    input2: Tensor,
    target: Tensor,
    margin: float = 0.0,
    reduction: str = "mean",
) -> Tensor:
    _check_reduction(reduction)
    target_tensor = _numeric_target(target, input1)
    loss = (-target_tensor * (input1 - input2) + margin).clamp_min(0.0)
    return _reduce(loss, reduction)


def _pairwise_distance(x1: Tensor, x2: Tensor, p: float, eps: float) -> Tensor:
    diff = (x1 - x2).abs()
    distance = (diff**p).sum(dim=-1) ** (1.0 / p)
    return distance + eps


def triplet_margin_loss(
    anchor: Tensor,
    positive: Tensor,
    negative: Tensor,
    margin: float = 1.0,
    p: float = 2.0,
    eps: float = 1e-6,
    swap: bool = False,
    reduction: str = "mean",
) -> Tensor:
    _check_reduction(reduction)
    if swap:
        raise NotImplementedError("triplet_margin_loss does not support swap=True yet")
    distance_positive = _pairwise_distance(anchor, positive, p, eps)
    distance_negative = _pairwise_distance(anchor, negative, p, eps)
    loss = (distance_positive - distance_negative + margin).clamp_min(0.0)
    return _reduce(loss, reduction)


def cosine_embedding_loss(
    input1: Tensor,
    input2: Tensor,
    target: Tensor,
    margin: float = 0.0,
    reduction: str = "mean",
) -> Tensor:
    _check_reduction(reduction)
    target_array = np.asarray(
        target.data if isinstance(target, Tensor) else target
    ).ravel()
    if not np.all((target_array == 1) | (target_array == -1)):
        raise ValueError("cosine_embedding_loss target must contain only 1 or -1")
    target_tensor = Tensor(
        target_array.astype(_numeric_dtype(input1)), dtype=input1.dtype
    )
    numerator = (input1 * input2).sum(dim=-1)
    denominator = (input1.square().sum(dim=-1).sqrt() + 1e-10) * (
        input2.square().sum(dim=-1).sqrt() + 1e-10
    )
    cosine = numerator / denominator
    positive = 0.5 * (1.0 - target_tensor) * (cosine - margin).relu()
    negative = 0.5 * (1.0 + target_tensor) * (1.0 - cosine)
    return _reduce(positive + negative, reduction)


def ctc_loss(
    log_probs: Tensor,
    targets: Tensor,
    input_lengths,
    target_lengths,
    blank: int = 0,
    reduction: str = "mean",
    zero_infinity: bool = False,
) -> Tensor:
    return log_probs.ctc_loss(targets, input_lengths, target_lengths, blank, reduction)


def soft_margin_loss(input: Tensor, target: Tensor, reduction: str = "mean") -> Tensor:
    from . import nn as _nn

    return _nn.SoftMarginLoss(reduction)(input, target)


def poisson_nll_loss(
    input: Tensor,
    target: Tensor,
    log_input: bool = True,
    full: bool = False,
    eps: float = 1e-8,
    reduction: str = "mean",
) -> Tensor:
    from . import nn as _nn

    if log_input:
        loss = input.exp() - target * input
    else:
        loss = input - target * (input + eps).log()
    if full:
        y = target.data.astype(np.float64)
        const = (y * np.log(y + eps) - y + y * np.log(2 * np.pi) / 2).astype("float32")
        loss = loss + Tensor(const)
    return _nn._reduce_loss(loss, reduction)


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------
def interpolate(
    input: Tensor,
    size=None,
    scale_factor=None,
    mode: str = "nearest",
    align_corners=None,
    recompute_scale_factor=None,
) -> Tensor:
    from .nn import Upsample

    return Upsample(size=size, scale_factor=scale_factor, mode=mode)(input)


def pixel_shuffle(input: Tensor, upscale_factor: int) -> Tensor:
    from .nn import PixelShuffle

    return PixelShuffle(upscale_factor)(input)


def pixel_unshuffle(input: Tensor, downscale_factor: int) -> Tensor:
    from .nn import PixelUnshuffle

    return PixelUnshuffle(downscale_factor)(input)


def channel_shuffle(input: Tensor, groups: int) -> Tensor:
    from .nn import ChannelShuffle

    return ChannelShuffle(groups)(input)


def one_hot(tensor: Tensor, num_classes: int = -1) -> Tensor:
    idx = tensor.data.astype(np.int64).reshape(-1)
    n = idx.size
    if num_classes < 0:
        num_classes = int(idx.max() + 1)
    out = np.zeros((n, num_classes), dtype=np.float32)
    out[np.arange(n), idx] = 1.0
    return Tensor.from_numpy(out.reshape(tensor.shape + (num_classes,)))


def pad_sequence(
    sequences, batch_first: bool = False, padding_value: float = 0.0
) -> Tensor:
    """Pad a sequence of variable-length tensors to a common first dimension.

    Built from differentiable ``Cat`` / ``Stack`` / ``Permute`` ops so gradients
    flow back to each input sequence (the previous raw-NumPy build detached them).
    """
    if isinstance(sequences, Tensor):
        return sequences
    seqs = list(sequences)
    max_len = max(int(s.shape[0]) for s in seqs)
    trailing = tuple(seqs[0].shape[1:])
    padded = []
    for s in seqs:
        n = int(s.shape[0])
        if n < max_len:
            pad_shape = (max_len - n,) + trailing
            pad = Tensor.from_numpy(
                np.full(pad_shape, padding_value, dtype=s.data.dtype)
            )
            padded.append(autograd_ops.Cat.apply(s, pad, 0))
        else:
            padded.append(s)
    out = autograd_ops.Stack.apply(*padded, 0)
    if not batch_first:
        perm = [1, 0] + list(range(2, out.ndim))
        out = autograd_ops.Permute.apply(out, perm)
    return out


# ---------------------------------------------------------------------------
# internal helpers
# ---------------------------------------------------------------------------
def _pair(x):
    return (x, x) if isinstance(x, int) else tuple(x)


def _single(x):
    return (x,) if isinstance(x, int) else tuple(x)


def _triple(x):
    return (x, x, x) if isinstance(x, int) else tuple(x)


def _reduce(x, reduction: str):
    _check_reduction(reduction)
    if reduction == "none":
        return x
    if reduction == "sum":
        return x.sum()
    return x.mean()


def _pool_nd_mean(input, ndim, kernel_size, stride, padding):
    x = input.data
    k = kernel_size
    k = (k,) * ndim if isinstance(k, int) else tuple(k)
    s = (
        (k,)
        if stride is None
        else ((stride,) * ndim if isinstance(stride, int) else tuple(stride))
    )
    p = (padding,) * ndim if isinstance(padding, int) else tuple(padding)
    pieces = x.shape[:-ndim]
    if p[0]:
        padw = [(0, 0)] * (len(x.shape) - ndim) + [(p[i], p[i]) for i in range(ndim)]
        x = np.pad(x, padw, mode="constant")
    out_sh = pieces + tuple(
        (x.shape[-ndim + i] - k[i]) // s[i] + 1 for i in range(ndim)
    )
    out = np.zeros(out_sh, dtype=np.float32)
    iters = [range(o) for o in out_sh[-ndim:]]
    for oi in np.ndindex(*[range(o) for o in out_sh[-ndim:]]):
        slc = pieces + tuple(
            slice(oi[i] * s[i], oi[i] * s[i] + k[i]) for i in range(ndim)
        )
        out[(...,) + oi] = x[slc].mean()
    return Tensor.from_numpy(out)


def _adaptive_pool(input, output_size, mode="avg", ndim=1):
    x = np.asarray(input.data, dtype=np.float64)
    od = output_size
    od = (od,) * ndim if isinstance(od, int) else tuple(od)
    pieces = x.shape[:-ndim]
    inp_sp = x.shape[-ndim:]
    out = np.zeros(pieces + tuple(od), dtype=np.float32)
    for target in np.ndindex(*od):
        lo = []
        hi = []
        for d, (o, s) in enumerate(zip(od, inp_sp)):
            lo.append(int(np.floor(target[d] * s / o)))
            hi.append(int(np.ceil((target[d] + 1) * s / o)))
        slc = pieces + tuple(slice(lo[i], max(hi[i], lo[i] + 1)) for i in range(ndim))
        win = x[slc]
        out[(...,) + target] = win.max() if mode == "max" else win.mean()
    return Tensor.from_numpy(out)
