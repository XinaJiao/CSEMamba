"""Evaluation metrics and operation-level efficiency measurements."""
# metrics.py
import numpy as np

def eol(capacity, cycles, threshold):
    capacity=np.asarray(capacity);cycles=np.asarray(cycles,dtype=int)
    if len(capacity)!=len(cycles) or np.any(np.diff(cycles)<=0):
        raise ValueError('EOL requires strictly increasing original coordinates')
    below=np.flatnonzero(capacity<=threshold)
    return int(cycles[below[0]]) if len(below) else None

def metrics(actual,predicted,cycles,rated,sp,true_eol):
    actual=np.asarray(actual,dtype=np.float64);predicted=np.asarray(predicted,dtype=np.float64)
    if not len(actual) or not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError('Metrics require nonempty finite arrays')
    error=actual-predicted;variance=np.sum((actual-actual.mean())**2)
    predicted_eol=eol(predicted,cycles,.7*rated)
    ae=abs(predicted_eol-true_eol) if predicted_eol is not None and true_eol is not None else None
    return dict(mae=float(np.abs(error).mean()),rmse=float(np.sqrt(np.mean(error**2))),
        r2=float(1-np.sum(error**2)/variance) if variance>0 else None,
        ae=ae,re=float(ae/(true_eol-sp)) if ae is not None and true_eol>sp else None,
        n=len(actual),true_eol_cycle=true_eol,pred_eol_cycle=predicted_eol,
        eol_censored=predicted_eol is None,sp=sp)


# flops.py
from contextlib import ExitStack
from collections import Counter
from math import prod, log2, ceil
from typing import Any
import warnings

PROFILE_VERSION = "aten-forward-v4-fft-complex-estimated"


def count_trainable_parameters(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def count_parameters(model):
    # parameters() deduplicates shared Parameter objects; buffers are not weights.
    return int(sum(p.numel() for p in model.parameters()))


def _slice_first_sample(value):
    if hasattr(value, "shape") and getattr(value, "ndim", 0) > 0:
        return value[:1]
    if isinstance(value, dict):
        return {k: _slice_first_sample(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_slice_first_sample(v) for v in value)
    return value


def _move_to_device(value, device):
    if hasattr(value, "to"):
        return value.to(device)
    if isinstance(value, dict):
        return {k: _move_to_device(v, device) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_move_to_device(v, device) for v in value)
    return value


def _first_batch_x(dataloader):
    batch = next(iter(dataloader))
    return batch[0] if isinstance(batch, (list, tuple)) else batch


# These operations move/select/allocate data or manipulate integer indices.
# They perform no floating-point arithmetic under the convention below.
_ZERO_OPS = set("""
view _unsafe_view reshape alias detach detach_ clone contiguous copy_ _to_copy to
transpose t permute expand expand_as unsqueeze squeeze slice select narrow
split split_with_sizes chunk unbind cat stack unfold as_strided lift_fresh
unsafe_split unsafe_split_with_sizes unsafe_chunk
empty empty_like empty_strided zeros zeros_like ones ones_like full full_like
new_empty new_empty_strided new_zeros new_ones new_full resize_ fill_ zero_
arange scalar_tensor eye linspace index index_select _unsafe_index gather scatter scatter_
masked_fill masked_fill_ where nonzero is_nonzero _local_scalar_dense item
repeat repeat_interleave flip roll constant_pad_nd reflection_pad1d reflection_pad2d
replication_pad1d replication_pad2d replication_pad3d dropout native_dropout
bernoulli bernoulli_ uniform_ normal_ rand randn rand_like randn_like
isfinite isnan isinf eq ne gt ge lt le logical_and logical_or logical_not
bitwise_and bitwise_or any all argmax argmin sort argsort topk max min
resolve_conj resolve_neg _conj conj view_as_real view_as_complex triu tril
index_put_ index_put _index_put_impl_ slice_scatter select_scatter
embedding complex
""".split())
_ELEMENT_OPS = set("""
add add_ sub sub_ rsub mul mul_ div div_ true_divide floor_divide neg negative
abs sign exp expm1 log log1p log2 log10 sqrt rsqrt reciprocal pow square
sin cos tanh tanh_ sigmoid sigmoid_ relu relu_ leaky_relu clamp clamp_ clamp_min clamp_max
maximum minimum threshold round floor ceil trunc fmod remainder
""".split())

# These in-place variants have the same arithmetic and output shape as their
# ordinary counterparts. Keep this explicit so unknown fused ops still fail.
_INPLACE_ALIASES = {
    f"{name}_": name
    for name in (_ZERO_OPS | _ELEMENT_OPS | {
        "silu", "gelu", "elu", "addmm", "baddbmm", "addmv",
    })
    if not name.endswith("_")
}


def _is_minor_operation(operator):
    # Only allow known auxiliary families. An unfamiliar custom/fused kernel
    # might contain the entire model, so it must not silently pass as minor.
    if not operator.startswith("aten."):
        return False
    name = operator.split(".")[1]
    return name.startswith((
        "native_layer_norm", "layer_norm", "native_batch_norm",
        "_native_batch_norm", "batch_norm", "instance_norm", "group_norm",
        "native_group_norm", "rms_norm", "avg_pool", "max_pool",
        "adaptive_avg_pool", "_adaptive_avg_pool", "adaptive_max_pool",
        "upsample_", "_upsample_", "dropout", "native_dropout",
    )) or name in {
        "hardtanh", "hardtanh_", "hardsigmoid", "hardswish", "mish",
        "selu", "celu", "prelu", "_prelu_kernel", "leaky_relu_",
        "gelu_", "elu_", "softsign", "softshrink", "hardshrink",
        "_softmax", "softmax", "_safe_softmax", "_log_softmax", "log_softmax",
    }


def _tensor_output(output):
    if hasattr(output, "numel"):
        return output
    if isinstance(output, (list, tuple)):
        for value in output:
            tensor = _tensor_output(value)
            if tensor is not None:
                return tensor
    return None


def _operation_flops(name, args, kwargs, output):
    """Return an estimate, or None if this arithmetic op lacks a formula.

    Scalar arithmetic/transcendentals cost one; sigmoid/tanh are one special
    function, SiLU is sigmoid + multiply, GELU is estimated as eight ops.
    Copies, comparisons, integer arithmetic and indexing cost zero FLOPs.
    """
    name = _INPLACE_ALIASES.get(name, name)
    out = _tensor_output(output)
    if name in _ZERO_OPS:
        # max/min without dimensions are reductions; comparisons remain excluded.
        return 0
    if out is None or not (out.is_floating_point() or out.is_complex()):
        return 0
    n = out.numel()
    if name in {'_fft_r2c', '_fft_c2r', '_fft_c2c'}:
        # Algorithm-independent conventional FFT estimate: 5*N*log2(N)
        # real arithmetic for a complex FFT, half for real/Hermitian FFTs.
        # Include all transformed dimensions and all batch/channel signals.
        tensor = out if name == '_fft_c2r' else args[0]
        length = prod(tensor.shape[dim] for dim in args[1])
        batches = tensor.numel() // length
        cost = (5 if name == '_fft_c2c' else 2.5) * batches * length * log2(length)
        # ATen normalization mode: 0=none, 1=orthonormal, 2=divide by N.
        if args[2] != 0:cost += n * (2 if out.is_complex() else 1)
        return ceil(cost)
    if name in {'index_add', 'index_add_', 'scatter_add', 'scatter_add_'}:
        source=args[3]
        return source.numel() * (2 if source.is_complex() else 1) * (1 + int(kwargs.get('alpha',1)!=1))
    if name == 'angle':
        return n  # One atan2 special function per complex value.
    if name in {'fft_rfftfreq','fft_fftfreq'}:
        return n  # Scale each integer frequency index by 1/(N*d).
    if out.is_complex() or (args and hasattr(args[0],'is_complex') and args[0].is_complex()):
        # Real-equivalent complex arithmetic, not one FLOP per complex value.
        if name in {'mm','bmm','matmul','mv','dot'}:
            return 8*n*args[0].shape[-1]  # complex MAC: 6 multiply + 2 add
        if name in {'mul','mul_'}:
            complex_rhs=len(args)>1 and (isinstance(args[1],complex) or
                (hasattr(args[1],'is_complex') and args[1].is_complex()))
            return n*(6 if complex_rhs else 2)
        if name in {'div','div_','true_divide'}:
            return n*(11 if len(args)>1 and hasattr(args[1],'is_complex') and args[1].is_complex() else 2)
        if name in {'add','add_','sub','sub_','rsub','neg','negative'}:return 2*n
        if name == 'abs':return 4*n  # sqrt(real^2 + imag^2)
        if name in {'tanh','tanh_'}:return 9*n  # sinh(2x), cosh(2x), cos(2y), sin(2y), two divides
        if name == 'exp':return 5*n  # exp(x)*(cos(y) + i*sin(y))
        if name == 'reciprocal':return 6*n
        if name in {'sum','mean','cumsum'}:
            count=args[0].numel()
            return 2*(count if name in {'mean','cumsum'} else max(0,count-n))
        return None  # Do not apply a real-only formula to an unknown complex op.
    if name in _ELEMENT_OPS:
        return n * (2 if name in {"add", "add_", "sub", "sub_"} and kwargs.get("alpha", 1) != 1 else 1)
    if name in {"silu", "silu_"}:
        return 2 * n
    if name == "gelu":
        return 8 * n
    if name == "softplus":
        return 4 * n
    if name == "elu":
        return 3 * n
    if name == "glu":
        return 2 * n
    if name in {"mm", "bmm", "matmul", "mv", "dot"}:
        return 2 * n * args[0].shape[-1]
    if name in {"addmm", "baddbmm", "addmv"}:
        beta = kwargs.get("beta", 1)
        alpha = kwargs.get("alpha", 1)
        return 2 * n * args[1].shape[-1] + n * (int(beta != 0) + int(beta not in (0, 1)) + int(alpha != 1))
    if name in {"convolution", "_convolution", "conv1d", "conv2d", "conv3d"}:
        weight = args[1]
        if name in {"convolution", "_convolution"} and args[6]:
            return None  # Transposed convolution is not used by the target models.
        return 2 * n * prod(weight.shape[1:]) + (n if len(args) > 2 and args[2] is not None else 0)
    if name in {"sum", "mean", "cumsum"}:
        count = args[0].numel()
        return count if name in {"mean", "cumsum"} else max(0, count - n)
    if name in {"var", "std", "var_mean", "std_mean"}:
        count = args[0].numel()
        return 4 * count + (n if name.startswith("std") else 0)
    if name in {"_softmax", "softmax", "_safe_softmax", "_log_softmax", "log_softmax"}:
        return 5 * n
    if name in {"native_layer_norm", "layer_norm"}:
        # mean, variance, normalization, then optional affine scale and bias.
        weight = args[2] if len(args) > 2 else kwargs.get("weight")
        bias = args[3] if len(args) > 3 else kwargs.get("bias")
        return (6 + int(weight is not None) + int(bias is not None)) * n
    if name in {"native_batch_norm", "_native_batch_norm_legit", "_native_batch_norm_legit_no_training", "batch_norm"}:
        return 4 * n
    if name.startswith("avg_pool"):
        kernel = args[1]
        kernel = kernel if isinstance(kernel, (tuple, list)) else [kernel]
        return n * prod(kernel)
    if name.startswith("adaptive_avg_pool") or name.startswith("_adaptive_avg_pool"):
        return args[0].numel() + n
    if name.startswith("max_pool") or name.startswith("adaptive_max_pool"):
        return 0  # Comparisons only.
    if name.startswith("upsample_nearest"):
        return 0
    if name.startswith("upsample_linear1d"):
        return 3 * n  # Two weighted endpoints and one addition.
    if name == "_native_multi_head_attention":
        q, k, v, width, heads = args[:5]
        batch, query_len = q.shape[:2]
        key_len = k.shape[1]
        projections = 2 * width * width * batch * (query_len + 2 * key_len)
        projections += 2 * batch * query_len * width * width
        if args[6] is not None:
            projections += batch * (query_len + 2 * key_len) * width
        if args[8] is not None:
            projections += batch * query_len * width
        scores = batch * heads * query_len * key_len
        attention = 4 * batch * query_len * key_len * width + 5 * scores
        attention += batch * query_len * width  # Scale Q.
        if (args[10] if len(args) > 10 else kwargs.get("need_weights", True)) and (
                args[11] if len(args) > 11 else kwargs.get("average_attn_weights", True)):
            attention += scores
        return projections + attention
    if name == "_transformer_encoder_layer_fwd":
        src, width, heads = args[:3]
        batch, length = src.shape[:2]
        hidden = args[14].shape[0]
        tokens = batch * length
        attention = 8 * tokens * width * width + 4 * tokens * width
        attention += 4 * batch * length * length * width + 5 * batch * heads * length * length
        attention += tokens * width
        feedforward = 4 * tokens * width * hidden + tokens * (hidden + width)
        activation = (8 if args[7] else 1) * tokens * hidden
        norms_and_residuals = 18 * tokens * width
        return attention + feedforward + activation + norms_and_residuals
    if "scaled_dot_product" in name and "backward" not in name:
        q, k, v = args[:3]
        scores = prod(out.shape[:-2]) * q.shape[-2] * k.shape[-2]
        return 2 * scores * (q.shape[-1] + v.shape[-1]) + 6 * scores
    if name == "_transform_bias_rescale_qkv":
        # Fused QKV bias addition and query rescaling; projection is separate.
        return args[0].numel() + n
    if name == "_thnn_fused_lstm_cell":
        # Gate matrix multiplies are separate dispatches; only cell arithmetic here.
        has_bias = len(args) > 3 and args[3] is not None
        return n * (13 + (8 if has_bias else 0))
    if name == "_thnn_fused_gru_cell":
        has_bias = len(args) > 3 and args[3] is not None
        return n * (10 + (6 if has_bias else 0))
    return None


def _profile_operations(model, sample_x, torch_module):
    from torch.utils._python_dispatch import TorchDispatchMode

    class CounterMode(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.flops = 0
            self.unsupported = Counter()
            self.by_operator = Counter()

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            output = func(*args, **kwargs)
            name = func._schema.name.split("::")[-1]
            cost = _operation_flops(name, args, kwargs, output)
            if cost is None:
                self.unsupported[str(func)] += 1
            else:
                self.flops += int(cost)
                if cost:
                    self.by_operator[str(func)] += int(cost)
            return output

    counter = CounterMode()
    # Disable opaque recurrent/attention inference kernels for this pass only.
    # Standard ATen linear, bmm and gate ops then account for the full recurrence.
    with ExitStack() as stack:
        stack.enter_context(torch_module.backends.cudnn.flags(enabled=False))
        stack.enter_context(torch_module.backends.mkldnn.flags(enabled=False))
        mha = getattr(torch_module.backends, "mha", None)
        if mha is not None and hasattr(mha, "set_fastpath_enabled"):
            previous = mha.get_fastpath_enabled()
            mha.set_fastpath_enabled(False)
            stack.callback(mha.set_fastpath_enabled, previous)
        # Older torch versions lack the global MHA fastpath switch. A temporary
        # pre-hook disables TransformerEncoderLayer's fused path on newer ones;
        # unsupported older fused ops are explicitly reported rather than hidden.
        for module in model.modules():
            if isinstance(module, torch_module.nn.TransformerEncoderLayer):
                handle = module.register_forward_pre_hook(lambda _module, _inputs: None)
                stack.callback(handle.remove)
        with counter:
            model(sample_x)
    return counter.flops, dict(counter.unsupported), dict(counter.by_operator)


def _to_million(value):
    return None if value is None else float(value) / 1_000_000


def profile_model_complexity(model, dataloader, torch_module) -> dict[str, Any]:
    states = [(module, module.training) for module in model.modules()]
    flops = None
    unsupported = {}
    error = None
    partial = None
    by_operator = {}
    # Sampling shuffled loaders can consume RNG state; profiling must not change training.
    devices = list(range(torch_module.cuda.device_count())) if torch_module.cuda.is_available() else []
    try:
        with torch_module.random.fork_rng(devices=devices):
            sample_x = _slice_first_sample(_first_batch_x(dataloader))
            device = next(model.parameters(), torch_module.empty(0)).device
            sample_x = _move_to_device(sample_x, device)
            model.eval()
            with torch_module.no_grad():
                partial, unsupported, by_operator = _profile_operations(model, sample_x, torch_module)
            core_unsupported = {
                op: calls for op, calls in unsupported.items()
                if not _is_minor_operation(op)
            }
            if core_unsupported:
                raise RuntimeError(
                    f"Unsupported core or unclassified FLOPs operations: {core_unsupported}. "
                    "Add a counting formula before using this model's complexity estimate."
                )
            flops = partial
    except Exception as exc:
        raise RuntimeError(
            f"FLOPs profiling failed for {type(model).__name__}: {exc}"
        ) from exc
    finally:
        for module, training in states:
            module.training = training
    parameters = count_parameters(model)
    trainable = count_trainable_parameters(model)
    complete = not unsupported
    if unsupported:
        warnings.warn(
            f"Estimated FLOPs exclude auxiliary operations: {unsupported}. "
            "The numeric estimate is retained; see flops_unsupported_ops.",
            stacklevel=2,
        )
    return {
        "parameters": _to_million(parameters),
        "parameters_raw": parameters,
        "parameters_readable": f"{_to_million(parameters):.6g}M",
        "trainable_parameters": _to_million(trainable),
        "trainable_parameters_raw": trainable,
        "non_trainable_parameters_raw": parameters - trainable,
        "flops": _to_million(flops),
        "flops_raw": flops,
        "flops_readable": f"{_to_million(flops):.6g}M",
        "flops_estimated": True,
        "flops_core_complete": True,
        "flops_complete": complete,
        "flops_partial_raw": partial,
        "flops_unsupported_ops": unsupported,
        "flops_by_operator": by_operator,
        "flops_error": error,
        "complexity_unit": "M",
        "complexity_version": PROFILE_VERSION,
        "flops_note": "estimated real-arithmetic MFLOPs, batch_size=1, full forward; real MAC=2; complex MAC=8; scalar/special function=1; FFT=5*N*log2(N), real/Hermitian FFT half; copies/indexing/comparisons excluded; unsupported operations disclosed",
    }


# efficiency.py
import torch

def synchronize(device):
    if torch.device(device).type=='cuda':torch.cuda.synchronize(device)

def active_parameters(model):
    modules=list(model.capacity_modules())
    if model.exogenous_enabled:
        modules.extend((model.ex_embedding,model.exogenous_enhancement))
    # Count frozen inference parameters too; deduplicate shared weights.
    return sum(p.numel() for p in {id(p):p for m in modules if m is not None for p in m.parameters()}.values())

def complexity(model,example):
    return profile_model_complexity(model,[(example,None)],torch)

def flop_estimate(model,example):
    return complexity(model,example)['flops_raw']

def benchmark(model,example):
    result=complexity(model,example)
    return dict(params_m=active_parameters(model)/1e6,flops_m=result['flops'],
        device=str(example.device),flops_batch_size=1,
        flops_method=result['flops_note'],flops_version=result['complexity_version'],
        flops_estimated=True,flops_complete=result['flops_complete'],
        flops_core_complete=result['flops_core_complete'],
        flops_raw=result['flops_raw'],flops_by_operator=result['flops_by_operator'],
        flops_unsupported_ops=result['flops_unsupported_ops'],
        flops_excludes=['data movement','indexing','comparisons','integer arithmetic'],
        timing_scope='test set synchronized forward total; excludes data transfer and file export')
