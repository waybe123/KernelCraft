"""Reference and native tensor operation comparisons."""

import importlib.util
import platform
import time

import numpy as np
import torch
from scipy.special import erf, expit, softmax
from torch.nn import functional as F

OPS = [
    "add",
    "mul",
    "gelu",
    "silu",
    "softmax",
    "layer",
    "rms",
    "matmul",
    "bias_gelu",
    "sum",
    "linear_relu",
]


def capabilities():
    return dict(
        platform=platform.system(),
        torch=str(torch.__version__),
        cuda=torch.cuda.is_available(),
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        triton_installed=importlib.util.find_spec("triton") is not None,
        triton_backend="unsupported",
        compile=hasattr(torch, "compile"),
        native_activation=hasattr(torch, "_addmm_activation"),
    )


def reference(op, x, y):
    x, y = [np.asarray(a, dtype=np.float64) for a in (x, y)]

    def gelu(z):
        return 0.5 * z * (1 + erf(z / np.sqrt(2)))

    return {
        "add": lambda: x + y,
        "mul": lambda: x * y,
        "gelu": lambda: gelu(x),
        "silu": lambda: x * expit(x),
        "softmax": lambda: softmax(x, axis=-1),
        "layer": lambda: (
            (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)
        ),
        "rms": lambda: x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5),
        "matmul": lambda: x @ y,
        "bias_gelu": lambda: gelu(x + y[0]),
        "sum": lambda: x.sum(-1),
        "linear_relu": lambda: np.maximum(x @ y + y[0], 0),
    }[op]()


def execute(op: str, x: torch.Tensor, y: torch.Tensor, native=False):
    if op == "add":
        return x + y
    if op == "mul":
        return x * y
    if op == "matmul":
        return torch.mm(x, y) if native else x @ y
    if op == "sum":
        return x.sum(-1)
    if op == "gelu" or op == "bias_gelu":
        z = x if op == "gelu" else x + y[0]
        return F.gelu(z) if native else 0.5 * z * (1 + torch.erf(z / 2**0.5))
    if op == "silu":
        return F.silu(x) if native else x * x.sigmoid()
    if op == "softmax":
        if native:
            return x.softmax(-1)
        z = (x - x.amax(-1, keepdim=True)).exp()
        return z / z.sum(-1, keepdim=True)
    if op == "layer":
        if native:
            return F.layer_norm(x, (x.size(-1),))
        return (x - x.mean(-1, keepdim=True)) * torch.rsqrt(
            x.var(-1, unbiased=False, keepdim=True) + 1e-5
        )
    if op == "rms":
        return (
            F.rms_norm(x, (x.size(-1),), eps=1e-5)
            if native
            else x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)
        )
    if op == "linear_relu":
        if native and hasattr(torch, "_addmm_activation"):
            return torch._addmm_activation(y[0].contiguous(), x, y)
        return (x @ y + y[0]).relu()
    raise ValueError(op)


def sync(x):
    if x.is_cuda:
        torch.cuda.synchronize(x.device)


def measure(fn, x, y, reps=30):
    for _ in range(5):
        fn(x, y)
    sync(x)
    times = []
    for _ in range(reps):
        start = time.perf_counter_ns()
        z = fn(x, y)
        sync(x)
        times.append((time.perf_counter_ns() - start) / 1000)
    med = float(np.median(times))
    return dict(
        median_us=med,
        p95_us=float(np.percentile(times, 95)),
        output_melements_s=z.numel() / med,
    )


def tune(x, y, op="silu", blocks=(16, 32, 64, 128)):
    if (
        not 1 <= len(blocks) <= 12
        or min(blocks) < 1
        or op not in ("gelu", "silu", "softmax", "layer", "rms", "sum")
    ):
        raise ValueError()
    scores = {}
    for b in blocks:

        def run(a, c, b=b):
            return torch.cat([execute(op, z, c, True) for z in a.split(b)])

        scores[b] = measure(run, x, y, 10)["median_us"]
    return dict(median_us=scores, best=min(scores, key=scores.get))


def validate(device="cpu", dtype=torch.float32, n=31, transpose=False):
    if not 1 <= n <= 2048:
        raise ValueError()
    x, y = torch.randn(2, n, n, device=device, dtype=dtype)
    if transpose:
        x = x.T
    result = {}
    for op in OPS:
        gold = reference(op, x.double().cpu().numpy(), y.double().cpu().numpy())
        z = execute(op, x, y, True).double().cpu().numpy()
        tol = {torch.float32: 1e-4, torch.float16: 0.02, torch.bfloat16: 0.15}.get(
            dtype, 1e-7
        )
        result[op] = dict(
            max_error=float(np.max(np.abs(z - gold))),
            passed=bool(np.allclose(z, gold, atol=tol, rtol=tol)),
        )
    return result
