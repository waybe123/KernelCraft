# KernelCraft

Measure eager tensor expressions, native PyTorch operators and AOT graph capture with CPU NumPy references.

## Install

Tested locally on Windows 11 and Python 3.12.9.

```sh
python -m pip install https://github.com/waybe123/KernelCraft/releases/download/v1.0.0/kernelcraft-1.0.0-py3-none-any.whl
kernelcraft --help
kernelcraft benchmark
```

## Usage

```python
import torch
from kernelcraft import execute, tune
x = torch.randn(127,127)
print(execute("rms", x, x, native=True))
print(tune(x,x,"silu"))
```

Try `kernelcraft inspect`, `kernelcraft validate --size 63`, `kernelcraft profile --op layer`, `kernelcraft autotune --op silu` or `kernelcraft compare --device cuda --op linear_relu`.

## Measurements

Seed 42, two CPU threads, 63×63 transposed and 256×256 contiguous inputs, FP32, FP16 and BF16. All 132 native cases satisfied their dtype-specific output tolerances. Eleven pytest cases include small shapes and backward comparisons. Results for FP32 linear + bias + ReLU at size 256 follow.

| Device | Unfused median µs | Native addmm activation µs |
|---|---:|---:|
| CPU | 246.30 | 227.25 |
| CUDA | 45.30 | 51.95 |

Native fusion was slower here on CUDA. The torch.compile aot_eager path measured initial capture plus invocation at 3883 ms CPU and 43 ms CUDA for SiLU(x+y), with zero observed output difference. The CPU run initialized the compiler first. Wall-clock timings include dispatch and synchronization. Do not infer universal acceleration.

Triton was unavailable on the tested Windows setup. No custom GPU kernels were executed. Native operations can share implementations with eager baselines. The private PyTorch activation primitive may vary by version.

[API reference](docs/API.md) · [Runnable example](examples/demo.py) · [Benchmark report](results/report.json)

Run pytest and Ruff in a source checkout with development tools installed. MIT code. Dependencies retain their upstream licenses.

