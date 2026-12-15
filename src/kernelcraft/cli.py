import argparse
import json
import time
from pathlib import Path

import psutil
import torch

from . import OPS, capabilities, execute, measure, sync, tune, validate


def benchmark():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    report = {"capabilities": capabilities(), "runs": []}
    for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for dtype in [torch.float32, torch.float16] + (
            [torch.bfloat16]
            if device == "cpu" or torch.cuda.is_bf16_supported()
            else []
        ):
            for n in [63, 256]:
                x, y = torch.randn(2, n, n, device=device, dtype=dtype)
                if n == 63:
                    x = x.T
                check = validate(device, dtype, n, n == 63)
                for op in OPS:

                    def eager(x, y, op=op):
                        return execute(op, x, y)

                    def native(x, y, op=op):
                        return execute(op, x, y, True)

                    a = measure(eager, x, y)
                    b = measure(native, x, y)
                    inputs = x.numel() + (
                        y.numel()
                        if op in ("add", "mul", "matmul", "linear_relu")
                        else n
                        if op == "bias_gelu"
                        else 0
                    )
                    bandwidth = (
                        (inputs + native(x, y).numel())
                        * x.element_size()
                        / b["median_us"]
                        / 1000
                    )
                    report["runs"].append(
                        dict(
                            device=device,
                            dtype=str(dtype),
                            n=n,
                            contiguous=x.is_contiguous(),
                            stride=x.stride(),
                            operation=op,
                            eager=a,
                            native=b,
                            speedup=a["median_us"] / b["median_us"],
                            effective_GB_s=bandwidth,
                            **check[op],
                        )
                    )
        x, y = torch.randn(2, 256, 256, device=device)
        report[device + "_tuning"] = tune(x, y)

        def activation(x, y):
            return torch.nn.functional.silu(x + y)

        start = time.perf_counter()
        try:
            compiled = torch.compile(activation, backend="aot_eager", fullgraph=True)
            z = compiled(x, y)
            sync(x)
            report[device + "_compiled"] = dict(
                first_call_ms=1000 * (time.perf_counter() - start),
                max_error=(z - activation(x, y)).abs().max().item(),
                **measure(compiled, x, y),
            )
        except RuntimeError as err:
            report[device + "_compiled"] = dict(unsupported=type(err).__name__)
    report.update(
        peak_ram=getattr(psutil.Process().memory_info(), "peak_wset", None),
        peak_cuda=torch.cuda.max_memory_allocated()
        if torch.cuda.is_available()
        else None,
    )
    Path("results").mkdir(exist_ok=True)
    Path("results/report.json").write_text(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "action", choices="inspect validate benchmark autotune compare profile".split()
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--size", type=int, default=127)
    p.add_argument("--op", choices=OPS, default="silu")
    a = p.parse_args()
    if a.action == "inspect":
        print(capabilities())
    elif a.action == "benchmark":
        benchmark()
    elif a.action == "validate":
        print(validate(a.device, n=a.size, transpose=True))
    else:
        if not 1 <= a.size <= 2048:
            p.error("Expected 1–2048")
        x, y = torch.randn(2, a.size, a.size, device=a.device)
        if a.action == "autotune":
            print(tune(x, y, a.op))
        else:
            for native in [False, True]:

                def fn(x, y, native=native):
                    return execute(a.op, x, y, native)

                print(native, measure(fn, x, y))
            if a.action == "profile":
                print(x.stride(), x.numel() * x.element_size())


if __name__ == "__main__":
    main()
