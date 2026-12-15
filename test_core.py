import pytest
import torch

import kernelcraft as k


@pytest.mark.parametrize("n", [1, 7, 33])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_outputs(n, dtype):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    assert all(r["passed"] for r in k.validate("cpu", dtype, n, True).values())


def test_backward():
    x = torch.randn(4, 4, dtype=torch.double, requires_grad=True)
    for op in k.OPS[:-1]:
        gradients = [
            torch.autograd.grad(k.execute(op, x, x, n).sum(), x)[0]
            for n in [False, True]
        ]
        torch.testing.assert_close(*gradients)


def test_large_logits():
    x = torch.tensor([[1e4, -1e4]])
    assert torch.equal(k.execute("softmax", x, x), torch.tensor([[1.0, 0.0]]))
