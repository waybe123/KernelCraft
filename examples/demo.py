import torch

from kernelcraft import tune

x = torch.rand(128, 128)
print(tune(x, x))
