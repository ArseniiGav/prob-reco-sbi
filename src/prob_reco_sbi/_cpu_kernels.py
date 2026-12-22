"""The first use of the CPU math kernels of a process, made safe before any computation of the package."""

from __future__ import annotations

import torch


def warm_up_cpu_kernels() -> None:
    """Run the vectorized CPU math kernels once, single-threaded.

    In a fresh process, the first multi-threaded evaluation of the float32 kernels (``sqrt``, ``sin``, ``tanh``, ...)
    can compute one thread's block of elements with a different code path than the other blocks (the one-time
    initialization of the vector math library races between the threads; seen with the MKL-backed CPU builds of
    PyTorch). The block then has relative errors of about 2e-4. In the simulation that flips the fates of a few photons
    at the sensor edges, and every later chunk gets other random numbers. In the coordinates of a posterior model it
    puts a vertex near the wall outside the disc, and one ``nan`` spoils the standardization of all training pairs.

    One small single-threaded call of each kernel beforehand initializes the library without a race. The package does
    it once, when it is imported.
    """
    x = torch.linspace(0.1, 0.9, 8)
    for fn in (torch.sin, torch.cos, torch.sqrt, torch.log, torch.asin, torch.exp, torch.tanh, torch.atanh):
        fn(x)
    torch.atan2(x, x)
    torch.hypot(x, x)
