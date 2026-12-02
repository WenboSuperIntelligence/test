# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tail-handling coverage for the fused SiLU-and-multiply kernel.

``tests/kernels/core/test_activation.py`` exercises ``SiluAndMul`` with
``intermediate_size`` values of 512 and 13824 -- both comfortably aligned to
the widest vector width used by the CUDA kernels (16 bytes, i.e. 8 fp16
lanes).  Sizes that are *not* a multiple of the vector width take a different
code path: the kernel peels the leftover elements off in a scalar tail loop.

That tail loop is where off-by-one errors, wrong lane offsets and missing
bounds checks hide, and it is invisible to the existing aligned-only sweep.
This file therefore drives deliberately awkward intermediate sizes -- every
remainder class around each power-of-two boundary (2^n - 1, 2^n, 2^n + 1) --
and compares the fused kernel against the native PyTorch reference.
"""

import pytest
import torch

from tests.kernels.allclose_default import get_default_atol, get_default_rtol
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

# Powers-of-two boundaries: each triple (2^n - 1, 2^n, 2^n + 1) leaves a
# different remainder modulo 2, 4, 8 and 16 elements per thread, so every
# scalar-tail branch is hit at least once.
INTERMEDIATE_SIZES = [
    1,
    2,
    3,
    7,
    8,
    9,
    15,
    16,
    17,
    31,
    33,
    63,
    65,
    127,
    129,
    255,
    257,
    511,
    513,
    1023,
    1025,
    2047,
    4097,
]

NUM_TOKENS = [1, 2, 5, 17, 64, 129]
DTYPES = [torch.float16, torch.bfloat16, torch.float32]
SEEDS = [0]
CUDA_DEVICES = ["cuda:0"] if current_platform.is_cuda() else []


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("d", INTERMEDIATE_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_silu_and_mul_non_aligned_tail(
    num_tokens: int,
    d: int,
    dtype: torch.dtype,
    seed: int,
    device: str,
) -> None:
    """Fused kernel matches the native reference for non-vector-aligned sizes.

    ``d`` is the *output* intermediate size, so the input carries ``2 * d``
    elements per row; ``2 * d`` is what the kernel actually iterates over, and
    an odd ``d`` produces an odd input length, which is the worst case for
    lane-wise vectorisation.
    """
    set_random_seed(seed)
    x = torch.randn(num_tokens, 2 * d, dtype=dtype, device=device)

    layer = SiluAndMul(compile_native=False)
    out = layer(x)
    ref = layer.forward_native(x)

    assert out.shape == (num_tokens, d), (
        f"unexpected output shape for d={d}: {tuple(out.shape)}"
    )

    torch.testing.assert_close(
        out,
        ref,
        atol=get_default_atol(out),
        rtol=get_default_rtol(out),
        msg=lambda m: f"num_tokens={num_tokens}, d={d}, dtype={dtype}\n{m}",
    )


@pytest.mark.parametrize("shape_prefix", [(1,), (3, 5), (2, 7, 3)])
@pytest.mark.parametrize("d", [1, 17, 129, 1023])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@torch.inference_mode()
def test_silu_and_mul_leading_dims(
    shape_prefix: tuple[int, ...],
    d: int,
    dtype: torch.dtype,
    device: str,
) -> None:
    """Only the trailing dimension is contracted, leading dims pass through.

    The kernel flattens the leading dimensions into the token count, so a
    mistake there shows up as a scrambled or truncated output rather than a
    numeric mismatch.
    """
    x = torch.randn(*shape_prefix, 2 * d, dtype=dtype, device=device)

    layer = SiluAndMul(compile_native=False)
    out = layer(x)
    ref = layer.forward_native(x)

    assert out.shape == (*shape_prefix, d), (
        f"unexpected output shape for prefix={shape_prefix}, d={d}: "
        f"{tuple(out.shape)}"
    )

    torch.testing.assert_close(
        out,
        ref,
        atol=get_default_atol(out),
        rtol=get_default_rtol(out),
        msg=lambda m: f"prefix={shape_prefix}, d={d}, dtype={dtype}\n{m}",
    )
