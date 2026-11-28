import pytest
import torch
import torch.nn.functional as F


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA GPU.")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("with_bias", [False, True], ids=["no_bias", "bias"])
def test_packed_int4_matches_dense(dtype, with_bias):
    from cautious_chainsaw.matmul import int4_matmul
    from cautious_chainsaw.packing import pack_int4
    from cautious_chainsaw.quantization import quantize_int4

    if dtype == torch.bfloat16 and torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("Requires native BF16.")

    m, n, k = 19, 33, 160
    generator = torch.Generator(device="cuda").manual_seed(17)
    w = torch.randint(-7, 8, (n, k), device="cuda", generator=generator).half()
    w[:, ::128] = 7
    w[:, :128] *= 0.125
    w[:, 128:] *= 0.25
    x = torch.randint(-2, 3, (m, k), device="cuda", generator=generator).to(dtype)
    bias = torch.arange(n, device="cuda", dtype=dtype) if with_bias else None

    q, scales, original_k, padded_k = quantize_int4(w)
    packed = pack_int4(q)
    actual = int4_matmul(x, packed, scales, original_k, padded_k, bias=bias)
    expected = F.linear(x.float(), w.float(), bias.float() if with_bias else None).to(dtype)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
