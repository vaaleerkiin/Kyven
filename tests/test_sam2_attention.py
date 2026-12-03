"""Regression checks for attention dispatch in the managed Windows SAM 2 wheel."""
import sys
import warnings

import pytest


@pytest.fixture
def transformer():
    if sys.platform != "win32":
        pytest.skip("The managed SAM 2 wheel targets Windows")
    pytest.importorskip("sam2", reason="Optional SAM 2 runtime is not installed")
    from sam2.modeling.sam import transformer

    return transformer


@pytest.mark.parametrize("rotary", [False, True], ids=["mask-decoder", "video-memory"])
def test_attention_respects_caller_settings_and_propagates_first_failure(transformer, monkeypatch, rotary):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    layer = (transformer.RoPEAttention(256, 1, feat_sizes=(2, 2)) if rotary
             else transformer.Attention(256, 8)).eval()
    query = torch.ones(1, 4, 256)
    calls = []

    def fail(q, k, v, dropout_p):
        cuda = torch.backends.cuda
        calls.append((cuda.flash_sdp_enabled(), cuda.mem_efficient_sdp_enabled(),
                      cuda.cudnn_sdp_enabled(), cuda.math_sdp_enabled()))
        raise RuntimeError("sentinel attention error")

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", fail)
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH), warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with pytest.raises(RuntimeError, match="sentinel attention error"):
            layer(query, query, query)
    assert calls == [(False, False, False, True)]


def test_tracking_memory_uses_fused_cuda_and_matches_reference(transformer):
    import torch
    from torch.backends.cuda import SDPAParams, can_use_efficient_attention
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if not torch.cuda.is_available():
        pytest.skip("CUDA hardware unavailable")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    query = torch.linspace(-1, 1, 16 * 256, device="cuda", dtype=dtype).reshape(1, 16, 256)
    # Two frames of spatial keys plus four unrotated object-pointer tokens.
    memory = torch.cat((query, query.flip((1,)), query[:, :4]), dim=1)
    q, k = query.unsqueeze(1), memory.unsqueeze(1)
    if not can_use_efficient_attention(SDPAParams(q, k, k, None, 0.0, False, False)):
        pytest.skip("This GPU has no efficient SDPA kernel for 256-wide heads")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(17)
        layer = transformer.RoPEAttention(256, 1, rope_k_repeat=True, feat_sizes=(4, 4))
    layer.to(device="cuda", dtype=dtype).eval()
    with torch.inference_mode(), warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with sdpa_kernel(SDPBackend.MATH):
            reference = layer(query, memory, memory, num_k_exclude_rope=4)
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            actual = layer(query, memory, memory, num_k_exclude_rope=4)
    torch.testing.assert_close(actual.float(), reference.float(), rtol=0.02, atol=0.005)
