"""Compare FA4 to SDPA and profile a compiled 150M training update on GB200."""

from contextlib import contextmanager
from functools import partial
from time import perf_counter

import torch
import torch.nn.functional as F
from torch.autograd import DeviceType
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.profiler import ProfilerActivity, profile
from flash_attn.cute import flash_attn_func

from scripts.train_dclm_150m import (
    GLOBAL_BATCH, MODEL, OPTIMIZER, SCHEDULE, SEED, SEQ_LEN, TOTAL_STEPS, WORLD_SIZE,
    build_model, build_optimizer,
)
from upwash.config import RunConfig, TrainingConfig
from upwash.train import RunHooks, train


def verify_attention():
    torch.manual_seed(SEED)
    cases = [(2, 128, heads, MODEL.head_dim) for heads in (12, 3, 3)]
    inputs = [torch.randn(shape, device="cuda", dtype=torch.bfloat16) for shape in cases]
    fast = [tensor.detach().requires_grad_() for tensor in inputs]
    reference = [tensor.float().transpose(1, 2).contiguous().requires_grad_() for tensor in inputs]
    fast_out, _ = flash_attn_func(*fast, causal=True)
    with sdpa_kernel(SDPBackend.MATH):
        ref_out = F.scaled_dot_product_attention(*reference, is_causal=True, enable_gqa=True)
    grad = torch.randn_like(fast_out)
    for actual, expected in zip(
        torch.autograd.grad(fast_out, fast, grad),
        torch.autograd.grad(ref_out, reference, grad.float().transpose(1, 2)),
        strict=True,
    ):
        torch.testing.assert_close(actual.float(), expected.transpose(1, 2), atol=0.025, rtol=0.02)
    torch.testing.assert_close(fast_out.float(), ref_out.transpose(1, 2), atol=0.012, rtol=0.02)
    print("FA4 BF16 forward and gradients agree with FP32 SDPA", flush=True)


def benchmark():
    batch_size = GLOBAL_BATCH // WORLD_SIZE
    steps = 20
    prof = profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        schedule=torch.profiler.schedule(wait=2, warmup=1, active=1, repeat=1),
    )
    started = None

    @contextmanager
    def batches(runtime):
        tokens = torch.randint(MODEL.vocab_size, (batch_size, SEQ_LEN + 1), device=runtime.device)
        batch = (tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous())
        yield (batch for _ in range(steps))

    def after_step(progress):
        nonlocal started
        prof.step()
        if progress.step == 5:
            torch.cuda.synchronize()
            started = perf_counter()

    config = RunConfig(
        model=MODEL, train_data=None,
        training=TrainingConfig(OPTIMIZER, logging_steps=100, precision="bf16", max_grad_norm=1.0),
        schedule=SCHEDULE, batch_size=batch_size, device="cuda", seed=SEED,
        compile_scope="objective", attention_implementation="flash_attention_4",
    )
    with prof:
        result = train(config, hooks=RunHooks(
            batches=batches, build_model=build_model,
            build_optimizer=partial(build_optimizer, model_config=MODEL),
            after_step=after_step, schedule_steps=TOTAL_STEPS,
        ))
        torch.cuda.synchronize()
        elapsed = perf_counter() - started
    assert result.state.global_step == steps
    kernels = {event.name for event in prof.events() if event.device_type == DeviceType.CUDA}
    forward = sorted(name for name in kernels if "flashattentionforwardsm100" in name.lower())
    backward = sorted(name for name in kernels if "flashattentionbackwardsm100" in name.lower())
    if not forward or not backward:
        raise RuntimeError(f"Expected FA4 forward and backward CUDA kernels: {sorted(kernels)}")
    print(f"FA4 CUDA forward={forward[0]} backward={backward[0]}")
    print(f"BENCH batch={batch_size} seq={SEQ_LEN} tokens/s={(steps - 5) * batch_size * SEQ_LEN / elapsed:.0f}")


if __name__ == "__main__":
    verify_attention()
    benchmark()
