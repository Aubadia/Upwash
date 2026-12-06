"""DistributedMuon (task 038): torch.optim.Muon's update with Newton-Schulz split across ranks.

Reference: torch.optim.Muon from torch 2.15.0+cu132 (pinned by uv.lock), run in these tests.
Compared behavior: 2-D parameters, Nesterov momentum, the `match_rms_adamw` and `original` LR adjustments and
decoupled weight decay over three steps. Precondition of DistributedMuon: every rank holds the
same gradients when `step()` runs (DDP has already all-reduced them), so the tests give each
rank identical gradients.

Tolerance, measured 2026-12-06 with a scratch probe (CPU, these shapes, three steps):
- momentum buffers never pass through Newton-Schulz and match torch exactly;
- a batched Newton-Schulz written with `torch.baddbmm` (the batched form of torch's `addmm`)
  matches per-matrix torch bitwise;
- writing the polynomial as `b * G + c * G @ G` instead moves the parameter update by 2.7%
  relative L2 (bf16 rounding amplified by the quintic iteration);
- real bugs move it far more: 32% (no Nesterov), 35% (no weight decay), 60% (`"original"`
  instead of `"match_rms_adamw"`).
UPDATE_RTOL 10% per parameter accepts bf16-level differences and rejects those bugs.
Replicas on different ranks must be bit-identical.
"""
import multiprocessing
import os
import socket

import pytest
import torch

WORLD_SIZE = 2
UPDATE_RTOL = 0.10
SETTINGS = {"lr": 0.02, "weight_decay": 0.05, "momentum": 0.95}
# Upwash uses "match_rms_adamw", which scales by max(rows, cols); "original" scales by
# sqrt(max(1, rows / cols)), so it also checks that a transposed matrix keeps its own shape's scale.
ADJUST_LR_FNS = ["match_rms_adamw", "original"]
# Over two ranks: the wide (8, 12) and tall (12, 8) matrices share one orientation, giving three
# matrices (not a multiple of the world size); (6, 6) and (4, 10) are alone in their shape.
SHAPES = [(8, 12), (12, 8), (8, 12), (6, 6), (4, 10)]
STEPS = 3


def make_problem(seed=0):
    generator = torch.Generator().manual_seed(seed)
    initial = [torch.randn(shape, generator=generator) for shape in SHAPES]
    grads = [[torch.randn(shape, generator=generator) for shape in SHAPES] for _ in range(STEPS)]
    return initial, grads


def run_optimizer(optimizer_class, initial, grads, **settings):
    parameters = [torch.nn.Parameter(value.clone()) for value in initial]
    optimizer = optimizer_class(parameters, **settings)
    for step_grads in grads:
        for parameter, grad in zip(parameters, step_grads):
            parameter.grad = grad.clone()
        optimizer.step()
    return [p.detach().clone() for p in parameters], optimizer.state_dict()


def assert_matches_reference(parameters, state, initial, grads, settings):
    expected, expected_state = run_optimizer(torch.optim.Muon, initial, grads, **settings)
    assert state["param_groups"] == expected_state["param_groups"]
    for index, shape in enumerate(SHAPES):
        torch.testing.assert_close(
            state["state"][index]["momentum_buffer"], expected_state["state"][index]["momentum_buffer"],
            rtol=0, atol=0, msg=lambda message: f"momentum of parameter {index} {shape}\n{message}",
        )
        update_error = (parameters[index] - expected[index]).norm()
        update = (expected[index] - initial[index]).norm()
        assert update > 0, f"parameter {index} {shape} did not move in the reference"
        assert update_error <= UPDATE_RTOL * update, (
            f"parameter {index} {shape}: update error {update_error / update:.2%} exceeds {UPDATE_RTOL:.0%}"
        )


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_rank(rank, port, settings, queue):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    import torch.distributed as dist

    try:
        torch.set_num_threads(1)
        dist.init_process_group("gloo", rank=rank, world_size=WORLD_SIZE)
        from upwash.components.optimizers.distributed_muon import DistributedMuon

        initial, grads = make_problem()
        parameters, state = run_optimizer(DistributedMuon, initial, grads, **settings)
        dist.destroy_process_group()
        # numpy copies: shared-memory tensors do not survive the child's exit.
        momentum = {index: entry["momentum_buffer"].numpy().copy() for index, entry in state["state"].items()}
        queue.put((rank, [p.numpy().copy() for p in parameters], (state["param_groups"], momentum)))
    except BaseException as error:  # report instead of hanging the parent
        queue.put((rank, repr(error), None))
        queue.close()
        queue.join_thread()
        raise


def test_defaults_match_torch_muon():
    from upwash.components.optimizers.distributed_muon import DistributedMuon

    parameter = torch.nn.Parameter(torch.zeros(4, 6))
    assert DistributedMuon([parameter]).defaults == torch.optim.Muon([parameter]).defaults


@pytest.mark.parametrize("adjust_lr_fn", ADJUST_LR_FNS)
def test_without_a_process_group_it_matches_torch_muon(adjust_lr_fn):
    import torch.distributed as dist
    from upwash.components.optimizers.distributed_muon import DistributedMuon

    assert not dist.is_initialized()
    torch.set_num_threads(1)
    settings = {**SETTINGS, "adjust_lr_fn": adjust_lr_fn}
    initial, grads = make_problem()
    parameters, state = run_optimizer(DistributedMuon, initial, grads, **settings)
    assert_matches_reference(parameters, state, initial, grads, settings)


@pytest.mark.parametrize("adjust_lr_fn", ADJUST_LR_FNS)
def test_two_ranks_match_torch_muon_and_stay_bit_identical(adjust_lr_fn):
    settings = {**SETTINGS, "adjust_lr_fn": adjust_lr_fn}
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    port = free_port()
    processes = [context.Process(target=run_rank, args=(rank, port, settings, queue)) for rank in range(WORLD_SIZE)]
    for process in processes:
        process.start()
    results = {}
    for _ in range(WORLD_SIZE):
        rank, parameters, state = queue.get(timeout=120)
        assert isinstance(parameters, list), f"rank {rank} failed: {parameters}"
        param_groups, momentum = state
        results[rank] = (
            [torch.from_numpy(value) for value in parameters],
            {"param_groups": param_groups,
             "state": {index: {"momentum_buffer": torch.from_numpy(value)} for index, value in momentum.items()}},
        )
    for process in processes:
        process.join(timeout=60)

    for index, shape in enumerate(SHAPES):
        torch.testing.assert_close(results[0][0][index], results[1][0][index], rtol=0, atol=0,
                                   msg=lambda message: f"replicas differ at parameter {index} {shape}\n{message}")
    torch.set_num_threads(1)
    initial, grads = make_problem()
    for rank, (parameters, state) in results.items():
        assert_matches_reference(parameters, state, initial, grads, settings)
    assert all(process.exitcode == 0 for process in processes)


def test_rejects_parameters_that_are_not_matrices():
    from upwash.components.optimizers.distributed_muon import DistributedMuon

    with pytest.raises(ValueError):
        DistributedMuon([torch.nn.Parameter(torch.zeros(4))])
