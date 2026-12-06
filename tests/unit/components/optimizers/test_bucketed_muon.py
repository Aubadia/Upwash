"""bucketed_newton_schulz and BucketedExpertMuon (Lab 8 experiment, roadmap 038).

References, run in these tests (torch 2.15.0+cu132):
- bucketed_newton_schulz: torch.optim._muon._zeropower_via_newtonschulz applied to each matrix
  (each slice of a stacked 3-D tensor).
- BucketedExpertMuon: ExpertMuon from experiments/Hoops-and-Loops (b7293a7), the optimizer the
  Lab 8 MobileMoE-S campaign trained its [expert, in, out] weights with.
Precondition of both: every rank holds the same inputs (gradients after the DDP all-reduce).

Tolerance, measured 2026-12-07 on CPU with a scratch implementation (Slurm 981088):
- a Newton-Schulz output batched through torch.vmap differs from the per-matrix call by 3.3-4.3%
  relative L2 (bf16 rounding on a different kernel path); a wrong slice, a wrong order or a
  missing gather replaces the matrix and is off by about 100%;
- after three steps, BucketedExpertMuon's parameter updates differ from ExpertMuon's by at most
  1.4%; momentum buffers match exactly, including ExpertMuon's transposed strides.
RTOL is 10% relative L2 per tensor. Replicas on different ranks must be bit-identical.
"""
import multiprocessing
import os
import socket

import pytest
import torch
from torch.optim._muon import DEFAULT_A, DEFAULT_B, DEFAULT_C, DEFAULT_NS_STEPS, EPS

WORLD_SIZE = 2
RTOL = 0.10
NS = ((DEFAULT_A, DEFAULT_B, DEFAULT_C), DEFAULT_NS_STEPS, EPS)
# Over two ranks: (8, 12) appears twice (one matrix per rank); (12, 8) and (6, 6) are alone, so
# rank 1 holds only padding in their buckets; the 3-D tensors give 3 tall and 3 wide slices
# (not a multiple of the world size).
MATRIX_SHAPES = [(8, 12), (12, 8), (6, 6), (3, 5, 7), (3, 7, 5), (8, 12)]
# Stacked [expert, in, out] weights with 3 experts (not a multiple of the world size). Their
# transposed directions are (10, 6) for two tensors and (6, 10) for one; "original" scales the
# lr by sqrt(max(1, rows / cols)), so using the untransposed shape changes the update by 29%.
EXPERT_SHAPES = [(3, 6, 10), (3, 10, 6), (3, 6, 10)]
EXPERT_SETTINGS = {"lr": 0.02, "momentum": 0.9, "weight_decay": 0.05}
STEPS = 3


def relative_error(actual, expected):
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


def make_matrices(seed=0):
    generator = torch.Generator().manual_seed(seed)
    return [torch.randn(shape, generator=generator) for shape in MATRIX_SHAPES]


def per_matrix_newton_schulz(matrix):
    from torch.optim._muon import _zeropower_via_newtonschulz

    if matrix.ndim == 2:
        return _zeropower_via_newtonschulz(matrix, *NS)
    return torch.stack([_zeropower_via_newtonschulz(slice_, *NS) for slice_ in matrix])


def assert_matches_per_matrix(outputs, matrices):
    assert len(outputs) == len(matrices)
    for index, (output, matrix) in enumerate(zip(outputs, matrices)):
        expected = per_matrix_newton_schulz(matrix)
        assert output.shape == expected.shape, f"tensor {index}"
        assert output.dtype == expected.dtype, f"tensor {index}"
        error = relative_error(output, expected)
        assert error <= RTOL, f"tensor {index} {tuple(matrix.shape)}: error {error:.2%} exceeds {RTOL:.0%}"


def make_expert_problem(seed=0):
    generator = torch.Generator().manual_seed(seed)
    initial = [torch.randn(shape, generator=generator) for shape in EXPERT_SHAPES]
    grads = [[torch.randn(shape, generator=generator) for shape in EXPERT_SHAPES] for _ in range(STEPS)]
    return initial, grads


def run_optimizer(optimizer_class, initial, grads, state=None):
    parameters = [torch.nn.Parameter(value.clone()) for value in initial]
    optimizer = optimizer_class(parameters, **EXPERT_SETTINGS)
    if state is not None:
        optimizer.load_state_dict(state)
    for step_grads in grads:
        for parameter, grad in zip(parameters, step_grads):
            parameter.grad = grad.clone()
        optimizer.step()
    return [p.detach().clone() for p in parameters], optimizer.state_dict()


def assert_matches_expert_muon(parameters, state, initial, grads):
    from upwash.components.optimizers.expert_muon import ExpertMuon

    expected, expected_state = run_optimizer(ExpertMuon, initial, grads)
    assert state["param_groups"] == expected_state["param_groups"]
    for index, shape in enumerate(EXPERT_SHAPES):
        torch.testing.assert_close(
            state["state"][index]["momentum_buffer"], expected_state["state"][index]["momentum_buffer"],
            rtol=0, atol=0, msg=lambda message: f"momentum of weight {index} {shape}\n{message}",
        )
        update_error = (parameters[index] - expected[index]).norm()
        update = (expected[index] - initial[index]).norm()
        assert update > 0, f"weight {index} {shape} did not move in the reference"
        assert update_error <= RTOL * update, (
            f"weight {index} {shape}: update error {update_error / update:.2%} exceeds {RTOL:.0%}"
        )


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_rank(rank, port, task, queue):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    import torch.distributed as dist

    try:
        torch.set_num_threads(1)
        dist.init_process_group("gloo", rank=rank, world_size=WORLD_SIZE)
        if task == "newton_schulz":
            from upwash.components.optimizers.bucketed_muon import bucketed_newton_schulz

            outputs = bucketed_newton_schulz(make_matrices(), *NS)
            result = [output.float().numpy().copy() for output in outputs]
        else:
            from upwash.components.optimizers.bucketed_muon import BucketedExpertMuon

            initial, grads = make_expert_problem()
            parameters, state = run_optimizer(BucketedExpertMuon, initial, grads)
            # numpy copies: shared-memory tensors do not survive the child's exit.
            momentum = {index: entry["momentum_buffer"].numpy().copy() for index, entry in state["state"].items()}
            result = ([p.numpy().copy() for p in parameters], state["param_groups"], momentum)
        dist.destroy_process_group()
        queue.put((rank, result))
    except BaseException as error:  # report instead of hanging the parent
        queue.put((rank, repr(error)))
        queue.close()
        queue.join_thread()
        raise


def run_ranks(task):
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    port = free_port()
    processes = [context.Process(target=run_rank, args=(rank, port, task, queue)) for rank in range(WORLD_SIZE)]
    for process in processes:
        process.start()
    results = {}
    for _ in range(WORLD_SIZE):
        rank, result = queue.get(timeout=120)
        assert not isinstance(result, str), f"rank {rank} failed: {result}"
        results[rank] = result
    for process in processes:
        process.join(timeout=60)
    assert all(process.exitcode == 0 for process in processes)
    return results


def test_without_a_process_group_it_matches_per_matrix_newton_schulz():
    import torch.distributed as dist
    from upwash.components.optimizers.bucketed_muon import bucketed_newton_schulz

    assert not dist.is_initialized()
    torch.set_num_threads(1)
    matrices = make_matrices()
    assert_matches_per_matrix(bucketed_newton_schulz(matrices, *NS), matrices)


def test_two_ranks_match_per_matrix_newton_schulz_and_agree():
    results = run_ranks("newton_schulz")
    for index, shape in enumerate(MATRIX_SHAPES):
        torch.testing.assert_close(torch.from_numpy(results[0][index]), torch.from_numpy(results[1][index]),
                                   rtol=0, atol=0, msg=lambda message: f"ranks differ at {shape}\n{message}")
    torch.set_num_threads(1)
    matrices = make_matrices()
    outputs = [torch.from_numpy(value).to(torch.bfloat16) for value in results[0]]
    assert_matches_per_matrix(outputs, matrices)


def test_without_a_process_group_it_matches_expert_muon():
    import torch.distributed as dist
    from upwash.components.optimizers.bucketed_muon import BucketedExpertMuon

    assert not dist.is_initialized()
    torch.set_num_threads(1)
    initial, grads = make_expert_problem()
    parameters, state = run_optimizer(BucketedExpertMuon, initial, grads)
    assert_matches_expert_muon(parameters, state, initial, grads)


def test_two_ranks_match_expert_muon_and_stay_bit_identical():
    results = run_ranks("expert_muon")
    for index, shape in enumerate(EXPERT_SHAPES):
        torch.testing.assert_close(torch.from_numpy(results[0][0][index]), torch.from_numpy(results[1][0][index]),
                                   rtol=0, atol=0, msg=lambda message: f"replicas differ at {shape}\n{message}")
    torch.set_num_threads(1)
    initial, grads = make_expert_problem()
    for parameters, param_groups, momentum in results.values():
        state = {"param_groups": param_groups,
                 "state": {index: {"momentum_buffer": torch.from_numpy(value)} for index, value in momentum.items()}}
        assert_matches_expert_muon([torch.from_numpy(p) for p in parameters], state, initial, grads)


def test_resumes_from_an_expert_muon_checkpoint():
    from upwash.components.optimizers.bucketed_muon import BucketedExpertMuon
    from upwash.components.optimizers.expert_muon import ExpertMuon

    torch.set_num_threads(1)
    initial, grads = make_expert_problem()
    resumed_from, checkpoint = run_optimizer(ExpertMuon, initial, grads[:-1])
    parameters, state = run_optimizer(BucketedExpertMuon, resumed_from, grads[-1:], state=checkpoint)
    assert_matches_expert_muon(parameters, state, initial, grads)


def test_rejects_weights_that_are_not_stacked_matrices():
    from upwash.components.optimizers.bucketed_muon import BucketedExpertMuon

    with pytest.raises(ValueError):
        BucketedExpertMuon([torch.nn.Parameter(torch.zeros(4, 6))], **EXPERT_SETTINGS)
