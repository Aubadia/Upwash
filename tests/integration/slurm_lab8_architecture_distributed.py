"""Eight-H200 STEM differential, checkpoint round trip, and full-shape capacity checks."""
import os
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
import torch.distributed as dist
from torch.nn import functional as F
from transformers import AutoModelForCausalLM

from scripts.lab8_recipe import ASSETS
from upwash.core.runtime import setup_runtime, teardown_runtime
from upwash.mobilemoe import build_model, optimizer_for, RoutingObjective
from upwash.mobilemoe_checkpoint import clip_gradients, export_model, load_training, save_training, table_parameters


def check_shard(table, rank, size):
    pieces = [torch.empty_like(table.weight) for _ in range(size)]
    dist.all_gather(pieces, table.weight)
    dense = torch.nn.Parameter(torch.cat(pieces, dim=1))
    ids = (torch.arange(12, device=dense.device).reshape(3, 4) + rank) % 9
    local = table(ids)
    torch.testing.assert_close(local, F.embedding(ids, dense))
    local.square().mean().backward()
    full_ids = torch.cat([(torch.arange(12, device=dense.device) + r) % 9 for r in range(size)])
    F.embedding(full_ids, dense).square().mean().backward()
    torch.testing.assert_close(table.weight.grad, dense.grad.chunk(size, dim=1)[rank])
    for p in [table.weight, dense]:
        torch.optim.AdamW([p], lr=.0042).step()
    torch.testing.assert_close(table.weight, dense.chunk(size, dim=1)[rank])
    table.weight.grad = None


def exercise(runtime, arch, *, tiny, directory):
    rank = runtime.rank
    torch.manual_seed(42)
    model = build_model(ASSETS, architecture=arch, sharded=bool(arch["stem_layers"]), tiny=tiny).cuda()
    tables = table_parameters(model)
    if tiny:
        check_shard(model.model.layers[0].feed_forward.shared_expert.token_table, rank, runtime.world_size)
    objective = RoutingObjective(model)
    ddp_type = torch.nn.parallel.DistributedDataParallel
    if tables:
        ddp_type._set_params_and_buffers_to_ignore_for_model(objective, ["model." + key for key in tables])
    wrapped = ddp_type(objective, device_ids=[rank], gradient_as_bucket_view=True)
    optimizer = optimizer_for(model, .003, 1.4)
    rows, length = (2, 32) if tiny else (4, 2048)
    inputs = (torch.arange(rows*length, device=runtime.device).reshape(rows, length) + 11*rank) % model.config.vocab_size
    labels = inputs.roll(-1, 1)
    updates = 2
    micros = 1 if tiny else 4
    for step in range(updates):
        optimizer.zero_grad()
        torch.cuda.synchronize()
        started = perf_counter()
        for micro in range(micros):
            with wrapped.no_sync() if micro+1 < micros else nullcontext():
                with torch.autocast("cuda", torch.bfloat16):
                    ce, z, counts = wrapped(inputs, labels)
                    loss = (ce + .0001*z) / (inputs.numel()*micros)
                loss.backward()
        norm = clip_gradients(model, tables)
        optimizer.step()
        dist.all_reduce(counts)
        objective.balance(counts)
        torch.cuda.synchronize()
        speed = runtime.world_size * inputs.numel() * micros / (perf_counter()-started)
        if rank == 0:
            print(f"tiny={tiny} arch={arch} step={step+1} norm={norm.item():.4f} targets/s={speed:.0f} "
                  f"peak_GiB={torch.cuda.max_memory_allocated()/2**30:.2f}", flush=True)
    if tiny:
        progress = {"config": arch, "seen": 1024, "cursor": {"point": [0, 1, 0]}, "step": updates}
        checkpoint = directory / "latest.pt"
        save_training(checkpoint, model, optimizer, tables, progress)
        table = next(iter(tables.values()))
        adam = optimizer.optimizers[-1]
        expected = [table.clone(), adam.state[table]["exp_avg"].clone()]
        with torch.no_grad():
            table.zero_()
            adam.state[table]["exp_avg"].zero_()
        assert load_training(checkpoint, model, optimizer, tables, arch) == (1024, updates, progress["cursor"])
        torch.testing.assert_close(table, expected[0])
        torch.testing.assert_close(adam.state[table]["exp_avg"], expected[1])
        for hook in objective.hooks:
            hook.remove()
        for layer in objective.layers:
            del layer.forward
        model.eval()
        model.set_attn_implementation("sdpa")
        with torch.no_grad():
            logits = model(inputs).logits
        export_model(model, tables, directory / "export")
        dist.barrier()
        loaded = AutoModelForCausalLM.from_pretrained(directory / "export", dtype=torch.float32).cuda().eval()
        with torch.no_grad():
            torch.testing.assert_close(loaded(inputs).logits, logits)


def main():
    runtime = setup_runtime("cuda")
    root = Path(os.environ["LAB8_ROOT"])
    with TemporaryDirectory(dir=root) as tmp:
        shared = [tmp if runtime.rank == 0 else None]
        dist.broadcast_object_list(shared, src=0)
        for tiny, arch in [
            (True, {"gate":"headwise", "ple_dim":0, "stem_layers":[0]}),
            (False, {"gate":"elementwise", "ple_dim":0, "stem_layers":list(range(20))}),
            (False, {"gate":"elementwise", "ple_dim":256, "stem_layers":[]}),
        ]:
            torch.cuda.reset_peak_memory_stats()
            exercise(runtime, arch, tiny=tiny, directory=Path(shared[0]))
            dist.barrier()
            import gc
            gc.collect()
            torch.cuda.empty_cache()
    teardown_runtime(runtime)


if __name__ == "__main__":
    main()
