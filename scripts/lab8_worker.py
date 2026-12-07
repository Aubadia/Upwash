"""Train one recipe or score its exported checkpoint using the official Flock CLI."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import time

from scripts.lab8_recipe import ASSETS, SEQ, SUITES, TOKENS, WORLD, Recipe, suite_scores, write_json


def tracker(recipe, *, resume=False):
    import wandb
    run = wandb.init(entity="cerulean-labs", project="lab8", id=recipe.run_id, name=recipe.name,
                     config=recipe.metadata, resume="must" if resume else "allow", mode="online",
                     settings=wandb.Settings(disable_git=True, save_code=False))
    if run is None or run.offline or run.entity != "cerulean-labs" or run.project != "lab8":
        raise RuntimeError("Could not open the online cerulean-labs/lab8 training run")
    return run


def check_gpus():
    import torch

    torch.cuda.init()
    devices = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
    if len(devices) != WORLD or any("H200" not in device for device in devices):
        node = os.environ.get("SLURMD_NODENAME", "unknown node")
        raise RuntimeError(f"{node}: expected {WORLD} visible H200s, got {len(devices)}: {devices}")
    print(f"CUDA preflight passed: {WORLD} visible H200s", flush=True)


def train(recipe):
    import torch
    import torch.distributed as dist
    from transformers import AutoTokenizer
    from upwash.config import ScheduleConfig
    from upwash.components.schedulers.wsd import WSDScheduler
    from upwash.core.dclm_stream import flock_batches
    from upwash.core.runtime import setup_runtime, teardown_runtime
    from upwash.mobilemoe import RoutingObjective, build_model, optimizer_for

    out = recipe.directory
    if (out / "trained.json").exists():
        return
    runtime = setup_runtime("cuda")
    rank = runtime.rank
    if runtime.world_size != WORLD or "H200" not in torch.cuda.get_device_name():
        raise RuntimeError("Lab 8 requires eight H200s for each candidate")
    started = time.monotonic()
    torch.manual_seed(42)
    from upwash.mobilemoe_checkpoint import table_parameters, load_training, save_training, export_model, clip_gradients
    architecture = getattr(recipe, "architecture", None)
    model = build_model(ASSETS, architecture=architecture,
                        sharded=bool(architecture and architecture["stem_layers"])).to(runtime.device)
    tables = table_parameters(model)
    if architecture:
        from upwash.mobilemoe_architecture import active_matrix_weights
        active = active_matrix_weights(model)
        if active != recipe.metadata["active_parameters"] or active > 1_000_000_000:
            raise ValueError(f"Model has {active} active matrix weights; check the architecture recipe")
    objective = RoutingObjective(model)
    if tables:
        torch.nn.parallel.DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(
            objective, [f"model.{name}" for name in tables])
    ddp = torch.nn.parallel.DistributedDataParallel(objective, device_ids=[rank],
                                                    gradient_as_bucket_view=True)
    optimizer = optimizer_for(model, recipe.lr, recipe.multiplier)
    steps = math.ceil(TOKENS / (SEQ * recipe.batch))
    scheduler = WSDScheduler(optimizer, config=ScheduleConfig(.0005, recipe.decay, "power", 1.25),
                             total_steps=steps)
    seen = step = 0
    cursor = {"point": [0,0,0], "context": None}
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "latest.pt"
    if checkpoint.exists():
        seen, step, cursor = load_training(checkpoint, model, optimizer, tables, recipe.metadata)
        scheduler.update = step + 1
        scheduler._apply_lr()
        if rank == 0:
            print(f"{recipe.name} step={step} tokens={seen} restored from checkpoint", flush=True)
    log = tracker(recipe, resume=step > 0) if rank == 0 else None
    if log:
        log.summary.update({"slurm_job": os.environ["SLURM_JOB_ID"], "slurm_step": os.environ.get("SLURM_STEP_ID","")})
    stream = flock_batches(ASSETS, batch=recipe.batch, seq=SEQ, budget=TOKENS, seen=seen, cursor=cursor)
    capacity = recipe.batch * SEQ
    local_batch = recipe.batch // WORLD
    local_start = rank * local_batch * SEQ
    chain = torch.empty(capacity + 1, dtype=torch.int32, device=runtime.device)
    pool = ThreadPoolExecutor(max_workers=1) if rank == 0 else None
    pending = pool.submit(next, stream) if pool and seen < TOKENS else None
    last_save = time.monotonic()
    interval_start, interval_tokens = last_save, seen
    totals = torch.zeros(2, dtype=torch.float64, device=runtime.device)
    while seen < TOKENS:
        valid = min(TOKENS - seen, capacity)
        if rank == 0:
            data, source_valid, cursor = pending.result()
            if valid != source_valid:
                raise ValueError("DCLM stream budget mismatch")
            if seen + valid < TOKENS:
                pending = pool.submit(next, stream)
            chain.copy_(torch.from_numpy(data))
        dist.broadcast(chain, src=0)
        inputs = chain[local_start:local_start+local_batch*SEQ].reshape(local_batch, SEQ).long()
        labels = chain[local_start+1:local_start+local_batch*SEQ+1].long()
        labels[max(0, valid-local_start):] = -100
        labels = labels.reshape_as(inputs)
        optimizer.zero_grad()
        counts = None
        for start in range(0, local_batch, 4):
            stop = min(start + 4, local_batch)
            with ddp.no_sync() if stop < local_batch else nullcontext():
                with torch.autocast("cuda", torch.bfloat16):
                    ce, z, load = ddp(inputs[start:stop], labels[start:stop])
                    loss = (ce + .0001*z) * (WORLD/valid)
                loss.backward()
            totals.add_(torch.stack([ce.detach(), z.detach()]))
            counts = load if counts is None else counts + load
        norm = clip_gradients(model, tables)
        rates = [float(opt.param_groups[0]["lr"]) for opt in optimizer.optimizers]
        optimizer.step()
        scheduler.step()
        dist.all_reduce(counts)
        objective.balance(counts)
        seen += valid
        step += 1
        if step == 1 or step % 10 == 0 or seen == TOKENS:
            dist.all_reduce(totals)
            ce_sum, z_sum = totals.tolist()
            totals.zero_()
            now = time.monotonic()
            delta = seen - interval_tokens
            speed = delta / (now - interval_start)
            metrics = {"train/total_tokens_seen": seen, "train/loss": ce_sum/delta + .0001*z_sum/delta,
                       "train/cross_entropy": ce_sum/delta, "train/router_z_loss": z_sum/delta,
                       "train/grad_norm": norm.item(), "train/muon_lr": rates[0], "train/adamw_lr": rates[-1],
                       "train/tokens_per_second": speed, "train/eta_hours": (TOKENS-seen)/speed/3600,
                       "train/h200_hours": float(os.environ.get("LAB8_USED_HOURS","0")) + WORLD*(now-started)/3600}
            if log:
                log.log(metrics, step=step)
                write_json(out / "progress.json", {"step": step, "time": time.time(), **metrics})
                print(f"{recipe.name} step={step} tokens={seen} tok/s={speed:,.0f}", flush=True)
            interval_start, interval_tokens = now, seen
        # Use rank zero's clock for checkpoint barriers.
        save = torch.tensor(int(rank == 0 and (time.monotonic()-last_save >= 900 or seen == TOKENS)),
                            device=runtime.device)
        dist.broadcast(save, src=0)
        if save.item():
            save_training(checkpoint, model, optimizer, tables, {
                "seen": seen, "step": step, "cursor": cursor, "config": recipe.metadata})
            last_save = time.monotonic()
    if pool:
        pool.shutdown()
    export_model(model, tables, out / "export")
    if rank == 0:
        AutoTokenizer.from_pretrained(ASSETS).save_pretrained(out / "export")
        log.finish()
        total = sum(p.numel() for p in model.parameters()) + (WORLD-1)*sum(p.numel() for p in tables.values())
        write_json(out / "trained.json", {"config": recipe.metadata, "tokens": seen, "step": step,
                                          "total_parameters": total})
    dist.barrier()
    teardown_runtime(runtime)


def stage_eval_data():
    import fcntl
    from flock.eval import hub
    from flock.eval.tasks import SUITES as registry
    from flock.eval.tasks.suite import pins

    required = pins(task for suite in SUITES for task in registry[suite].tasks)
    root = hub.root()
    try:
        hub.check_staged(root, required)
    except (FileNotFoundError, OSError):
        with (root.parent/"lab8-eval-data.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for repo, revision in required:
                print(hub.pull(root, "cerulean-labs", repo, revision), flush=True)
            hub.check_staged(root, required)
    print(f"Verified {len(required)} pinned evaluation datasets", flush=True)


def evaluate(recipe):
    from flock.eval.cli import main as flock_eval
    from flock.eval.model import folder_digest
    from upwash.mobilemoe import register
    register(ASSETS)
    stage_eval_data()
    out = recipe.directory
    trained = json.loads((out / "trained.json").read_text())
    if trained["tokens"] != TOKENS or trained["config"] != recipe.metadata:
        raise ValueError("Expected the complete 5B checkpoint")
    export = out / "export"
    model_id = f"local:{export}@{folder_digest(export)}"
    raw = out / "results.json"
    if not raw.exists():
        import tempfile
        results = Path(tempfile.mkdtemp(prefix="eval-", dir=out))
        args = ["run","--model",model_id,"--out",str(results),"--dtype","bfloat16","--batch-tokens","8192"]
        for name in SUITES:
            args.extend(["--suite",name])
        eval_start = time.monotonic()
        flock_eval.main(args=args, standalone_mode=False)
        write_json(out/"eval_timing.json", {"seconds":time.monotonic()-eval_start})
        raw.symlink_to((results / "results.json").relative_to(out))
    scores = suite_scores(json.loads(raw.read_text()))
    with tracker(recipe, resume=True) as run:
        run.summary.update({f"eval/suites/{name}": value for name,value in scores.items()})
    from flock.cli.api import Api
    from flock.cli.credentials import resolve
    credentials = resolve()
    if credentials is None:
        raise RuntimeError("Flock CLI credentials are required to verify the leaderboard row")
    api = Api(credentials.host, credentials.token)
    for _ in range(12):
        response = api.get(f"projects/cerulean-labs/lab8/runs/{recipe.run_id}")
        response.raise_for_status()
        summary = response.json()["summary"]
        if all(summary.get(f"eval/suites/{name}") == value for name,value in scores.items()):
            break
        time.sleep(5)
    else:
        raise RuntimeError("Published Flock scores do not match the three full suites")
    write_json(out / "score.json", {"config": recipe.metadata, "model": model_id, "scores": scores})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("train","eval","stage-eval-data","check-gpus"))
    parser.add_argument("recipe", type=Path, nargs="?")
    args = parser.parse_args()
    if args.action == "stage-eval-data":
        stage_eval_data()
        raise SystemExit(0)
    if args.action == "check-gpus":
        check_gpus()
        raise SystemExit(0)
    if args.recipe is None:
        parser.error("train and eval require a recipe file")
    from scripts.lab8_architecture import ArchitectureRecipe
    settings = json.loads(args.recipe.read_text())
    chosen = (ArchitectureRecipe if "gate" in settings else Recipe)(**settings)
    (train if args.action == "train" else evaluate)(chosen)

