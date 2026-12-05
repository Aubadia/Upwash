"""Run the Lab 7 baseline on raw DCLM or prepacked Lance with eight GPU ranks."""

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import time
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from scripts.filled_30b_replay import ReplayPlan, SOURCE_STRIDE, TREATMENTS
from scripts.flock_checkpoints import DEV_POLICY, POLICY, enqueue, write as write_eval_json
from scripts.paloma_validation import evaluate as evaluate_paloma
from upwash.adaptor import build_llama_model
from upwash.components.kernels.fa3 import register_upwash_fa3_wrapper
from upwash.components.optimizers.combined import CombinedOptimizer
from upwash.components.schedulers.wsd import build_wsd_scheduler
from upwash.config import ModelConfig, OptimizerConfig, RunConfig, ScheduleConfig, TrainingConfig
from upwash.core.trainer import TrainingProgress
from upwash.train import RunHooks, train
from upwash.prep.decontam import ContaminationIndex
from upwash.prep.pack import encode_document

SEED = 42
SEQ_LEN = 4096
GLOBAL_BATCH = 32
WORLD_SIZE = 8
TOKENS_PER_STEP = SEQ_LEN * GLOBAL_BATCH
TOTAL_STEPS = 30_000_000_000 // TOKENS_PER_STEP
CHECKPOINT_EVERY = 5000
PREFETCH_BATCHES = 16
VALIDATION_DOCS = 128
DCLM_URI = "s3://flock-datasets/dclm"
PALOMA_URI = "s3://flock-datasets/paloma"
DATASET_VERSION = 1
TOKENIZER = "meta-llama/Llama-3.2-1B"
TOKENIZER_REV = "4e20de362430cd3b72f300e6b0f18e50e7166e08"
BOS, EOS = 128000, 128001
MODEL = ModelConfig(128256, 6, 768, 3072, 12, 3, SEQ_LEN, 500_000.0, 1e-5, 0.1, 1.0)
MODEL_SIZES = {
    "60m": replace(MODEL, n_layers=6, d_model=384, d_ff=1024, n_heads=6, n_kv_heads=2),
    "150m": MODEL,
    "300m": replace(MODEL, n_layers=9, d_model=1024, d_ff=5184, n_heads=16, n_kv_heads=4),
    "500m": replace(MODEL, n_layers=11, d_model=1536, d_ff=4672, n_heads=24, n_kv_heads=6),
    "750m": replace(MODEL, n_layers=13, d_model=1792, d_ff=5888, n_heads=28, n_kv_heads=7),
    "1b": replace(MODEL, n_layers=15, d_model=1792, d_ff=8000, n_heads=28, n_kv_heads=7),
}
SCHEDULE = ScheduleConfig(0.0005, 0.4, "power", 1.25)
OPTIMIZER = OptimizerConfig(0.0017, 0.9, 0.9, 0.99, 1.6, 0.0175, fused_adamw=True)
LEGACY_MUON_SCALES = {"muon_main": 0.6547, "muon_down": 0.7970}
ADAM_DECAY_CONSTANT = 2.63e-5
ROOT = Path("/work/asciibase64/upwash/dclm-150m")


def build_model(config=MODEL):
    model = build_llama_model(config)
    scale = 1 / config.n_layers

    def attention_scale(_module, _inputs, output):
        hidden, *other = output
        return (hidden * scale, *other)

    def mlp_scale(_module, _inputs, output):
        return output * scale

    for layer in model.model.layers:
        layer.self_attn.register_forward_hook(attention_scale)
        layer.mlp.register_forward_hook(mlp_scale)
    return model


def split_parameters(model):
    matrices = []
    adam_parameters = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim != 2 or name.endswith(("embed_tokens.weight", "lm_head.weight")):
            adam_parameters.append(param)
        else:
            matrices.append((name, param))
    return matrices, adam_parameters


class IndependentDecayOptimizer(CombinedOptimizer):
    weight_decay_factor = None

    @torch.no_grad()
    def step(self):
        decay_factor = self.weight_decay_factor() if self.weight_decay_factor is not None else None
        for optimizer in self.optimizers:
            for group in optimizer.param_groups:
                factor = decay_factor
                if factor is None:
                    factor = group["lr"] / group["peak_lr"] if group["lr"] else 0.0
                decay = factor * group["independent_weight_decay"]
                if decay:
                    params = [param for param in group["params"] if param.grad is not None]
                    if params:
                        torch._foreach_mul_(params, 1 - decay)
            optimizer.step()


def muon_reference_lr(lr, model_config, projection):
    from torch.optim._muon import _adjust_lr

    width = model_config.d_model
    ff = model_config.d_ff
    kv = model_config.n_kv_heads * model_config.head_dim
    shapes = {
        "q_proj": (width, width), "k_proj": (kv, width),
        "gate_proj": (ff, width), "down_proj": (width, ff),
    }
    return _adjust_lr(lr, "spectral_unclamped", torch.Size(shapes[projection]))


def build_optimizer(model, *, config, model_config=MODEL, adam_lr=None):
    matrices, adam_parameters = split_parameters(model)
    width = model_config.d_model
    if adam_lr is None:
        adam_lr = config.lr * config.adam_lr_multiplier
    muon = torch.optim.Muon(
        [{
            "params": [param for _, param in matrices],
            "label": "muon",
            "peak_lr": config.lr,
            "independent_weight_decay": config.weight_decay / width,
        }],
        lr=config.lr, momentum=config.muon_beta, adjust_lr_fn="spectral_unclamped",
        weight_decay=0.0,
    )
    adam = torch.optim.AdamW(
        [{
            "params": adam_parameters,
            "label": "adamw",
            "peak_lr": adam_lr,
            "independent_weight_decay": ADAM_DECAY_CONSTANT / width,
        }],
        lr=adam_lr, betas=(config.adam_beta1, config.adam_beta2), weight_decay=0.0,
        fused=config.fused_adamw,
    )
    return IndependentDecayOptimizer([muon, adam])


def build_legacy_optimizer(model, *, config):
    """Reconstruct the optimizer groups for existing baseline checkpoints."""
    matrices, adam_parameters = split_parameters(model)
    groups = {}
    for name, param in matrices:
        label = "muon_down" if name.endswith("down_proj.weight") else "muon_main"
        # Torch's original Muon scales the gradient update by this factor and
        # uses the unadjusted LR for decoupled weight decay.
        adjustment = math.sqrt(max(1, param.shape[0] / param.shape[1]))
        group = groups.setdefault((label, adjustment), {
            "params": [],
            "label": label,
            "adjustment": adjustment,
            "lr": config.lr * LEGACY_MUON_SCALES[label] / adjustment,
            "weight_decay": config.weight_decay * adjustment,
        })
        group["params"].append(param)

    muon = torch.optim.Muon(
        list(groups.values()), momentum=config.muon_beta, adjust_lr_fn="original",
    )
    adam = torch.optim.AdamW(
        [{"params": adam_parameters, "label": "adamw", "adjustment": 1.0}],
        lr=config.lr * config.adam_lr_multiplier, betas=(config.adam_beta1, config.adam_beta2),
        weight_decay=ADAM_DECAY_CONSTANT, fused=config.fused_adamw,
    )
    return CombinedOptimizer([muon, adam])


def packed_batches(documents, *, cursor, seq_len=SEQ_LEN, batch_size=GLOBAL_BATCH):
    """Yield complete global batches and a cursor at the next window's first token."""
    windows = []
    window = []
    _, resume_row, resume_offset = cursor
    for fragment, row, ids in documents:
        offset = resume_offset if (fragment, row) == (cursor[0], resume_row) else 0
        if offset >= len(ids):
            raise ValueError(f"Invalid token offset {offset} at fragment {fragment}, row {row}")
        while offset < len(ids):
            stop = min(len(ids), offset + seq_len + 1 - len(window))
            window.extend(ids[offset:stop])
            offset = stop
            if len(window) == seq_len + 1:
                windows.append(window)
                window = window[-1:]
                if len(windows) == batch_size:
                    yield np.asarray(windows, dtype=np.int32), (fragment, row, offset - 1)
                    windows.clear()


def lance_batches(pool, *, cursor, batch_size=GLOBAL_BATCH):
    """Read complete global batches in packed order, resuming by window row."""
    fragment, row, offset = cursor
    stop = len(pool) // batch_size * batch_size
    if fragment != 0 or offset != 0 or not 0 <= row <= stop or row % batch_size:
        raise ValueError(f"Invalid packed Lance cursor: {cursor}")
    for start in range(row, stop, batch_size * PREFETCH_BATCHES):
        end = min(stop, start + batch_size * PREFETCH_BATCHES)
        windows = pool.read(range(start, end)).astype(np.int32, copy=False)
        for end_in_block in range(batch_size, len(windows) + 1, batch_size):
            yield windows[end_in_block - batch_size:end_in_block], (0, start + end_in_block, 0)


def replay_lance_batches(pool, *, cursor, plan, batch_size=GLOBAL_BATCH):
    """Read packed windows in replay order, resuming by logical window position."""
    fragment, row, offset = cursor
    if fragment != 0 or offset != 0 or not 0 <= row <= plan.steps * batch_size or row % batch_size:
        raise ValueError(f"Invalid replay cursor: {cursor}")
    for start in range(row // batch_size, plan.steps, PREFETCH_BATCHES):
        end = min(start + PREFETCH_BATCHES, plan.steps)
        batch_rows = np.asarray([plan.source_batch(step) for step in range(start + 1, end + 1)])
        rows = (batch_rows[:, None] * batch_size + np.arange(batch_size)).ravel().tolist()
        windows = pool.read(rows).astype(np.int32, copy=False)
        for step, batch in enumerate(np.split(windows, end - start), start + 1):
            yield batch, (0, step * batch_size, 0)


def open_datasets(*pins, org=None):
    import lance
    from flock.hub import s3

    s3.get_process(org=org, read_only=True)
    return tuple(lance.dataset(uri, version=version) for uri, version in pins)


def open_sources():
    return open_datasets((DCLM_URI, DATASET_VERSION), (PALOMA_URI, DATASET_VERSION))


def load_tokenizer(repo=TOKENIZER, revision=TOKENIZER_REV):
    from huggingface_hub import try_to_load_from_cache, hf_hub_download
    from tokenizers import Tokenizer

    path = try_to_load_from_cache(
        repo, "tokenizer.json", revision=revision,
        cache_dir=os.environ["DCLM_EXISTING_HF_CACHE"],
    )
    if not isinstance(path, str):
        path = hf_hub_download(repo, "tokenizer.json", revision=revision)
    tokenizer = Tokenizer.from_file(path)
    if (tokenizer.token_to_id("<|begin_of_text|>"), tokenizer.token_to_id("<|end_of_text|>")) != (BOS, EOS):
        raise ValueError("Unexpected Llama 3.2 special-token IDs")
    return tokenizer


def paloma_texts(dataset):
    for batch in dataset.to_batches(columns=["_hf_split", "text"], batch_size=1024):
        yield from zip(batch.column(0).to_pylist(), batch.column(1).to_pylist(), strict=True)


def validation_texts(paloma):
    texts = (text for split, text in paloma if split == "validation" and text)
    return list(islice(texts, VALIDATION_DOCS))


def paloma_data(dataset):
    validation = []

    def texts():
        for split, text in paloma_texts(dataset):
            if split in ("validation", "test") and text:
                if split == "validation" and len(validation) < VALIDATION_DOCS:
                    validation.append(text)
                yield text

    index = ContaminationIndex.from_texts(texts())
    if not validation or not len(index):
        raise RuntimeError("Paloma v1 produced no validation text or decontamination hashes")
    return index, validation


def encoded_documents(dataset, tokenizer, index, cursor):
    fragments = sorted(dataset.get_fragments(), key=lambda item: item.fragment_id)
    random.Random(SEED).shuffle(fragments)
    resume_fragment, resume_row, _ = cursor
    for fragment_index, fragment in enumerate(fragments):
        if fragment_index < resume_fragment:
            continue
        start = resume_row if fragment_index == resume_fragment else 0
        raw_row = 0
        for batch in fragment.to_batches(columns=["text"], batch_size=1024):
            texts = batch.column(0).to_pylist()
            accepted = [
                (raw_row + offset, text)
                for offset, text in enumerate(texts)
                if raw_row + offset >= start and text and not index.is_contaminated(text)
            ]
            raw_row += len(texts)
            ids = tokenizer.encode_batch(
                [text for _, text in accepted], add_special_tokens=False,
            )
            for (row, _), encoded in zip(accepted, ids, strict=True):
                yield fragment_index, row, encode_document(encoded.ids, list, bos_id=BOS, eos_id=EOS)


class DistributedBatches:
    def __init__(self, runtime, source, *, trace=False):
        self.runtime = runtime
        self.cursor = None
        self.trace = trace
        self.first_hash = None
        self.last_hash = None
        self.output = torch.empty(
            (GLOBAL_BATCH // WORLD_SIZE, SEQ_LEN + 1), dtype=torch.int32, device=runtime.device,
        )
        self.available = torch.empty((), dtype=torch.int32, device=runtime.device)
        self.worker = ThreadPoolExecutor(max_workers=1) if runtime.is_main else None
        self.source = source
        self.prefetched = deque(
            self.worker.submit(next, source) for _ in range(PREFETCH_BATCHES)
        ) if self.worker else deque()
        self.read_wait_seconds = 0.0
        self.completed_batches = 0

    def peek(self):
        return self.prefetched[0].result()

    def take(self, steps):
        for _ in range(steps):
            chunks = None
            error = None
            if self.runtime.is_main:
                try:
                    started = time.perf_counter()
                    windows, self.cursor = self.prefetched.popleft().result()
                    self.read_wait_seconds += time.perf_counter() - started
                    self.prefetched.append(self.worker.submit(next, self.source))
                    if self.trace:
                        self.last_hash = hashlib.sha256(windows.tobytes()).hexdigest()
                        if self.first_hash is None:
                            self.first_hash = self.last_hash
                    chunks = list(torch.from_numpy(windows).to(self.runtime.device).chunk(WORLD_SIZE))
                except Exception as exc:
                    error = exc
                self.available.fill_(error is None)
            dist.broadcast(self.available, src=0)
            if not self.available.item():
                raise RuntimeError("Training stream could not produce the next complete batch") from error
            dist.scatter(self.output, scatter_list=chunks, src=0)
            tokens = self.output.long()
            yield tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()
            self.completed_batches += 1

    def close(self, *, wait=True):
        if self.worker is not None:
            self.worker.shutdown(wait=wait, cancel_futures=True)


def evaluate(model, tokenizer, validation, device):
    return evaluate_paloma(
        model, tokenizer, validation, device, prefix_token_id=BOS, seq_len=SEQ_LEN,
    )


def evaluate_checkpoint(path, *, attention=None):
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    config = saved["config"]
    model = build_model(ModelConfig(**config["model"]))
    model.load_state_dict(saved["model"])
    step = saved["step"]
    del saved

    device = "cuda"
    model.to(device)
    register_upwash_fa3_wrapper()
    model.set_attn_implementation(attention or config["attention"])
    tokenizer = load_tokenizer(*config["tokenizer"])
    (paloma,) = open_datasets(config["paloma"])
    validation = validation_texts(paloma_texts(paloma))
    return {"step": step, **evaluate(model, tokenizer, validation, device)}


def metadata(attention, *, legacy_optimizer=False, model_config=MODEL, optimizer_config=OPTIMIZER):
    if legacy_optimizer:
        recipe = {"muon_lr_scales": LEGACY_MUON_SCALES, "adam_weight_decay": ADAM_DECAY_CONSTANT}
    else:
        recipe = {
            "muon_adjust_lr_fn": "spectral_unclamped",
            "independent_weight_decay": {
                "width": model_config.d_model, "schedule": "wsd",
                "muon_c": optimizer_config.weight_decay, "adamw_c": ADAM_DECAY_CONSTANT,
                "muon_peak": optimizer_config.weight_decay / model_config.d_model,
                "adamw_peak": ADAM_DECAY_CONSTANT / model_config.d_model,
            },
        }
    return {
        "model": model_config.to_dict(), "residual_scale": 1 / model_config.n_layers,
        "optimizer": optimizer_config.to_dict(), **recipe, "schedule": SCHEDULE.to_dict(),
        "precision": "bf16", "grad_clip": 1.0, "seed": SEED,
        "attention": attention, "compile_scope": "objective",
        "world_size": WORLD_SIZE, "global_batch": GLOBAL_BATCH,
        "tokens_per_step": TOKENS_PER_STEP, "planned_steps": TOTAL_STEPS,
        "planned_tokens": TOTAL_STEPS * TOKENS_PER_STEP,
        "dclm": [DCLM_URI, DATASET_VERSION], "paloma": [PALOMA_URI, DATASET_VERSION],
        "validation": "first 128 nonempty validation texts in Paloma v1 scan order",
        "tokenizer": [TOKENIZER, TOKENIZER_REV],
        "torch": str(torch.__version__),
    }


def save_checkpoint(path, *, model, trainer, runtime, config, progress, batches, trace_next=False):
    rng = {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state().cpu()}
    states = [None] * WORLD_SIZE if runtime.is_main else None
    dist.gather_object(rng, states, dst=0)
    if runtime.is_main:
        next_hash = None
        if batches.trace or trace_next:
            next_windows, _ = batches.peek()
            next_hash = hashlib.sha256(next_windows.tobytes()).hexdigest()
        if config.get("data_input") == "flock_stream":
            batches.source.commit(batches.cursor)
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            torch.save({
                "model": model.state_dict(),
                "optimizers": [item.state_dict() for item in trainer.optimizer.optimizers],
                "scheduler": trainer.lr_scheduler.state_dict(),
                "step": progress.step, "tokens": progress.tokens,
                "cursor": batches.cursor, "rng": states, "config": config,
                "next_hash": next_hash,
            }, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    dist.barrier()


def learning_rates(optimizer):
    return {
        f"train/learning_rate/{group['label']}": group["lr"] * group.get("adjustment", 1.0)
        for group in optimizer.param_groups
    }


class RunLogger:
    def __init__(self, path, trainer, replay=None):
        self.path = path
        self.replay = replay
        self.scheduler = trainer.lr_scheduler
        self.peak_lrs = {
            f"train/learning_rate/{group['label']}": lr * group.get("adjustment", 1.0)
            for group, lr in zip(trainer.optimizer.param_groups, self.scheduler.base_lrs, strict=True)
        }

    def discard_after(self, step):
        if not self.path.exists():
            return
        lines = self.path.read_text().splitlines(keepends=True)
        retained = [line for line in lines if json.loads(line)["step"] <= step]
        if len(lines) != len(retained):
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text("".join(retained))
            os.replace(temporary, self.path)

    def log(self, metrics, *, step):
        if "train/loss" in metrics:
            factor = self.scheduler.factor_at(step)
            metrics = {**metrics, **{name: lr * factor for name, lr in self.peak_lrs.items()}}
            if not math.isfinite(metrics["train/loss"]):
                raise RuntimeError(f"Non-finite training loss at step {step}")
        if self.replay is not None:
            counts = self.replay.token_counts(step, TOKENS_PER_STEP)
            metrics = {**metrics, **{f"train/{name}": value for name, value in counts.items()}}
        line = json.dumps({"step": step, **metrics}, allow_nan=False)
        with self.path.open("a") as output:
            output.write(line + "\n")
        print(line, flush=True)


def validate_resume_config(saved, requested, *, migrate_to_fa3=False):
    if saved == requested:
        return
    if (
        migrate_to_fa3
        and saved["attention"] == "flash_attention_4"
        and requested["attention"] == "upwash_fa3"
        and {**saved, "attention": requested["attention"], "torch": requested["torch"]} == requested
    ):
        return
    raise ValueError("Checkpoint configuration differs from the requested run")


def validate_extension(saved, requested, step):
    source = saved["config"]
    source_end = source["planned_steps"]
    boundary = source_end - int(source_end * source["schedule"]["decay_ratio"])
    if source.get("data_input") == "flock_stream":
        from scripts.paloma_flock_stream import captured_replay_batches, valid_cursor

        cursor_valid = valid_cursor(saved["cursor"], step, saved["tokens"], source["stream_batch_quotas"])
    else:
        cursor_valid = saved["cursor"] == (0, step * GLOBAL_BATCH, 0)
    replay = requested.get("replay", {})
    capture = source.get("stream_replay_capture", 0)
    stream_tail = source.get("data_input") == "flock_stream" and replay.get("treatment") == "t4" and capture > 0
    more_capture = requested.get("stream_replay_capture", 0) > capture > 0
    if stream_tail:
        horizon = requested["planned_steps"]
        branch_boundary = horizon - int(horizon * requested["schedule"]["decay_ratio"])
        valid_horizon = (step == branch_boundary and horizon <= source_end and step <= boundary
                         and step in source.get("fork_checkpoint_steps", ())
                         and horizon // 10 <= captured_replay_batches(source, step))
    else:
        valid_horizon = requested["planned_steps"] > source_end and step == boundary and not replay
        if more_capture:
            valid_horizon = (valid_horizon and source.get("data_input") == "flock_stream"
                             and captured_replay_batches(source, step) == capture
                             and requested.get("stream_replay_prefix") == capture
                             and requested.get("stream_replay_start") == step)
    if (source.get("eval_policy") != DEV_POLICY or requested.get("eval_policy") != DEV_POLICY
            or "replay" in source or not valid_horizon or step != saved["step"]
            or saved["tokens"] != step * TOKENS_PER_STEP
            or not cursor_valid
            or saved["scheduler"]["update"] != step + 1
            or not saved.get("next_hash")
            or "warmup_steps" not in source
            or source["warmup_steps"] != requested.get("warmup_steps")):
        raise ValueError("Extension requires the original dev run's pre-decay checkpoint")

    # The immutable training inputs must match. Changing the target changes
    # the decline start, the warmup ratio representation and logging policy.
    ignored = {"planned_steps", "planned_tokens", "extra_checkpoint_steps",
               "fork_checkpoint_steps", "checkpoint_every", "fork"}
    if stream_tail or more_capture:
        ignored.update(("replay", "stream_replay_capture", "stream_replay_prefix", "stream_replay_start"))
    def comparable(config):
        return {**{key: value for key, value in config.items() if key not in ignored},
                "schedule": {key: value for key, value in config["schedule"].items() if key != "warmup_ratio"}}
    validate_resume_config(comparable(source), comparable(requested))


class DCLMRun:
    """Provide experiment inputs and checkpoint handling to upwash.train.train."""

    def __init__(self, args, *, schedule_steps=TOTAL_STEPS, model_config=MODEL, optimizer_config=OPTIMIZER,
                 adam_lr=None):
        self.args = args
        self.model_config = model_config
        self.optimizer_config = optimizer_config
        self.adam_lr = adam_lr
        self.seed = getattr(args, "seed", SEED)
        self.schedule_steps = schedule_steps
        self.hold_lr = getattr(args, "hold_lr", False)
        self.lr_schedule = replace(SCHEDULE, decay_ratio=0) if self.hold_lr else SCHEDULE
        self.fork_from = getattr(args, "fork_from", None)
        self.extend_from = getattr(args, "extend_from", None)
        self.warmup_steps = getattr(args, "warmup_steps", None)
        if self.warmup_steps is not None:
            ratio = math.nextafter(self.warmup_steps / schedule_steps, math.inf) if self.warmup_steps else 0.0
            self.lr_schedule = replace(self.lr_schedule, warmup_ratio=ratio)
        self.replay = None
        self.extra_checkpoints = ()
        self.decay_start = schedule_steps - int(schedule_steps * SCHEDULE.decay_ratio)
        if (treatment := getattr(args, "replay_treatment", None)) is not None:
            self.replay = ReplayPlan(
                treatment, schedule_steps, int(schedule_steps * SCHEDULE.warmup_ratio), self.decay_start,
            )
            self.extra_checkpoints = self.replay.milestones
        self.fork_checkpoints = self.extra_checkpoints
        if getattr(args, "save_decay_fork", False):
            self.fork_checkpoints = tuple(sorted({*self.fork_checkpoints, self.decay_start}))
        self.extra_checkpoints = tuple(sorted({*self.extra_checkpoints, *getattr(args, "checkpoint_step", ())}))
        if any(not 0 < step <= schedule_steps for step in self.extra_checkpoints):
            raise ValueError("Extra checkpoints must be within the training horizon")
        self.limit = schedule_steps if args.stop_after is None else args.stop_after
        if not 1 <= self.limit <= self.schedule_steps:
            raise ValueError(f"Requested stop must be between 1 and {self.schedule_steps}")
        recorded = json.loads((args.run_dir / "config.json").read_text()) if args.resume else {}
        self.legacy_optimizer = "muon_lr_scales" in recorded
        self.config = metadata(args.attention, legacy_optimizer=self.legacy_optimizer,
                               model_config=model_config, optimizer_config=optimizer_config)
        self.config.update(planned_steps=self.schedule_steps, planned_tokens=self.schedule_steps * TOKENS_PER_STEP,
                           seed=self.seed)
        if self.hold_lr:
            self.config.update(schedule=self.lr_schedule.to_dict(), weight_decay_schedule=SCHEDULE.to_dict())
        if self.replay is not None:
            self.config["replay"] = self.replay.metadata(TOKENS_PER_STEP)
            if self.extra_checkpoints:
                self.config["extra_checkpoint_steps"] = list(self.extra_checkpoints)
        if self.fork_from is not None:
            fork_step = self.replay.fork_step if self.replay is not None else self.decay_start
            self.config["fork"] = {"source": str(self.fork_from.resolve()), "step": fork_step}
        if self.warmup_steps is not None:
            self.config.update(warmup_steps=self.warmup_steps, schedule=self.lr_schedule.to_dict())
        if self.extra_checkpoints:
            self.config["extra_checkpoint_steps"] = list(self.extra_checkpoints)
        if getattr(args, "save_decay_fork", False):
            self.config["fork_checkpoint_steps"] = list(self.fork_checkpoints)
        if self.extend_from is not None:
            name = self.extend_from.stem
            if not name.startswith("step-") or not name[5:].isdigit():
                raise ValueError("Extension checkpoint must be named step-<step>.pt")
            self.config["fork"] = {"source": str(self.extend_from.resolve()), "step": int(name[5:])}
        requested_policy = getattr(args, "eval_policy", None)
        self.eval_policy = requested_policy or (recorded.get("eval_policy") if args.resume else POLICY)
        self.flock_eval = self.eval_policy in {POLICY, DEV_POLICY}
        self.eval_queue = "dev-eval" if self.eval_policy == DEV_POLICY else "flock-eval"
        self.eval_final_only = getattr(args, "eval_final_only", False)
        if self.eval_final_only:
            self.config["eval_final_only"] = True
        self.checkpoint_every = (
            getattr(args, "checkpoint_every", None) or recorded.get("checkpoint_every", CHECKPOINT_EVERY)
        )
        if self.flock_eval:
            self.config.pop("validation")
            self.config.update(eval_policy=self.eval_policy, checkpoint_every=self.checkpoint_every)
        self.checkpoint = args.run_dir / "latest.pt"
        self.progress = TrainingProgress()
        self.started = time.monotonic()

    @contextmanager
    def batches(self, runtime):
        self.runtime = runtime
        if runtime.world_size != WORLD_SIZE:
            raise RuntimeError("Run with torchrun and eight GPUs")
        self.saved = None
        cursor = (0, 0, 0)
        if self.extend_from is not None and not self.args.resume:
            self.saved = torch.load(self.extend_from, map_location="cpu", weights_only=True)
            step = self.config["fork"]["step"]
            validate_extension(self.saved, self.config, step)
            self.progress = TrainingProgress(step, self.saved["tokens"])
            cursor = self.saved["cursor"]
        elif self.args.resume or self.fork_from is not None:
            is_fork = not self.args.resume
            checkpoint = self.checkpoint
            if is_fork:
                checkpoint = self.fork_from / "latest.pt"
                if self.replay is not None:
                    checkpoint = self.fork_from / "forks" / f"step-{self.replay.fork_step:09d}.pt"
            self.saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            requested = self.config.copy()
            if is_fork:
                fork = requested.pop("fork")
                requested.pop("weight_decay_schedule", None)
                requested["schedule"] = SCHEDULE.to_dict()
                if self.replay is not None:
                    all_fresh = ReplayPlan(
                        "t0", self.schedule_steps, self.replay.warmup_steps, self.decay_start,
                    )
                    requested["replay"] = all_fresh.metadata(TOKENS_PER_STEP)
                    requested["extra_checkpoint_steps"] = list(all_fresh.milestones)
                    if self.saved["cursor"] != (0, fork["step"] * GLOBAL_BATCH, 0):
                        raise ValueError("Replay fork must resume the matching fresh cursor")
                if (self.saved["step"] != fork["step"]
                        or self.saved["tokens"] != fork["step"] * TOKENS_PER_STEP
                        or self.saved["scheduler"]["update"] != fork["step"] + 1):
                    raise ValueError("Fork checkpoint is not at the configured WSD boundary")
            if (self.replay is not None and "replay" not in self.saved["config"]
                    and (is_fork or self.replay.treatment == "t0")):
                # The first all-fresh segment was started before replay accounting was added.
                requested.pop("replay", None)
                requested.pop("extra_checkpoint_steps", None)
            validate_resume_config(
                self.saved["config"], requested,
                migrate_to_fa3=getattr(self.args, "migrate_to_fa3", False),
            )
            step = self.saved["step"]
            self.progress = TrainingProgress(step, self.saved.get("tokens", step * TOKENS_PER_STEP))
            cursor = self.saved["cursor"]
        if self.progress.step >= self.limit:
            raise ValueError(f"Checkpoint is already at step {self.progress.step}, requested stop {self.limit}")

        source = None
        if runtime.is_main:
            if not self.args.resume:
                self.args.run_dir.mkdir(parents=False, exist_ok=False)
                (self.args.run_dir / "config.json").write_text(json.dumps(self.config, indent=2) + "\n")
            source = self.make_source(cursor)

        self.stream = DistributedBatches(runtime, source, trace=self.limit < self.schedule_steps)
        try:
            yield self.stream.take(self.limit - self.progress.step)
        except BaseException:
            if runtime.is_main:
                self.stream.close(wait=False)
                completed = self.progress.step + self.stream.completed_batches
                print(f"STOP step={completed} tokens={completed * TOKENS_PER_STEP}", flush=True)
            traceback.print_exc()
            raise
        else:
            self.stream.close()

    def make_source(self, cursor):
        dclm, paloma = open_sources()
        self.tokenizer = load_tokenizer()
        index, self.validation = paloma_data(paloma)
        print(f"READY dclm_version={dclm.version} paloma_version={paloma.version} "
              f"decontamination_hashes={len(index)} startup_seconds={time.monotonic() - self.started:.2f}",
              flush=True)
        return packed_batches(encoded_documents(dclm, self.tokenizer, index, cursor), cursor=cursor)

    def prepare(self, runtime, model, trainer):
        self.model = model
        self.trainer = trainer
        if self.saved is not None:
            model.load_state_dict(self.saved["model"])
            for optimizer, state in zip(trainer.optimizer.optimizers, self.saved["optimizers"], strict=True):
                optimizer.load_state_dict(state)
            trainer.lr_scheduler.load_state_dict(
                self.saved.get("scheduler", {"update": self.progress.step + 1}),
            )
            rng = self.saved["rng"][runtime.rank]
            torch.set_rng_state(rng["cpu"])
            torch.cuda.set_rng_state(rng["cuda"])
            if runtime.is_main and (expected := self.saved.get("next_hash")):
                if self.replay is not None and self.fork_from is not None and not self.args.resume:
                    _, row, _ = self.saved["cursor"]
                    next_windows = self.packed_pool.read(range(row, row + GLOBAL_BATCH)).astype(np.int32, copy=False)
                else:
                    next_windows, _ = self.stream.peek()
                if hashlib.sha256(next_windows.tobytes()).hexdigest() != expected:
                    raise RuntimeError("Restored stream disagrees with the first batch after the checkpoint")
                print(f"RESUME batch_hash={expected} lr={learning_rates(trainer.optimizer)}", flush=True)
            if runtime.is_main and self.args.resume:
                if self.progress.step in self.fork_checkpoints:
                    self.retain_fork(self.progress.step)
                if self.flock_eval and (not self.eval_final_only or self.progress.step == self.schedule_steps) and (
                        self.eval_policy == POLICY or self.progress.step % self.checkpoint_every == 0
                        or self.progress.step in self.extra_checkpoints or self.progress.step == self.limit):
                    self.enqueue_eval(self.saved)
                if self.saved["config"] != self.config:
                    previous = self.saved["config"]
                    write_eval_json(self.args.run_dir / "config.json", self.config)
                    if previous["attention"] != self.config["attention"]:
                        print(f"MIGRATION attention={previous['attention']} -> {self.config['attention']} "
                              f"torch={previous['torch']} -> {self.config['torch']}", flush=True)
                    elif self.replay is not None:
                        print(f"REPLAY accounting treatment={self.replay.treatment}", flush=True)
            self.saved = None

        if self.hold_lr:
            decay_schedule = build_wsd_scheduler(
                CombinedOptimizer([]), config=SCHEDULE, total_steps=self.schedule_steps,
            )
            trainer.optimizer.weight_decay_factor = lambda: decay_schedule.factor_at(trainer.lr_scheduler.update)

        if runtime.is_main:
            trainer.logger = RunLogger(self.args.run_dir / "metrics.jsonl", trainer, self.replay)
            if self.args.resume or self.fork_from is not None or self.extend_from is not None:
                trainer.logger.discard_after(self.progress.step)
                print(f"RESUME step={self.progress.step} tokens={self.progress.tokens} "
                      f"lr={learning_rates(trainer.optimizer)}", flush=True)
                if self.flock_eval and (job_id := os.environ.get("SLURM_JOB_ID")):
                    (self.args.run_dir / f".resume-{job_id}.ready").touch()
        self.initial_weight = model.model.layers[0].self_attn.q_proj.weight.detach().clone()
        self.training_started = time.monotonic()
        return self.progress

    def retain_fork(self, step):
        path = self.args.run_dir / "forks" / f"step-{step:09d}.pt"
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            os.link(self.checkpoint, path)
        elif not path.samefile(self.checkpoint):
            raise ValueError(f"Fork checkpoint already references a different snapshot: {path}")

    def enqueue_eval(self, saved):
        if self.eval_policy == DEV_POLICY:
            enqueue(self.args.run_dir, saved, queue_name=self.eval_queue)
        else:
            enqueue(self.args.run_dir, saved)

    def after_step(self, progress):
        step = progress.step
        final_step = step == self.limit
        if final_step:
            if torch.equal(self.initial_weight, self.model.model.layers[0].self_attn.q_proj.weight):
                raise RuntimeError("Training did not complete real parameter updates")
            torch.cuda.synchronize()
            if self.runtime.is_main:
                duration = time.monotonic() - self.training_started
                trained_tokens = progress.tokens - self.progress.tokens
                print(f"SEGMENT start={self.progress.step} end={step} seconds={duration:.3f} "
                      f"tokens_per_second={trained_tokens / duration:.0f} "
                      f"stream_wait_seconds={self.stream.read_wait_seconds:.3f} "
                      f"first_batch={self.stream.first_hash} last_batch={self.stream.last_hash}", flush=True)

        evaluate_step = final_step or step % self.checkpoint_every == 0 or step in self.extra_checkpoints
        if not evaluate_step and step not in self.fork_checkpoints:
            return None

        save_checkpoint(
            self.checkpoint, model=self.model, trainer=self.trainer, runtime=self.runtime,
            config=self.config, progress=progress, batches=self.stream,
            trace_next=step < self.schedule_steps and (self.replay is not None or step in self.fork_checkpoints
                                                       or self.config.get("data_input") == "flock_stream"),
        )
        if self.runtime.is_main and step in self.fork_checkpoints:
            self.retain_fork(step)
        if self.flock_eval:
            if self.runtime.is_main and evaluate_step and (
                    not self.eval_final_only or step == self.schedule_steps):
                saved = torch.load(self.checkpoint, map_location="cpu", weights_only=True, mmap=True)
                self.enqueue_eval(saved)
            return None
        metrics = (
            evaluate(self.model, self.tokenizer, self.validation, self.runtime.device)
            if self.runtime.is_main else None
        )
        dist.barrier()
        return metrics

    def run(self):
        config = RunConfig(
            model=self.model_config, train_data=None,
            training=TrainingConfig(self.optimizer_config, logging_steps=100, precision="bf16", max_grad_norm=1.0),
            schedule=self.lr_schedule, batch_size=GLOBAL_BATCH // WORLD_SIZE, device="cuda",
            seed=self.seed, compile_scope="objective", attention_implementation=self.args.attention,
        )
        optimizer_factory = (
            build_legacy_optimizer if self.legacy_optimizer
            else partial(build_optimizer, model_config=config.model, adam_lr=self.adam_lr)
        )
        result = train(config, hooks=RunHooks(
            batches=self.batches, build_model=build_model, build_optimizer=optimizer_factory,
            prepare=self.prepare, after_step=self.after_step, schedule_steps=self.schedule_steps,
        ))
        self.finalize(result)

    def finalize(self, result):
        if result.state.global_step != self.limit:
            raise RuntimeError("Training did not reach the requested endpoint")
        if self.runtime.is_main and self.flock_eval:
            self.finish_flock_training(self.limit)
        elif self.runtime.is_main and self.limit == self.schedule_steps:
            os.replace(self.checkpoint, self.args.run_dir / "final.pt")
            print(f"COMPLETE steps={self.limit} tokens={self.limit * TOKENS_PER_STEP}", flush=True)

    def finish_flock_training(self, step):
        if step == self.schedule_steps:
            final = self.args.run_dir / "final.pt"
            if not final.exists():
                os.link(self.checkpoint, final)
            if not final.samefile(self.checkpoint):
                raise RuntimeError("Existing final checkpoint differs from latest checkpoint")
        done = {"step": step, "tokens": step * TOKENS_PER_STEP}
        if self.replay is not None:
            done.update(self.replay.token_counts(step, TOKENS_PER_STEP))
        if self.config.get("data_input") == "flock_stream":
            done["source_tokens"] = dict(zip(self.config["stream_groups"], self.stream.cursor["counts"], strict=True))
        queue = self.args.run_dir / self.eval_queue
        queue.mkdir(exist_ok=True)
        write_eval_json(queue / "training-done.json", done)


class PackedLanceRun(DCLMRun):
    """Train once through an already decontaminated and packed token dataset."""

    def __init__(self, args):
        path = args.packed_lance.resolve()
        manifest_bytes = path.read_bytes()
        manifest = json.loads(manifest_bytes)
        self.window_count = manifest["window_count"]
        full, tail = divmod(manifest["target_tokens"], SEQ_LEN)
        if (manifest["seq_len"] != SEQ_LEN or self.window_count != full
                or manifest["tail_tokens"] != tail):
            raise ValueError("Packed Lance manifest has inconsistent token counts or sequence length")
        if manifest["tokenizer"] != {"repo": TOKENIZER, "revision": TOKENIZER_REV, "bos": BOS, "eos": EOS}:
            raise ValueError("Packed Lance tokenizer does not match the 150M baseline")
        size = getattr(args, "model_size", "150m")
        model = MODEL_SIZES[size]
        custom_lr = getattr(args, "muon_lr", None)
        optimizer = OPTIMIZER if custom_lr is None else replace(OPTIMIZER, lr=custom_lr)
        adam_lr = None
        if custom_lr is not None:
            reference_lr = muon_reference_lr(optimizer.lr, MODEL, "q_proj")
            # Tied embeddings (fixed vocab) and RMSNorm have one growing axis.
            # MuAdamW leaves their LR at the reference width's peak value.
            adam_lr = optimizer.adam_lr_multiplier * reference_lr
        schedule_steps = self.window_count // GLOBAL_BATCH
        if (budget := getattr(args, "max_train_tokens", None)) is not None:
            if not TOKENS_PER_STEP <= budget <= manifest["target_tokens"]:
                raise ValueError("Training token budget must fit at least one batch and the packed dataset")
            schedule_steps = budget // TOKENS_PER_STEP
        super().__init__(args, schedule_steps=schedule_steps,
                         model_config=model, optimizer_config=optimizer, adam_lr=adam_lr)
        if adam_lr is not None:
            self.config["adamw_mup"] = {
                "reference_width": MODEL.d_model, "reference_projection": "q_proj",
                "reference_adjusted_muon_lr": reference_lr,
                "lr_width_exponent": 0, "peak_lr": adam_lr,
            }
        if size != "150m" or adam_lr is not None:
            self.config["model_size"] = size
        self.config.pop("dclm")
        self.config.update(
            recipe=manifest["dataset"], dataset=[str(path.parent / "windows.lance"), DATASET_VERSION],
            recipe_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
            packed_tokens_sha256=manifest["tokens_sha256"], dataset_order="packed",
        )

    def make_source(self, cursor):
        from upwash.core.lance_windows import LanceWindows

        path, version = self.config["dataset"]
        pool = LanceWindows(path, version=version)
        if len(pool) != self.window_count or pool.seq_len != SEQ_LEN:
            raise ValueError("Lance windows disagree with the pinned manifest")
        print(f"READY packed_lance={path} version={pool.version} windows={len(pool)} "
              f"steps={self.schedule_steps} tokens={self.config['planned_tokens']} "
              f"startup_seconds={time.monotonic() - self.started:.2f}", flush=True)
        self.packed_pool = pool
        if self.replay is not None and self.replay.replay_steps:
            return replay_lance_batches(pool, cursor=cursor, plan=self.replay)
        return lance_batches(pool, cursor=cursor)


class FlockStreamRun(DCLMRun):
    """Train a validation-only recipe directly from pinned Flock text tables."""

    def __init__(self, args):
        from scripts.paloma_flock_stream import SOURCES, source_pins
        from scripts.paloma_mixture import apportion

        manifest_bytes = args.flock_stream.read_bytes()
        self.manifest = json.loads(manifest_bytes)
        if (self.manifest["sources"] != source_pins()
                or self.manifest["mixture_group_order"] != list(SOURCES)
                or len(self.manifest["weights"]) != len(SOURCES)):
            raise ValueError("Flock stream sources do not match the pinned study catalog")
        steps = args.max_train_tokens // TOKENS_PER_STEP
        quotas = apportion(TOKENS_PER_STEP, self.manifest["weights"])
        if (min(quotas) <= 0 or any(count * steps > cap for count, cap in
                                    zip(quotas, self.manifest["estimated_caps"], strict=True))):
            raise ValueError("Requested stream budget exceeds the estimated source capacity")
        optimizer = replace(OPTIMIZER, lr=args.muon_lr)
        adam_lr = optimizer.adam_lr_multiplier * muon_reference_lr(optimizer.lr, MODEL, "q_proj")
        super().__init__(args, schedule_steps=steps, model_config=MODEL_SIZES[args.model_size],
                         optimizer_config=optimizer, adam_lr=adam_lr)
        self.config.pop("dclm")
        self.config.update(
            recipe=self.manifest["mixture_id"], model_size=args.model_size, data_input="flock_stream",
            dataset=self.manifest["sources"], dataset_order="stream",
            recipe_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
            stream_groups=list(SOURCES), stream_batch_quotas=quotas,
        )
        self.capture_replay = getattr(args, "stream_capture_replay", 0)
        self.capture_start = self.capture_prefix = 0
        if self.capture_replay:
            if self.extend_from is not None:
                prior = json.loads((self.extend_from.parent.parent / "config.json").read_text())
                self.capture_prefix = prior["stream_replay_capture"]
                self.capture_start = self.config["fork"]["step"]
                self.config.update(stream_replay_start=self.capture_start, stream_replay_prefix=self.capture_prefix)
            minimum = self.capture_start + 1 if self.capture_prefix else self.capture_replay * SOURCE_STRIDE
            if not self.extra_checkpoints or not all(
                    minimum <= step <= self.decay_start for step in self.extra_checkpoints):
                raise ValueError("Replay cache must be complete at each stable trunk checkpoint")
            if self.capture_start + (self.capture_replay - self.capture_prefix) * SOURCE_STRIDE > self.limit:
                raise ValueError("The extended replay cache would not finish before the end of the stable trunk")
            self.fork_checkpoints = self.extra_checkpoints
            self.config.update(stream_replay_capture=self.capture_replay,
                               fork_checkpoint_steps=list(self.fork_checkpoints))
        elif getattr(args, "stream_tail_replay", False):
            self.replay = ReplayPlan("t4", steps, self.warmup_steps, self.decay_start)
            self.config["replay"] = self.replay.metadata(TOKENS_PER_STEP)
            parent_config = json.loads((self.extend_from.parent.parent / "config.json").read_text())
            if parent_config.get("stream_replay_prefix"):
                self.config["replay"]["cache_capture_start"] = parent_config["stream_replay_start"]
                self.config["replay"]["cache_prefix_batches"] = parent_config["stream_replay_prefix"]

    def make_source(self, cursor):
        from scripts.paloma_flock_stream import ReplayBatches, make_stream, valid_cursor

        parent = None
        step = self.progress.step
        fresh = self.progress.tokens
        if self.replay is not None:
            fresh = self.replay.token_counts(step, TOKENS_PER_STEP)["fresh_tokens"]
        if self.saved is not None:
            if not valid_cursor(cursor, fresh // TOKENS_PER_STEP, fresh, self.config["stream_batch_quotas"]):
                raise ValueError("Invalid Flock stream checkpoint cursor")
            if self.extend_from is not None and not self.args.resume:
                parent = self.extend_from.parent.parent / "stream-hashes.bin"
        state = cursor if self.saved is not None else None
        source = make_stream(self.manifest, state, self.args.run_dir, parent=parent)
        if self.capture_replay or self.replay is not None:
            cache_root = self.extend_from.parent.parent if self.replay is not None else self.args.run_dir
            cache_path = cache_root / "stream-replay.bin"
            if self.capture_prefix and not self.args.resume:
                shutil.copyfile(self.extend_from.parent.parent / cache_path.name, cache_path)
            return ReplayBatches(source, cache_path, step=step, cursor=state, capture=self.capture_replay,
                                 plan=self.replay, capture_start=self.capture_start, capture_prefix=self.capture_prefix)
        return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id")
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--max-train-tokens", type=int, help="Full schedule horizon in tokens for a packed run.")
    parser.add_argument("--hold-lr", action="store_true", help="Keep peak LR after warmup while decaying weight decay.")
    parser.add_argument("--replay-treatment", choices=TREATMENTS)
    parser.add_argument("--eval-policy", choices=(POLICY, DEV_POLICY))
    parser.add_argument("--eval-final-only", action="store_true")
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--checkpoint-step", type=int, action="append", default=[])
    parser.add_argument("--save-decay-fork", action="store_true")
    parser.add_argument("--extend-from", type=Path, help="Resume a dev run at its retained pre-decay checkpoint.")
    replay_stream = parser.add_mutually_exclusive_group()
    replay_stream.add_argument("--stream-capture-replay", type=int, default=0)
    replay_stream.add_argument("--stream-tail-replay", action="store_true")
    parser.add_argument("--fork-from", type=Path, help="Parent run directory with a checkpoint at the WSD decay boundary.")
    data = parser.add_mutually_exclusive_group()
    data.add_argument("--packed-lance", type=Path, help="Published packed dataset manifest.json")
    data.add_argument("--flock-stream", type=Path, help="Pinned read-only Flock streaming manifest")
    parser.add_argument("--model-size", choices=MODEL_SIZES, default="150m")
    parser.add_argument("--muon-lr", type=float, help="Base Muon learning rate for a packed dataset run")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--migrate-to-fa3", action="store_true",
                        help="Resume an FA4 checkpoint on FA3 with the same training recipe.")
    parser.add_argument("--checkpoint-every", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--eval-checkpoint", type=Path, help="Run local Paloma validation on saved weights.")
    parser.add_argument("--attention", choices=["upwash_fa3", "flash_attention_4", "sdpa"])
    args = parser.parse_args()
    stream_branch = args.stream_capture_replay > 0 or args.stream_tail_replay
    if (args.stream_capture_replay < 0 or (stream_branch and (
            args.flock_stream is None or args.warmup_steps is None or not args.eval_final_only
            or (args.stream_tail_replay and args.extend_from is None)
    ))):
        parser.error("Stream replay requires a pinned stream, terminal-only dev scoring and a stable trunk for T4")
    if args.flock_stream is not None and (
        args.eval_policy != DEV_POLICY or args.max_train_tokens is None
        or args.max_train_tokens < TOKENS_PER_STEP or args.muon_lr is None
        or args.fork_from is not None or args.replay_treatment is not None or args.hold_lr or args.preflight
        or args.model_size not in (("150m", "750m", "1b") if stream_branch else ("150m", "750m"))
    ):
        parser.error("--flock-stream requires a dev recipe with an explicit horizon, learning rate and supported model size")
    if args.packed_lance is None and args.flock_stream is None and (
        args.model_size != "150m" or args.muon_lr is not None
        or args.max_train_tokens is not None or args.hold_lr or args.fork_from is not None
        or args.replay_treatment is not None
    ):
        parser.error("Training recipe overrides require --packed-lance")
    if args.eval_final_only and not stream_branch and (args.stop_after is not None or args.eval_policy == DEV_POLICY):
        parser.error("--eval-final-only requires the full official horizon")
    if args.warmup_steps is not None and (args.warmup_steps < 0 or args.hold_lr or args.replay_treatment):
        parser.error("--warmup-steps requires a nonnegative step count with standard WSD")
    if args.extend_from is not None and (
        args.fork_from is not None or args.eval_policy != DEV_POLICY or args.replay_treatment
        or args.warmup_steps is None
    ):
        parser.error("--extend-from requires a dev run with explicit warmup steps")
    if args.replay_treatment is not None:
        if args.model_size != "150m" or args.hold_lr:
            parser.error("Replay treatments require the 150M model with WSD")
        if (args.fork_from is not None) != (args.replay_treatment in {"t3", "t4"}):
            parser.error("Only T3 and T4 require a T0 fork checkpoint")
    if args.fork_from is not None and (args.preflight or args.eval_checkpoint is not None):
        parser.error("--fork-from requires training mode")
    if args.eval_checkpoint is not None:
        print(json.dumps(evaluate_checkpoint(args.eval_checkpoint, attention=args.attention), allow_nan=False))
        return
    if args.preflight and args.packed_lance is None:
        dclm, paloma = open_sources()
        tokenizer = load_tokenizer()
        for dataset in (dclm, paloma):
            preview = next(dataset.to_batches(columns=["text"], batch_size=1))
            print(f"OPEN {dataset.uri} version={dataset.version} schema={dataset.schema.names} "
                  f"preview_tokens={len(tokenizer.encode(preview.column(0)[0].as_py()).ids)}")
        return
    if args.preflight:
        if args.resume:
            parser.error("--preflight cannot resume training")
        args.run_dir = ROOT
    else:
        if not args.run_id or Path(args.run_id).name != args.run_id or args.run_id in {".", ".."}:
            parser.error("--run-id must be a single directory name")
        args.run_dir = ROOT / "runs" / args.run_id
    if args.checkpoint_every is not None and args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be positive")
    args.attention = args.attention or "upwash_fa3"
    if args.migrate_to_fa3 and (not args.resume or args.attention != "upwash_fa3"):
        parser.error("--migrate-to-fa3 requires --resume and upwash_fa3 attention")
    if args.flock_stream is not None:
        run = FlockStreamRun(args)
    elif args.packed_lance is not None:
        run = PackedLanceRun(args)
    else:
        run = DCLMRun(args)
    if args.preflight:
        first, first_cursor = next(run.make_source((0, 0, 0)))
        start = (run.schedule_steps - 1) * GLOBAL_BATCH
        last, last_cursor = next(run.make_source((0, start, 0)))
        print(f"PACKED_PREFLIGHT first_shape={first.shape} first_cursor={first_cursor} "
              f"last_shape={last.shape} last_cursor={last_cursor}", flush=True)
        return
    run.run()


if __name__ == "__main__":
    main()
