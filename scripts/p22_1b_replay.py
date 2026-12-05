"""Run the p22 T4 branches from a shared stable checkpoint on GB200."""

import argparse
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from scripts.flock_checkpoints import digest, read, write
from scripts.paloma_mixture_promote import record

WORK = Path("/work/asciibase64/upwash")
RUNS = WORK / "dclm-150m/runs"
STUDY = WORK / "paloma-flock-bpb1-20261130"
ROOT = WORK / "p22-1b-replay-20261201"
MANIFEST = STUDY / "recipes/p22-stream.json"
BATCH = 131072
WARMUP = 76
DECAY = 0.4
GROUP = "paloma-p22-1b-replay-20261201"
TRUNK = f"{GROUP}-trunk"
TRUNK_PARENT = None
DEV_LIMITS = {"a": 1.036, "b": 1.076}
TRAIN_DEADLINE = datetime(2026, 12, 1, 21, 59, tzinfo=ZoneInfo("Asia/Taipei")).timestamp()


@dataclass(frozen=True)
class Branch:
    label: str
    steps: int

    @property
    def fork_step(self):
        return self.steps - int(self.steps * DECAY)

    @property
    def run_id(self):
        return f"{GROUP}-{self.label}"

    @property
    def run_dir(self):
        return RUNS / self.run_id

    @property
    def snapshot(self):
        return self.run_dir / "dev-eval" / f"step-{self.steps:09d}"


def branches_for(budgets):
    return tuple(Branch(f"{millions // 1000}p{millions % 1000 // 100}b", millions * 10**6 // BATCH)
                 for millions in budgets)


BRANCHES = branches_for((5000, 5200, 5400, 5500, 5600))


def continuation():
    global ROOT, GROUP, TRUNK, TRUNK_PARENT, BRANCHES
    TRUNK_PARENT = fork_path(TRUNK, BRANCHES[-1])
    ROOT = WORK / "p22-1b-replay-extended-20261201"
    GROUP += "-extended"
    TRUNK = f"{GROUP}-trunk"
    BRANCHES = branches_for((5800, 6000, 6200))


def allocation():
    nodes = subprocess.check_output(["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]],
                                    text=True).splitlines()
    return list(zip(nodes[::2], nodes[1::2], strict=True))


def train_command(nodes, label, steps, *, warmup=WARMUP):
    job = int(os.environ["SLURM_JOB_ID"])
    port = 20000 + job % 20000
    script = r'''
        host=$1
        port=$2
        shift 2
        if [[ "$SLURM_PROCID" == 0 ]]; then
            printf 'SLURM_STEP=%s.%s\n' "$SLURM_JOB_ID" "$SLURM_STEP_ID"
        fi
        printf 'TORCHRUN node=%s rank=%s master=%s:%s\n' "$(hostname)" "$SLURM_PROCID" "$host" "$port"
        exec "$UPWASH_PYTHON" -m torch.distributed.run --nnodes=2 --nproc-per-node=4 \
           --node-rank="$SLURM_PROCID" --master-addr="$host" --master-port="$port" \
           -m scripts.train_dclm_150m "$@"
    '''
    return ["srun", "--exact", "--nodes=2", "--ntasks=2", "--ntasks-per-node=1", "--gpus-per-node=4",
            "--cpus-per-task=16", "--mem=128G", "--kill-on-bad-exit=1", "--nodelist=" + ",".join(nodes),
            "bash", "-c", script, "torchrun", nodes[0], str(port),
            "--run-id", label, "--model-size", "1b", "--flock-stream", str(MANIFEST),
            "--max-train-tokens", str(steps * BATCH), "--muon-lr", "0.003", "--warmup-steps", str(warmup),
            "--seed", "42", "--eval-policy", "paloma-validation", "--eval-final-only",
            "--attention", "flash_attention_4"]


def fork_path(trunk, branch):
    return RUNS / trunk / "forks" / f"step-{branch.fork_step:09d}.pt"


def trunk_args(branches):
    return ["--stream-capture-replay", str(branches[-1].steps // 10),
            "--stop-after", str(branches[-1].fork_step),
            *(arg for branch in branches for arg in ("--checkpoint-step", str(branch.fork_step)))]


def branch_args(trunk, branch):
    return ["--stream-tail-replay", "--extend-from", str(fork_path(trunk, branch))]


def smoke(nodes):
    (slot,) = nodes
    tag = f"{GROUP}-smoke-{os.environ['SLURM_JOB_ID']}"
    trunk = f"{tag}-trunk"
    short = Branch("smoke-short", 100)
    long = Branch("smoke-long", 120)
    subprocess.run([*train_command(slot, trunk, long.steps, warmup=8), *trunk_args((short, long))], check=True)
    label = f"{tag}-branch"
    command = [*train_command(slot, label, short.steps, warmup=8), *branch_args(trunk, short)]
    subprocess.run([*command, "--stop-after", "95"], check=True)
    subprocess.run([*command, "--resume"], check=True)
    done = read(RUNS / label / "dev-eval/training-done.json")
    if (done["fresh_tokens"], done["replay_tokens"], sum(done["source_tokens"].values())) != (
        90 * BATCH, 10 * BATCH, 90 * BATCH
    ):
        raise RuntimeError("Stream T4 smoke token accounting differs")
    print(f"SMOKE verified {done}", flush=True)


def prepare():
    for directory in ("", "recipes", "logs", "stopped"):
        (ROOT / directory).mkdir(parents=True, exist_ok=True)
    record(ROOT / "dev.json", read(STUDY / "dev.json"))
    common = {"model_size": "1b", "manifest": str(MANIFEST), "mixture": "p22"}
    record(ROOT / "recipes/trunk-run.json",
           {**common, "run_id": TRUNK, "role": "stable-trunk", "folds": [],
            "stop": BRANCHES[-1].fork_step})
    for branch in BRANCHES:
        record(ROOT / "recipes" / f"{branch.label}-run.json",
               {**common, "run_id": branch.run_id, "role": "t4-branch", "folds": ["a", "b"],
                "budget": branch.steps * BATCH, "fork_step": branch.fork_step})
    record(ROOT / "plan.json", {"dataset_sha256": digest(MANIFEST), "dev_sha256": digest(ROOT / "dev.json"),
                              "parent_checkpoint": str(TRUNK_PARENT) if TRUNK_PARENT else None,
                              "dev_limits": DEV_LIMITS, "training_deadline": TRAIN_DEADLINE,
                              "threshold_bpb": 1.0, "model_size": "1b", "gpu_slots": 3,
                              "branches": [{"run_id": branch.run_id, "steps": branch.steps,
                                            "fork_step": branch.fork_step,
                                            "fresh_tokens": (branch.steps - branch.steps // 10) * BATCH}
                                           for branch in BRANCHES]})


def training_done(name):
    return RUNS / name / "dev-eval/training-done.json"


def score(branch):
    from scripts.paloma_mixture_dev import score_snapshot

    print(f"SLURM_STEP={os.environ['SLURM_JOB_ID']}.{os.environ['SLURM_STEP_ID']}", flush=True)
    for fold in DEV_LIMITS:
        score_snapshot(branch.snapshot, ROOT / "dev.json", fold)


def branch_scores(branch):
    files = {fold: branch.snapshot / f"dev-{fold}.json" for fold in DEV_LIMITS}
    if not all(path.is_file() for path in files.values()):
        return None
    checkpoint = read(branch.snapshot / "checkpoint.json")
    dev_sha = digest(ROOT / "dev.json")
    scores = {fold: read(path) for fold, path in files.items()}
    for fold, value in scores.items():
        if (value["checkpoint_sha256"] != checkpoint["sha256"] or value["dev_sha256"] != dev_sha
                or value["step"] != branch.steps or value["tokens"] != branch.steps * BATCH
                or value["fold"] != fold):
            raise ValueError(f"Unexpected dev score provenance for {branch.run_id}/{fold}")
    return {fold: value["macro_bpb"] for fold, value in scores.items()}


def qualifies(scores):
    return all(scores[fold] <= bound for fold, bound in DEV_LIMITS.items())


@dataclass
class Work:
    name: str
    phase: str
    process: subprocess.Popen
    log: Path


def launch(slot, name, phase, attempt, *, branch=None):
    if phase == "score":
        command = ["srun", "--exact", "--nodes=1", "--ntasks=1", "--gpus-per-node=1", "--mem=32G",
                   "--cpus-per-task=8", f"--nodelist={slot[0]}", sys.executable, "-m",
                   "scripts.p22_1b_replay", "score", branch.label]
        if TRUNK_PARENT:
            command.append("--continuation")
    else:
        directory = RUNS / name
        steps = BRANCHES[-1].steps if phase == "trunk" else branch.steps
        command = train_command(slot, name, steps)
        command += trunk_args(BRANCHES) if phase == "trunk" else branch_args(TRUNK, branch)
        if phase == "trunk" and TRUNK_PARENT:
            command.extend(("--extend-from", str(TRUNK_PARENT)))
        if (directory / "latest.pt").is_file():
            command.append("--resume")
        elif directory.exists():
            archive = ROOT / "failed"
            archive.mkdir(exist_ok=True)
            directory.rename(archive / f"{name}-{time.time_ns()}")
    log = ROOT / "logs" / f"{name}-{phase}-{os.environ['SLURM_JOB_ID']}-{attempt}.out"
    with log.open("ab") as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    print(f"START {phase} {name} nodes={','.join(slot)} attempt={attempt} log={log}", flush=True)
    return Work(name, phase, process, log)


def note_stop(name, reason):
    record(ROOT / "stopped" / f"{name}.json", {"train/stop_reason": reason})


def cancel(work):
    if work.process.poll() is not None:
        return
    steps = re.findall(r"^SLURM_STEP=(\d+\.\d+)$", work.log.read_text(errors="replace"), re.MULTILINE)
    if steps:
        subprocess.run(["scancel", steps[-1]], check=False)
    else:
        with suppress(ProcessLookupError):
            work.process.terminate()
    try:
        work.process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        work.process.kill()
        work.process.wait()


def publish_selection(results, stopped):
    if not results:
        write(ROOT / "sweep-stopped.json", {"reason": "No scored checkpoint", "stopped": sorted(stopped)})
        raise RuntimeError("The sweep did not reach a scored checkpoint")
    passing = [branch for branch, scores in results.items() if qualifies(scores)]
    winner = min(passing, key=lambda branch: branch.steps) if passing else min(
        results, key=lambda branch: sum(results[branch].values()))
    selection = {"selected": winner.run_id, "snapshot": str(winner.snapshot), "dev_limits": DEV_LIMITS,
                 "dev_gate_passed": bool(passing), "scores": {branch.label: value for branch, value in results.items()},
                 "stopped": sorted(stopped)}
    record(ROOT / "final-1b.json", selection)
    receipt = ROOT / "evaluation-job.json"
    if receipt.is_file():
        return
    run_id = f"{winner.run_id}-test"
    command = ["sbatch", "--parsable", "--job-name=p22-1b-paloma-test", "--time=02:00:00",
               f"--dependency=afterok:{os.environ['SLURM_JOB_ID']}", "--kill-on-invalid-dep=yes",
               "scripts/eval_paloma_flock_snapshot.sbatch", str(winner.snapshot), str(ROOT / "official" / winner.label),
               winner.run_id, run_id, "--oj"]
    job = subprocess.check_output(command, text=True).strip().split(";")[0]
    record(receipt, {"job": job, "run_id": run_id, "command": command})
    print(f"SELECTED {winner.run_id} official_eval={job}", flush=True)


def sweep(slots):
    if len(slots) != 3:
        raise ValueError("The p22 sweep requires six four-GPU nodes")
    prepare()
    running = {}
    attempts = {}
    stopped = {path.stem for path in (ROOT / "stopped").glob("*.json")}
    results = {}

    def start(index, name, phase, branch=None):
        key = (name, phase)
        attempts[key] = attempts.get(key, 0) + 1
        running[index] = launch(slots[index], name, phase, attempts[key], branch=branch)

    def stop(name, reason):
        note_stop(name, reason)
        stopped.add(name)
        for index, work in list(running.items()):
            if work.name == name:
                cancel(running.pop(index))

    try:
        while True:
            for index, work in list(running.items()):
                if (status := work.process.poll()) is None:
                    continue
                del running[index]
                if status and attempts[(work.name, work.phase)] >= 2:
                    stop(work.name, f"{work.phase}_failed_twice")
                elif status:
                    print(f"RETRY {work.phase} {work.name} status={status}", flush=True)
            for branch in BRANCHES:
                if branch not in results and branch.run_id not in stopped and (scores := branch_scores(branch)):
                    results[branch] = scores
                    print(f"DEV {branch.label} {scores} pass={qualifies(scores)}", flush=True)
            qualified = [branch.steps for branch, scores in results.items() if qualifies(scores)]
            shortest = min(qualified, default=float("inf"))
            remaining = []
            for branch in BRANCHES:
                if branch in results or branch.run_id in stopped:
                    continue
                if branch.steps > shortest and TRUNK_PARENT is None:
                    stop(branch.run_id, "shorter_branch_passed_dev")
                elif time.time() >= TRAIN_DEADLINE:
                    stop(branch.run_id, "training_deadline")
                elif TRUNK in stopped and not fork_path(TRUNK, branch).is_file():
                    stop(branch.run_id, "trunk_checkpoint_unavailable")
                else:
                    remaining.append(branch)
            if not remaining:
                if not training_done(TRUNK).is_file() and TRUNK not in stopped:
                    stop(TRUNK, "no_remaining_branches")
                break
            names = {work.name for work in running.values()}
            if (TRUNK not in stopped and TRUNK not in names and not training_done(TRUNK).is_file()
                    and any(not fork_path(TRUNK, branch).is_file() for branch in remaining)):
                if 0 not in running:
                    start(0, TRUNK, "trunk")
            ready = [branch for branch in remaining if branch.run_id not in names
                     and (training_done(branch.run_id).is_file() or fork_path(TRUNK, branch).is_file())]
            for index, branch in zip((i for i in range(len(slots)) if i not in running), ready):
                phase = "score" if training_done(branch.run_id).is_file() else "train"
                start(index, branch.run_id, phase, branch)
            time.sleep(10)
    finally:
        for work in running.values():
            cancel(work)
    publish_selection(results, stopped)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "sweep", "score", "track"))
    parser.add_argument("label", nargs="?")
    parser.add_argument("--continuation", action="store_true")
    args = parser.parse_args()
    if args.continuation:
        continuation()
    if args.action == "smoke":
        smoke(allocation())
    elif args.action == "sweep":
        sweep(allocation())
    elif args.action == "score":
        score(next(branch for branch in BRANCHES if branch.label == args.label))
    else:
        from scripts.paloma_mixture_flock import follow

        while not (ROOT / "plan.json").is_file():
            time.sleep(5)
        follow(ROOT, group=GROUP)


if __name__ == "__main__":
    main()
