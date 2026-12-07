"""Persistent Slurm campaign. Run 'submit' once from the repository root."""
import argparse
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timedelta
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
from threading import Thread
import time
import uuid

from scripts.lab8_recipe import CAMPAIGN, ROOT, TOKENS, WORLD, Recipe, candidates, select, write_json
from scripts.lab8_recipe import ARCHITECTURE_CAMPAIGN
from scripts import lab8_architecture as architecture

LEDGER = CAMPAIGN / "ledger.json"
BATCH = "scripts/lab8.sbatch"
LIVE = {"PENDING","RUNNING","CONFIGURING","COMPLETING","REQUEUED","RESIZING","SUSPENDED"}
INFRA = {"TIMEOUT","PREEMPTED","NODE_FAIL","BOOT_FAIL","REQUEUED"}


def output(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def submit(name, flags, *args):
    cmd = ["sbatch","--parsable","--job-name",name,"--output",str(ROOT/"logs"/"%x-%A_%a.out"),
           *flags,BATCH,*args]
    proc = subprocess.run(cmd, text=True, capture_output=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr.strip())
    number = proc.stdout.strip().split(";")[0]
    if not number.isdigit():
        raise RuntimeError(f"Unexpected sbatch output {proc.stdout!r}")
    return number


def lookup(name):
    start = (datetime.now() - timedelta(days=14)).strftime("%Y-%m-%d")
    rows = output("sacct","-nXP","--starttime",start,"--name",name,"-o","JobID%60,JobName%60")
    ids = {line.split("|")[0].split("_")[0] for line in rows.splitlines() if line.split("|")[1] == name}
    ids.update(output("squeue","-a","--me","-h","-n",name,"-o","%A").splitlines())
    ids = {value.split("_")[0] for value in ids}
    if len(ids) > 1:
        raise RuntimeError(f"Ambiguous Slurm receipt for {name}: {ids}")
    return next(iter(ids), None)


def states(ledger):
    ids = [entry["job"] for entry in ledger["waves"] if entry.get("job")]
    if not ids:
        return {}
    result = {}
    rows = output("sacct","-nXP","--array","-j",",".join(ids),"-o","JobID%80,State%50,ElapsedRaw")
    for row in rows.splitlines():
        job, state, elapsed = row.split("|")[:3]
        result[job] = (state.split()[0].rstrip("+"), int(elapsed or 0))
    # Accounting can briefly lag newly queued or requeued array tasks.
    rows = output("squeue","-rh","-j",",".join(ids),"-o","%i|%T") if not result else None
    if rows:
        for line in rows.splitlines():
            job, state = line.split("|")
            result[job] = (state,0)
    return result


def attempts(ledger, status):
    by_run = defaultdict(list)
    for wave in ledger["waves"]:
        if not wave.get("job"):
            continue
        for index, group in enumerate(wave["groups"]):
            job = f"{wave['job']}_{index}" if len(wave["groups"]) > 1 else wave["job"]
            state, elapsed = status.get(job, ("PENDING",0))
            restart = CAMPAIGN/"interruptions"/job
            if restart.exists():
                prior = json.loads(restart.read_text())["reserved_seconds"]
                elapsed += prior
                if state not in LIVE:
                    state = "PREEMPTED"
            for name in group:
                by_run[name].append((wave["action"],job,state,elapsed))
    return by_run


def group_candidates(items, max_jobs):
    n = min(len(items),max_jobs)
    return [items[i::n] for i in range(n)]


def start_wave(ledger, action, groups, by_run):
    nodes = len(groups[0])
    gpus = WORLD if action == "train" else 1
    hours = {}
    for group in groups:
        for recipe in group:
            previous = by_run[recipe.name]
            hours[recipe.name] = sum(sec * (WORLD if act=="train" else 1) / 3600
                                     for act, _, _, sec in previous)
            write_json(recipe.directory/"recipe.json",asdict(recipe))
    remaining = 768 - max(hours.values())
    # Reserve four GPU-hours for final evaluation on each training candidate.
    allowed = remaining-4 if action == "train" else remaining
    timeouts = max(sum(act == "eval" and state == "TIMEOUT" for act,_,state,_ in by_run[r.name])
                   for group in groups for r in group)
    wall_hours = 24 if action == "train" else 4 * 2 ** min(5,timeouts)
    minutes = min(wall_hours*60, math.floor(allowed*60/gpus))
    if minutes < 1:
        raise ValueError("Candidate exhausted its H200-hour budget")
    name = "m8-" + action + "-" + uuid.uuid4().hex[:10]
    groups = [[recipe.name for recipe in group] for group in groups]
    wave = {"name":name,"action":action,"groups":groups,"hours":hours,"job":None,
            "requested_minutes":minutes}
    manifest = CAMPAIGN/"waves"/f"{name}.json"
    write_json(manifest,wave)
    # The ledger bills and retries each allocation. Keep retries under distinct Slurm IDs.
    flags = ["--no-requeue","--nodes",str(nodes),"--ntasks-per-node=1",f"--gpus-per-node={gpus}",
             "--cpus-per-task",str(32 if action == "train" else 8),
             "--mem",("192G" if action=="train" else "64G"),"--constraint=H200",
             "--time",str(minutes)]
    if ledger.get("excluded_nodes"):
        flags.append(f"--exclude={','.join(ledger['excluded_nodes'])}")
    if len(groups)>1:
        flags.append(f"--array=0-{len(groups)-1}")
    ledger["waves"].append(wave)
    write_json(LEDGER,ledger)
    try:
        wave["job"] = submit(name,flags,action,str(manifest))
    except RuntimeError as err:
        # Explicit scheduling rejection means the request did not create any tasks.
        if "sbatch: error:" in str(err):
            ledger["waves"].remove(wave)
            write_json(LEDGER,ledger)
        raise
    write_json(LEDGER,ledger)
    print(f"{action} {wave['job']} {groups}",flush=True)


def forward_step_output(stream, candidate, heartbeat):
    with stream:
        for line in stream:
            if line.startswith(f"{candidate} step="):
                heartbeat[0] = time.monotonic()
            print(line, end="", flush=True)


def allocation(action, manifest):
    wave = json.loads(Path(manifest).read_text())
    restarts = int(os.environ.get("SLURM_RESTART_COUNT", "0"))
    if restarts:
        # Some sites requeue on a node failure. Preserve the original reservation
        # as a conservative charge; the controller resumes with a fresh allocation.
        job = os.environ["SLURM_JOB_ID"]
        if "SLURM_ARRAY_TASK_ID" in os.environ:
            job = f"{os.environ['SLURM_ARRAY_JOB_ID']}_{os.environ['SLURM_ARRAY_TASK_ID']}"
        minutes = wave.get("requested_minutes", 24*60 if action == "train" else 4*60)
        write_json(CAMPAIGN/"interruptions"/job, {"reserved_seconds":restarts*60*minutes})
        raise SystemExit(75)
    group = wave["groups"][int(os.environ.get("SLURM_ARRAY_TASK_ID","0"))]
    nodes = output("scontrol","show","hostnames",os.environ["SLURM_JOB_NODELIST"]).splitlines()
    if len(nodes) != len(group):
        raise ValueError("Allocation does not match candidate group")
    children = []
    for node,name in zip(nodes,group,strict=True):
        gpus,cpus = (WORLD,32) if action == "train" else (1,8)
        cmd = ["srun","--unbuffered","--exact","--exclusive","--nodes=1","--ntasks=1","--nodelist",node,
               f"--gpus-per-task={gpus}",f"--cpus-per-task={cpus}","--kill-on-bad-exit=1",
               "bash",BATCH,"step",action,str(CAMPAIGN/"runs"/name/"recipe.json"),str(wave["hours"][name])]
        child = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, errors="replace")
        heartbeat = [time.monotonic()]
        reader = Thread(target=forward_step_output, args=(child.stdout, name, heartbeat), daemon=True)
        reader.start()
        children.append((child, name, heartbeat, reader))
    failed = False
    while children:
        running = []
        for child, name, heartbeat, reader in children:
            if child.poll() is not None:
                failed |= child.returncode != 0
                reader.join(timeout=10)
                continue
            if action == "train" and time.monotonic() - heartbeat[0] > 20 * 60:
                print(f"{name}: no training heartbeat in 20 minutes; stopping its job step", flush=True)
                child.terminate()
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                reader.join(timeout=10)
                failed = True
                continue
            running.append((child, name, heartbeat, reader))
        children = running
        if children:
            time.sleep(10)
    if failed:
        raise SystemExit(1)


def estimate(ledger, now=None):
    """Project the critical path from observed rates, assuming concurrent available nodes."""
    if ledger.get("finished"):
        return {"completed_at":ledger.get("completed_at")}
    if ARCHITECTURE_CAMPAIGN:
        return {"stage": ledger.get("stage", 1), "progress": {
            p.parent.name: json.loads(p.read_text())["train/total_tokens_seen"]
            for p in (CAMPAIGN/"runs").glob("*/progress.json")}}
    now = now or time.time()
    stage = ledger.get("stage",1)
    previous = ledger.get("winners",{}).get(str(stage-1))
    chosen = candidates(stage,Recipe(**previous["recipe"]) if previous else None)
    observed = defaultdict(list)
    progress = {}
    for path in (CAMPAIGN/"runs").glob("*/progress.json"):
        entry = json.loads(path.read_text())
        if entry["step"] < 10:
            continue
        config = json.loads((path.parent/"recipe.json").read_text())
        speed = entry["train/tokens_per_second"]
        if speed > 0:
            observed[config["batch"]].append(speed)
            progress[path.parent.name] = entry
    if not observed:
        return {"stage":stage,"measured_candidates":0}
    from statistics import median
    from zoneinfo import ZoneInfo
    rates = {b:median(speeds) for b,speeds in observed.items()}
    remaining = []
    for r in chosen:
        if (r.directory/"trained.json").exists():
            continue
        seen = progress.get(r.name,{}).get("train/total_tokens_seen",0)
        remaining.append((TOKENS-seen)/rates.get(r.batch,min(rates.values())))
    queued_start = {}
    unknown_queue = 0
    for wave in ledger["waves"]:
        if not wave.get("job") or wave["action"] != "train":
            continue
        result = subprocess.run(["squeue","-rh","-j",wave["job"],"-o","%i|%T|%S"],
                                capture_output=True,text=True,env={**os.environ,"TZ":"Asia/Taipei"})
        for row in result.stdout.splitlines():
            job, state, start = row.split("|")
            if state != "PENDING":
                continue
            index = int(job.split("_")[1]) if "_" in job else 0
            try:
                wait = max(0,datetime.fromisoformat(start).replace(tzinfo=ZoneInfo("Asia/Taipei")).timestamp()-now)
            except ValueError:
                unknown_queue += len(wave["groups"][index])
                continue
            for name in wave["groups"][index]:
                queued_start[name] = wait
    latest = max(remaining,default=0)
    queued_finish = max((queued_start.get(r.name,0) +
                         (TOKENS-progress.get(r.name,{}).get("train/total_tokens_seen",0)) /
                         rates.get(r.batch,min(rates.values())) for r in chosen
                         if not (r.directory/"trained.json").exists()), default=0)
    eval_samples = [json.loads(p.read_text())["seconds"]
                    for p in (CAMPAIGN/"runs").glob("*/eval_timing.json")]
    eval_seconds = median(eval_samples) if eval_samples else None
    future = 0 if ledger.get("finished") else 3-stage
    later_rates = [rates[chosen[0].batch]] if stage>1 and chosen[0].batch in rates else list(rates.values())
    seconds = [latest + future*TOKENS/s for s in (max(later_rates),min(later_rates))]
    def dates(durations):
        return [datetime.fromtimestamp(now+s,ZoneInfo("Asia/Taipei")).isoformat(timespec="minutes") for s in durations]
    queued = [s+queued_finish-latest for s in seconds]
    return {"stage":stage,"measured_candidates":len(progress),"node_tokens_per_second":rates,
            "training_only_eta_taipei":dates(seconds),"with_known_queue_taipei":dates(queued),
            "pending_without_start_estimate":unknown_queue,"measured_eval_seconds":eval_seconds,
            "estimated_finish_taipei":dates([s+(1+future)*eval_seconds for s in queued]) if eval_seconds else None,
            "assumptions":"later stages run concurrently within each stage; future queue waits and outages are unknown"}


def quota_error(error):
    detail = str(error).lower()
    return any(word in detail for word in
               ("qosmaxsubmit","assocmaxsubmit","maximum job count","job submit limit"))


def next_tick(ledger):
    name = "m8-watch-" + uuid.uuid4().hex[:9]
    ledger["watch"] = {"name":name}
    write_json(LEDGER,ledger)
    try:
        job = submit(name,["--begin=now+2minutes","--nodes=1","--cpus-per-task=1","--mem=512M",
                           "--time=00:08:00","--requeue"],"control")
    except RuntimeError as error:
        current = os.environ.get("SLURM_JOB_ID")
        if not current or not quota_error(error):
            raise
        # At the submission cap the running controller already owns one slot.
        # Reuse it after a backoff rather than losing the campaign's sole watcher.
        ledger["watch"] = {"name":os.environ["SLURM_JOB_NAME"],"job":current}
        write_json(LEDGER,ledger)
        time.sleep(60)
        subprocess.run(["scontrol","requeue",current],check=True)
        raise SystemExit(0)
    ledger["watch"]["job"] = job
    write_json(LEDGER,ledger)
    print(f"controller {job}",flush=True)


def recover(ledger, exclude_nodes):
    if ledger.get("finished"):
        return
    if exclude_nodes:
        ledger["excluded_nodes"] = sorted(set(ledger.get("excluded_nodes", ())) | set(exclude_nodes))
    if ledger.get("blocked"):
        ledger.setdefault("recoveries", []).append({
            "previous_block": ledger.pop("blocked"),
            "wave_count": len(ledger["waves"]),
            "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        })
    write_json(LEDGER, ledger)


def tick(ledger, *, kickoff=False):
    if ledger.get("finished") or ledger.get("blocked"):
        return
    watch = ledger.get("watch",{})
    if kickoff or not watch.get("job"):
        existing = lookup(watch["name"]) if watch and not watch.get("job") else watch.get("job")
        if existing and existing != os.environ.get("SLURM_JOB_ID"):
            queued = subprocess.run(["squeue","-h","-j",existing,"-o","%T"],text=True,capture_output=True)
            if queued.stdout.strip() in LIVE:
                print(f"Active controller {existing}")
                return
    # Schedule the successor before reconciling, so a transient failure survives this process.
    next_tick(ledger)
    for wave in ledger["waves"]:
        if not wave.get("job"):
            job = lookup(wave["name"])
            if not job:
                raise RuntimeError(f"Unconfirmed submission {wave['name']}; inspect the submission receipt")
            wave["job"] = job
            write_json(LEDGER,ledger)
    write_json(CAMPAIGN/"eta.json",estimate(ledger))
    by_run = attempts(ledger,states(ledger))
    recoveries = ledger.get("recoveries", ())
    prior_wave_count = recoveries[-1]["wave_count"] if recoveries else 0
    prior_jobs = {wave["job"] for wave in ledger["waves"][:prior_wave_count]}
    winner = None
    for stage in ((1,2) if ARCHITECTURE_CAMPAIGN else (1,2,3)):
        if ARCHITECTURE_CAMPAIGN:
            if stage == 1:
                chosen = architecture.singles()
            else:
                combo = architecture.combination()
                if combo is None:
                    break
                chosen = [combo]
        else:
            chosen = candidates(stage,winner)
        incomplete = [r for r in chosen if not (r.directory/"score.json").exists()]
        if not incomplete:
            winner,score = select(chosen)
            ledger["winners"][str(stage)] = {"recipe":asdict(winner),"macro_average":score}
            write_json(LEDGER,ledger)
            continue
        ledger["stage"] = stage
        ready = defaultdict(list)
        for recipe in incomplete:
            action = "eval" if (recipe.directory/"trained.json").exists() else "train"
            history = by_run[recipe.name]
            if any(state in LIVE for _,_,state,_ in history):
                continue
            failed = [(job,state) for act,job,state,_ in history
                      if act == action and state not in INFRA and job.split("_", 1)[0] not in prior_jobs]
            if len(failed) >= 2:
                ledger["blocked"] = f"{recipe.name} {action} failed twice: {failed}"
                write_json(LEDGER,ledger)
                return
            ready[action].append(recipe)
        for action, items in ready.items():
            groups = group_candidates(items,ledger["max_jobs"])
            for size in sorted({len(group) for group in groups},reverse=True):
                same_size = [g for g in groups if len(g)==size]
                try:
                    start_wave(ledger,action,same_size,by_run)
                except RuntimeError as err:
                    if quota_error(err):
                        ledger["max_jobs"] = max(1, min(len(items),ledger["max_jobs"])//2)
                        write_json(LEDGER,ledger)
                        return
                    raise
        write_json(LEDGER,ledger)
        return
    if ARCHITECTURE_CAMPAIGN:
        if any(state in LIVE for history in by_run.values() for _, _, state, _ in history):
            return
        combo = architecture.combination()
        grid = architecture.singles() + ([combo] if combo else [])
        result = architecture.report(grid, by_run)
        write_json(CAMPAIGN/"result.json", result)
        temporary = CAMPAIGN/".result.md.tmp"
        temporary.write_text(architecture.markdown_report(result))
        temporary.replace(CAMPAIGN/"result.md")
    ledger["finished"] = True
    ledger["completed_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    write_json(LEDGER,ledger)
    if not ARCHITECTURE_CAMPAIGN:
        write_json(CAMPAIGN/"result.json",{"finished":ledger["completed_at"],
                   "stages":ledger["winners"],"final_run":winner.run_id,"final_config":winner.metadata})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("submit","tick","recover","preview","status","allocation"))
    parser.add_argument("args",nargs="*")
    parser.add_argument("--max-jobs",type=int,default=15)
    parser.add_argument("--exclude-node", action="append", default=[])
    args = parser.parse_args()
    if args.action == "allocation":
        allocation(*args.args)
        return
    if args.action == "preview":
        if ARCHITECTURE_CAMPAIGN:
            print(json.dumps([r.metadata for r in architecture.singles()], indent=2))
            return
        print(json.dumps({"stage1":[r.metadata for r in candidates(1)],"stage2_multipliers":[1.4,1.5,1.6],
                          "stage3_decay":[.2,.3,.4],"new_runs":[15,2,2],"tokens_per_run":TOKENS},indent=2))
        return
    if args.action == "status":
        ledger = json.loads(LEDGER.read_text())
        print(json.dumps({"stage":ledger["stage"],"winners":ledger["winners"],"finished":ledger.get("finished",False),
                          "blocked":ledger.get("blocked"),"watch":ledger.get("watch"),"jobs":[w.get("job") for w in ledger["waves"]],
                          "estimate":estimate(ledger)},indent=2))
        return
    if not 1 <= args.max_jobs <= 15:
        parser.error("--max-jobs must be between 1 and 15")
    CAMPAIGN.mkdir(parents=True,exist_ok=True)
    (ROOT/"logs").mkdir(parents=True,exist_ok=True)
    if args.action == "submit":
        from scripts.lab8_recipe import prepare_assets
        prepare_assets()
        if ARCHITECTURE_CAMPAIGN:
            architecture.read_scores(architecture.baseline(), architecture.control_directory())
    with (CAMPAIGN/"control.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        ledger = json.loads(LEDGER.read_text()) if LEDGER.exists() else {
            "max_jobs":args.max_jobs,"waves":[],"winners":{},"stage":1}
        if args.action == "submit" and args.exclude_node:
            ledger["excluded_nodes"] = sorted(set(ledger.get("excluded_nodes", ())) | set(args.exclude_node))
        try:
            if args.action == "recover":
                recover(ledger, args.exclude_node)
            tick(ledger,kickoff=args.action in {"submit", "recover"})
        except ValueError as err:
            ledger["blocked"] = str(err)
            write_json(LEDGER,ledger)
            raise


if __name__ == "__main__":
    main()

