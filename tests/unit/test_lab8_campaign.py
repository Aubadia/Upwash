from dataclasses import asdict
from io import StringIO
import json
import math

import numpy as np
import pytest

from scripts import lab8_campaign as campaign, lab8_recipe as recipe
from upwash.core.dclm_stream import batches


def source(point=(0,0,0)):
    for row,doc in enumerate(([1,2,3],[4,5,6,7,8],[9,10,11],[12,13,14,15])):
        offset = point[2] if row == point[1] else 0
        if row >= point[1] and offset < len(doc):
            yield 0,row,np.array(doc,dtype=np.int32),offset


def test_budget_prefix_tail_and_resume():
    for batch in (1,2,4):
        stream = batches(source(), batch=batch, seq=2, budget=9)
        first, valid, cursor = next(stream)
        tail = list(stream)
        resumed = list(batches(source(cursor["point"]), batch=batch, seq=2, budget=9,
                               seen=valid, context=cursor["context"]))
        assert [item[2] for item in resumed] == [item[2] for item in tail]
        observed = first[1:1+valid].tolist()
        for (data,count,_),(other,other_count,_) in zip(tail,resumed,strict=True):
            assert count == other_count
            np.testing.assert_array_equal(data,other)
            observed.extend(data[1:1+count])
        assert observed == list(range(2,11))
    assert [math.ceil(recipe.TOKENS/(b*recipe.SEQ)) for b in (32,64,128)] == [76294,38147,19074]


def test_campaign_advances_once_for_complete_scores(tmp_path,monkeypatch):
    monkeypatch.setattr(recipe,"CAMPAIGN",tmp_path)
    monkeypatch.setattr(campaign,"CAMPAIGN",tmp_path)
    monkeypatch.setattr(campaign,"LEDGER",tmp_path/"ledger.json")
    monkeypatch.setattr(campaign,"next_tick",lambda ledger:None)
    monkeypatch.setattr(campaign,"states",lambda ledger:{})
    launched = []
    monkeypatch.setattr(campaign,"start_wave",lambda ledger,action,groups,by_run:launched.extend(
        (action,r) for group in groups for r in group))
    ledger = {"max_jobs":15,"waves":[],"winners":{}}
    for count in (15,2,2):
        campaign.tick(ledger)
        assert len(launched) == count
        for action,r in launched:
            assert action=="train"
            recipe.write_json(r.directory/"trained.json",{"tokens":recipe.TOKENS})
        launched.clear()
        campaign.tick(ledger)
        assert len(launched)==count
        for index,(action,r) in enumerate(launched):
            assert action=="eval"
            recipe.write_json(r.directory/"score.json",{"config":r.metadata,
                              "scores":{s:0.6+index/100 for s in recipe.SUITES}})
        launched.clear()
    campaign.tick(ledger)
    assert ledger["finished"] and len(ledger["winners"])==3 and not launched
    assert len({p.parent.name for p in (tmp_path/"runs").glob("*/score.json")})==19


def test_packing_preserves_eight_gpus_and_rejects_incomplete_results():
    flat = recipe.candidates(1)
    groups = campaign.group_candidates(flat,5)
    assert [len(group) for group in groups] == [3]*5
    assert set(sum(groups,[])) == set(flat)
    with pytest.raises(ValueError):
        recipe.suite_scores({"suites":[{"suite":"mmlu","score":.5}]})


@pytest.mark.parametrize("ratio", [.2, .3, .4])
def test_wsd_uses_the_five_billion_target_horizon(ratio):
    from types import SimpleNamespace
    from upwash.config import ScheduleConfig
    from upwash.components.schedulers.wsd import WSDScheduler

    optimizer = SimpleNamespace(param_groups=[{"lr":.002},{"lr":.003}])
    for batch in (32,64,128):
        steps = math.ceil(recipe.TOKENS / (batch*recipe.SEQ))
        optimizer.param_groups[0]["lr"],optimizer.param_groups[1]["lr"] = .002,.003
        scheduler = WSDScheduler(optimizer, config=ScheduleConfig(.0005,ratio,"power",1.25),
                                 total_steps=steps)
        start = steps - int(steps*ratio)
        for update in range(1,steps+1):
            if update in (start,start+1,steps):
                factor = (1-(update-start)/int(steps*ratio))**1.25
                assert [g["lr"] for g in optimizer.param_groups] == pytest.approx([.002*factor,.003*factor])
            scheduler.step()


def test_timeout_reuses_a_checkpoint_budget_and_keeps_completed_sibling(tmp_path,monkeypatch):
    monkeypatch.setattr(recipe,"CAMPAIGN",tmp_path)
    monkeypatch.setattr(campaign,"CAMPAIGN",tmp_path)
    monkeypatch.setattr(campaign,"LEDGER",tmp_path/"ledger.json")
    monkeypatch.setattr(campaign,"next_tick",lambda ledger:None)
    monkeypatch.setattr(campaign,"states",lambda ledger:{"21":("TIMEOUT",86400)})
    monkeypatch.setattr(campaign,"submit",lambda name,flags,*args:"22" if args[0]=="eval" else "23")
    first,second,*others=recipe.candidates(1)
    ledger={"max_jobs":15,"winners":{},"waves":[{"job":"21","action":"train","groups":[[first.name,second.name]]}]}
    recipe.write_json(first.directory/"trained.json",{"tokens":recipe.TOKENS})
    for r in others:
        recipe.write_json(r.directory/"score.json",{"config":r.metadata,"scores":{s:.3 for s in recipe.SUITES}})
    campaign.tick(ledger)
    assert [(w["action"],w["groups"]) for w in ledger["waves"][1:]] == [
        ("eval",[[first.name]]),("train",[[second.name]])]
    assert all(list(w["hours"].values()) == [192.0] for w in ledger["waves"][1:])


def test_site_requeue_is_billed_before_controller_resumes(tmp_path,monkeypatch):
    monkeypatch.setattr(campaign,"CAMPAIGN",tmp_path)
    for key,value in {"SLURM_JOB_ID":"52","SLURM_ARRAY_JOB_ID":"51",
                      "SLURM_ARRAY_TASK_ID":"1","SLURM_RESTART_COUNT":"1"}.items():
        monkeypatch.setenv(key,value)
    wave={"job":"51","action":"train","groups":[["first"],["restarted"]],"requested_minutes":60}
    manifest=tmp_path/"wave.json"
    recipe.write_json(manifest,wave)
    with pytest.raises(SystemExit) as result:
        campaign.allocation("train",manifest)
    assert result.value.code == 75
    history=campaign.attempts({"waves":[wave]},{"51_1":("FAILED",8)})
    assert history["restarted"] == [("train","51_1","PREEMPTED",3608)]


def test_resume_does_not_submit_live_workers(tmp_path,monkeypatch):
    monkeypatch.setattr(recipe,"CAMPAIGN",tmp_path)
    monkeypatch.setattr(campaign,"LEDGER",tmp_path/"ledger.json")
    monkeypatch.setattr(campaign,"next_tick",lambda ledger:None)
    chosen=recipe.candidates(1)
    ledger={"max_jobs":15,"winners":{},"waves":[{"job":"21","action":"train",
            "groups":[[r.name] for r in chosen]}]}
    monkeypatch.setattr(campaign,"states",lambda ledger:{f"21_{i}":("RUNNING",12) for i in range(15)})
    campaign.tick(ledger)
    assert len(ledger["waves"])==1


def test_recovery_preserves_scores_and_bills_previous_attempts(tmp_path, monkeypatch):
    monkeypatch.setattr(recipe, "CAMPAIGN", tmp_path)
    monkeypatch.setattr(campaign, "CAMPAIGN", tmp_path)
    monkeypatch.setattr(campaign, "LEDGER", tmp_path / "ledger.json")
    monkeypatch.setattr(campaign, "next_tick", lambda ledger: None)
    failed, trained, *scored = recipe.candidates(1)
    for result in scored:
        recipe.write_json(result.directory / "score.json", {"config": result.metadata,
                          "scores": {suite: .3 for suite in recipe.SUITES}})
    recipe.write_json(trained.directory / "trained.json", {"tokens": recipe.TOKENS})
    ledger = {"max_jobs": 15, "winners": {}, "blocked": "two failed attempts", "waves": [
        {"job": "21", "action": "train", "groups": [[failed.name, trained.name]]},
        {"job": "22", "action": "train", "groups": [[failed.name]]},
    ]}
    statuses = {"21": ("FAILED", 3600), "22": ("FAILED", 3600)}
    monkeypatch.setattr(campaign, "states", lambda ledger: statuses)
    jobs = iter(("23", "24", "25"))
    submissions = []

    def submit(name, flags, *args):
        submissions.append(flags)
        return next(jobs)

    monkeypatch.setattr(campaign, "submit", submit)
    campaign.recover(ledger, ["broken-node"])
    campaign.tick(ledger)
    waves = ledger["waves"]
    assert [(wave["action"], wave["groups"], wave["hours"]) for wave in waves[2:]] == [
        ("train", [[failed.name]], {failed.name: 16}),
        ("eval", [[trained.name]], {trained.name: 8}),
    ]
    assert all("--exclude=broken-node" in flags for flags in submissions)
    assert "--gpus-per-node=8" in submissions[0]
    statuses["23"] = ("FAILED", 1800)
    statuses["24"] = ("RUNNING", 1800)
    campaign.tick(ledger)
    assert waves[-1]["hours"] == {failed.name: 20}
    statuses["25"] = ("FAILED", 1800)
    campaign.tick(ledger)
    assert "failed twice" in ledger["blocked"]
    assert len(waves) == 5


def test_dclm_network_retry_preserves_partially_filled_batch(tmp_path, monkeypatch):
    import sys
    import time
    from types import SimpleNamespace
    from upwash.core import dclm_stream

    opened = []
    points = []

    def open_table(uri, *, version):
        assert (uri, version) == ("s3://flock-datasets/dclm", 1)
        opened.append(object())
        if len(opened) == 1:
            raise ValueError("LanceError(IO): HTTP error: error sending request")
        return opened[-1]

    def scan(table, tokenizer, point, **kwargs):
        points.append(tuple(point))
        for document in source(point):
            yield document
            if table is opened[1]:
                raise OSError("connection reset by peer")

    monkeypatch.setattr(dclm_stream, "documents", scan)
    monkeypatch.setattr(time, "sleep", lambda delay: None)
    monkeypatch.setitem(sys.modules, "lance", SimpleNamespace(dataset=open_table))
    monkeypatch.setitem(sys.modules, "flock.hub", SimpleNamespace(s3=SimpleNamespace(get_process=lambda **kwargs: None)))
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=SimpleNamespace(from_file=lambda file: None)))
    cursor = {"point": [0, 0, 1], "context": 1}
    observed = list(dclm_stream.flock_batches(tmp_path, batch=2, seq=2, budget=9, seen=0, cursor=cursor))
    expected = list(batches(source((0, 0, 1)), batch=2, seq=2, budget=9, context=1))
    assert points == [(0, 0, 1), (0, 1, 0)]
    for (actual, *receipt), (reference, *expected_receipt) in zip(observed, expected, strict=True):
        np.testing.assert_array_equal(actual, reference)
        assert receipt == expected_receipt


def test_step_output_refreshes_only_its_own_heartbeat(monkeypatch, capsys):
    times = iter((1800, 1801))
    monkeypatch.setattr(campaign.time, "monotonic", lambda: next(times))
    output = "another step=300\ncandidate step=75 tokens=100\ncandidate step=85 tokens=200\n"
    heartbeat = [1]
    campaign.forward_step_output(StringIO(output), "candidate", heartbeat)
    assert heartbeat == [1801]
    assert capsys.readouterr().out == output

