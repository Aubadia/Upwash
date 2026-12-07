from dataclasses import replace
import json

import pytest

from scripts.lab8_architecture import baseline, singles, choose_combination


@pytest.mark.parametrize(("scores", "expected"), [
    ([.5, .4, .6, .3, .2, .1], ("headwise", "ple")),
    ([.3, .5, .2, .4, .6, .6], ("elementwise", "stem-half")),
    ([.4, .4, .6, .3, .2, .1], None),
    ([.5, .4, .4, .3, .2, .1], None),
])
def test_combination_compares_best_of_each_family(scores, expected):
    result = choose_combination(dict(zip(singles(), scores, strict=True)), .4)
    assert ((result.gate, result.embedding) if result else None) == expected


def test_incomplete_grid_cannot_advance():
    with pytest.raises(ValueError):
        choose_combination({singles()[0]: .6}, .4)


def test_architecture_identity_and_matmul_budget():
    variants = singles()
    assert len({r.run_id for r in variants}) == 6
    assert baseline().run_id == "m86fb802ba7985ae"
    assert [r.metadata["active_parameters"] for r in variants] == [
        272621568, 284233728, 284233728, 264179712, 260640768, 248844288,
    ]
    assert replace(variants[0], embedding="ple").run_id not in {r.run_id for r in variants}


@pytest.mark.parametrize("qualifies", [False, True])
def test_controller_waits_for_complete_rows_and_submits_combo_once(tmp_path, monkeypatch, qualifies):
    from scripts import lab8_campaign as controller, lab8_recipe as recipe, lab8_architecture as arch

    root = tmp_path / "campaign"
    monkeypatch.setattr(controller, "ARCHITECTURE_CAMPAIGN", True)
    monkeypatch.setattr(controller, "CAMPAIGN", root)
    monkeypatch.setattr(recipe, "CAMPAIGN", root)
    monkeypatch.setattr(controller, "LEDGER", root / "ledger.json")
    monkeypatch.setattr(arch, "control_directory", lambda: tmp_path / "baseline")
    monkeypatch.setattr(controller, "states", lambda ledger: {})
    monkeypatch.setattr(controller, "next_tick", lambda ledger: None)
    def score(r, directory, value):
        recipe.write_json(directory/"score.json", {"config":r.metadata, "scores":dict.fromkeys(recipe.SUITES, value)})
    score(baseline(), arch.control_directory(), .4)
    submitted = []
    ledger = {"max_jobs":6, "waves":[], "winners":{}, "stage":1}
    def start(ledger, action, groups, history):
        submitted.extend((action, r) for group in groups for r in group)
        ledger["waves"].append({"groups":[[r.name for r in group] for group in groups],
                                "job":"1", "action":action})
    monkeypatch.setattr(controller, "start_wave", start)
    grid = singles()
    for r in grid:
        recipe.write_json(r.directory/"trained.json", {"total_parameters":100})
    for index, r in enumerate(grid[:-1]):
        score(r, r.directory, .5 if index == 0 else .35)
    controller.tick(ledger)
    assert submitted == [("eval", grid[-1])]
    score(grid[-1], grid[-1].directory, .51 if qualifies else .4)
    monkeypatch.setattr(controller, "states", lambda ledger: {"1": ("COMPLETED", 10)})
    controller.tick(ledger)
    if qualifies:
        combo = replace(grid[0], embedding="stem-all")
        assert submitted[-1] == ("train", combo)
        monkeypatch.setattr(controller, "states", lambda ledger: {"1": ("RUNNING", 10)})
        controller.tick(ledger)
        assert submitted.count(("train", combo)) == 1
        recipe.write_json(combo.directory/"trained.json", {"total_parameters":111})
        score(combo, combo.directory, .55)
        monkeypatch.setattr(controller, "states", lambda ledger: {"1": ("COMPLETED", 10)})
        controller.tick(ledger)
    assert ledger["finished"]
    result = json.loads((root/"result.json").read_text())
    assert result["combination_ran"] is qualifies
    assert grid[-1].run_id in (root / "result.md").read_text()
    if qualifies:
        assert result["runs"][-1]["delta_parent_pp"] == pytest.approx({grid[0].name:5., grid[-1].name:4.})
