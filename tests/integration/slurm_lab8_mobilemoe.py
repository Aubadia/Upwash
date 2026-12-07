"""Tiny HF fixture uses the exact, gated architecture files selected for the campaign."""
import os
from pathlib import Path

import torch
import pytest


from upwash.components.optimizers.expert_muon import ExpertMuon
from upwash.mobilemoe import RoutingObjective, build_model, optimizer_for


@pytest.mark.parametrize("architecture", [None,
    {"gate": "headwise", "ple_dim": 16, "stem_layers": []},
    {"gate": "elementwise", "ple_dim": 0, "stem_layers": [0]},
])
def test_flock_cli_scores_a_real_pinned_task(tmp_path, architecture):
    import json
    from flock.eval.cli import main as flock_eval
    from flock.eval.model import folder_digest
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from scripts.lab8_worker import stage_eval_data

    stage_eval_data()
    assets = Path(os.environ["LAB8_ASSETS"])
    config = build_model(assets, tiny=True, backend="sdpa", architecture=architecture).config
    config.vocab_size = len(AutoTokenizer.from_pretrained(assets))
    model = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa")
    folder = tmp_path / "export"
    model.save_pretrained(folder)
    AutoTokenizer.from_pretrained(assets).save_pretrained(folder)
    results = tmp_path / "results"
    flock_eval.main(args=["run", "--model", f"local:{folder}@{folder_digest(folder)}",
                         "--task", "arc_easy", "--limit", "1", "--device", "cpu",
                         "--dtype", "float32", "--out", str(results)], standalone_mode=False)
    recorded = json.loads((results / "results.json").read_text())
    assert recorded["tasks"][0]["task"] == "arc_easy"
    assert recorded["tasks"][0]["metrics"]


def test_live_dclm_can_resume_and_registry_knows_lab8_suites():
    from flock.eval.tasks import SUITES
    from upwash.core.dclm_stream import flock_batches
    from scripts.lab8_recipe import SUITES as expected
    assert all(name in SUITES for name in expected)
    assets = Path(os.environ["LAB8_ASSETS"])
    initial = {"point": [0,0,0], "context": None}
    feed = flock_batches(assets, batch=2, seq=16, budget=59, seen=0, cursor=initial)
    _, seen, cursor = next(feed)
    tail, valid, point = next(feed)
    restored = flock_batches(assets, batch=2, seq=16, budget=59, seen=seen, cursor=cursor)
    actual, count, restored_point = next(restored)
    assert valid == count == 27 and point == restored_point
    assert (tail == actual).all()


def test_expert_updates_match_independent_original_muon():
    torch.manual_seed(42)
    weight = torch.nn.Parameter(torch.randn(3, 16, 8))
    refs = [torch.nn.Parameter(w.T.contiguous()) for w in weight.detach().clone()]
    opts = [torch.optim.Muon([w], lr=.002, momentum=.9, weight_decay=.01,
                             adjust_lr_fn="original") for w in refs]
    batched = ExpertMuon([weight], lr=.002, momentum=.9, weight_decay=.01)
    for _ in range(3):
        weight.grad = torch.randn_like(weight)
        for w, grad, opt in zip(refs, weight.grad, opts):
            w.grad = grad.T.contiguous()
            opt.step()
        batched.step()
        torch.testing.assert_close(weight, torch.stack([w.T for w in refs]), rtol=1e-3, atol=3e-4)


@pytest.mark.parametrize("architecture", [None,
    {"gate": "headwise", "ple_dim": 0, "stem_layers": []},
    {"gate": "elementwise", "ple_dim": 0, "stem_layers": []},
    {"gate": "none", "ple_dim": 16, "stem_layers": []},
    {"gate": "none", "ple_dim": 0, "stem_layers": [0]},
    {"gate": "elementwise", "ple_dim": 16, "stem_layers": []},
    {"gate": "headwise", "ple_dim": 0, "stem_layers": [0]},
])
def test_official_fa3_backward_balance_and_flock_reload(tmp_path, architecture):
    from flock.eval.model import ScoringModel, folder_digest
    from transformers import AutoTokenizer

    assets = Path(os.environ["LAB8_ASSETS"])
    torch.manual_seed(42)
    model = build_model(assets, tiny=True, architecture=architecture).cuda()
    assert model.lm_head.weight is model.model.embed_tokens.weight
    inputs = torch.randint(0, 128, (2, 32), device="cuda")
    targets = inputs.roll(-1, 1)
    targets[-1, -7:] = -100
    moe = model.model.layers[0].feed_forward
    routes = []
    def observe(layer, args, output):
        scores = output[1].float().sigmoid() + layer.expert_bias
        routes.append(scores.topk(layer.top_k).indices.sort().values)
    handle = moe.register_forward_hook(observe)
    model.set_attn_implementation("eager")
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        reference = model(inputs).logits.float()
    model.set_attn_implementation("upwash_fa3")
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        flash = model(inputs).logits.float()
        same = (routes[0] == routes[1]).all(-1)
        handle.remove()
        if architecture and not same.all():
            # A near tie at top-k can switch the FFN discontinuously. Confirm
            # that unaffected tokens pass, then test every token at fixed routing.
            assert same.any()
            torch.testing.assert_close(flash.flatten(0,1)[same], reference.flatten(0,1)[same], rtol=.05, atol=.008)
            moe.expert_bias.copy_(2 * torch.arange(moe.num_experts, device=inputs.device))
            model.set_attn_implementation("eager")
            reference = model(inputs).logits.float()
            model.set_attn_implementation("upwash_fa3")
            flash = model(inputs).logits.float()
            moe.expert_bias.zero_()
        torch.testing.assert_close(flash, reference, rtol=.05, atol=.008)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        unmodified = model(inputs).logits.float()
    objective = RoutingObjective(model)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        objective.valid = torch.ones(inputs.numel(), device=inputs.device)
        # Same weights, original Meta expert loop versus the grouped HF kernel.
        torch.testing.assert_close(model(inputs).logits.float(), unmodified, rtol=.07, atol=.009)
    optimizer = optimizer_for(model, .002, 1.5)
    companions = {id(p) for g in optimizer.optimizers[-1].param_groups for p in g["params"]}
    for name, parameter in model.named_parameters():
        if name.endswith(("token_table.weight", "embed_tokens_per_layer.weight")):
            assert id(parameter) in companions
    with torch.autocast("cuda", torch.bfloat16):
        ce, z, counts = objective(inputs, targets)
        loss = (ce + .0001 * z) / 57
    assert counts.sum().item() == 57 * 2
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters() if p.requires_grad)
    optimizer.step()
    objective.balance(counts)
    torch.testing.assert_close(objective.layers[0].expert_bias, (counts.mean() - counts[0]).sign() * .001)
    for hook in objective.hooks:
        hook.remove()
    model.set_attn_implementation("sdpa")
    model.eval()
    model.save_pretrained(tmp_path)
    AutoTokenizer.from_pretrained(assets).save_pretrained(tmp_path)
    identity = f"local:{tmp_path}@{folder_digest(tmp_path)}"
    loaded = ScoringModel.from_pretrained(identity, dtype=torch.float32, device="cuda", batch_tokens=512)
    with torch.no_grad():
        torch.testing.assert_close(loaded.model(inputs).logits, model(inputs).logits)

