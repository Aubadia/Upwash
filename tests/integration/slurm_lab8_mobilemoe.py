"""Tiny HF fixture uses the exact, gated architecture files selected for the campaign."""
import os
from pathlib import Path

import torch


from upwash.components.optimizers.expert_muon import ExpertMuon
from upwash.mobilemoe import RoutingObjective, build_model, optimizer_for


def test_flock_cli_scores_a_real_pinned_task(tmp_path):
    import json
    from flock.eval.cli import main as flock_eval
    from flock.eval.model import folder_digest
    from transformers import AutoTokenizer
    from scripts.lab8_worker import stage_eval_data

    stage_eval_data()
    assets = Path(os.environ["LAB8_ASSETS"])
    model = build_model(assets, tiny=True, backend="sdpa")
    model.resize_token_embeddings(128256, mean_resizing=False)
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


def test_official_fa3_backward_balance_and_flock_reload(tmp_path):
    from flock.eval.model import ScoringModel, folder_digest
    from transformers import AutoTokenizer

    assets = Path(os.environ["LAB8_ASSETS"])
    torch.manual_seed(42)
    model = build_model(assets, tiny=True).cuda()
    assert model.lm_head.weight is model.model.embed_tokens.weight
    inputs = torch.randint(0, 128, (2, 32), device="cuda")
    targets = inputs.roll(-1, 1)
    targets[-1, -7:] = -100
    model.set_attn_implementation("eager")
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        reference = model(inputs).logits.float()
    model.set_attn_implementation("upwash_fa3")
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        torch.testing.assert_close(model(inputs).logits.float(), reference, rtol=.05, atol=.008)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        unmodified = model(inputs).logits.float()
    objective = RoutingObjective(model)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        objective.valid = torch.ones(inputs.numel(), device=inputs.device)
        # Same weights, original Meta expert loop versus the grouped HF kernel.
        torch.testing.assert_close(model(inputs).logits.float(), unmodified, rtol=.07, atol=.009)
    optimizer = optimizer_for(model, .002, 1.5)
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

