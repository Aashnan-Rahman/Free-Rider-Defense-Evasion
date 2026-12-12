"""Unit and smoke tests. Run from the repository root: python -m pytest tests"""

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fl_lazy import run
from fl_lazy.batch import to_argv
from fl_lazy.behaviors import BEHAVIORS, Context, assign
from fl_lazy.data import partition
from fl_lazy.detectors import build_detectors
from fl_lazy.detectors.rules import MultiKrum, NormOutlier, TrimmedMeanShare
from fl_lazy.federation import Layout, Stages, get_vector, set_vector, sgd_steps
from fl_lazy.manifest import build
from fl_lazy.metrics import DetectorTally, auroc, confusion
from fl_lazy.models import model_for


def make_args(behavior, **extra):
    args = run.parse_args(["--dataset", "fashion-mnist", "--behavior", behavior, "--output", "unused",
                           "--clients", "8", "--free-riders", "3", "--device", "cpu"])
    for key, value in extra.items():
        setattr(args, key, value)
    return args


def make_context(model, history, round_id=3, client=0, cache=None, state=None, honest_norm=None):
    layout = Layout(model)
    images = torch.randn(64, 1, 28, 28)
    labels = torch.arange(64) % 10
    return Context(
        round=round_id, client=client, seed=1, global_vector=get_vector(model), history=history,
        model=model, layout=layout, images=images, labels=labels, indices=torch.arange(64),
        batch_size=16, learning_rate=0.01, generator=torch.Generator().manual_seed(round_id),
        stages=Stages(lambda: 0.0), state={} if state is None else state, cache={} if cache is None else cache,
        honest_norm=torch.tensor(0.5) if honest_norm is None else honest_norm,
    )


@pytest.fixture
def model():
    torch.manual_seed(0)
    return model_for("fashion-mnist")


def test_partition_covers_every_sample_once():
    labels = np.arange(1000) % 10
    for split in ("iid", "noniid"):
        parts = partition(labels, 20, split, 0.5, 3)
        flat = sorted(i for part in parts for i in part)
        assert flat == list(range(1000)) and all(parts)


def test_set_vector_copies_rather_than_aliasing(model):
    start = get_vector(model)
    kept = start.clone()
    update, _ = sgd_steps(model, start, torch.randn(8, 1, 28, 28), torch.arange(8), [torch.arange(8)], 0.1)
    assert torch.equal(start, kept)
    assert torch.linalg.vector_norm(update) > 0


@pytest.mark.parametrize("behavior", BEHAVIORS)
def test_every_behavior_builds_a_finite_update(model, behavior):
    args = make_args(behavior, h1_steps=3)
    behaviors, _ = assign(args, {0, 1, 2, 3}, (1, 28, 28))
    history = [torch.randn(Layout(model).size) * 1e-3 for _ in range(2)]
    cache = {}
    for client in sorted(range(4), key=lambda c: behaviors[c].priority(c, 3)):
        submission = behaviors[client].build(make_context(model, history, client=client, cache=cache))
        assert submission.update.shape == history[0].shape
        assert torch.isfinite(submission.update).all()


def test_round_one_g_based_behaviors_return_zero(model):
    for behavior in ("L2", "L3", "R1", "R2", "N1", "N3", "LL", "H2"):
        behaviors, _ = assign(make_args(behavior), {0}, (1, 28, 28))
        update = behaviors[0].build(make_context(model, [], round_id=1)).update
        assert not torch.count_nonzero(update), behavior


def test_norm_matching_and_placement(model):
    g = torch.randn(Layout(model).size) * 1e-3
    layout = Layout(model)
    for behavior in ("N1", "N3", "LL", "H2"):
        behaviors, _ = assign(make_args(behavior, magnitude="global"), {0}, (1, 28, 28))
        update = behaviors[0].build(make_context(model, [g])).update
        assert torch.isclose(update.norm(), g.norm(), rtol=1e-4), behavior
    behaviors, _ = assign(make_args("LL", magnitude="global"), {0}, (1, 28, 28))
    update = behaviors[0].build(make_context(model, [g])).update
    outside = torch.ones_like(update, dtype=torch.bool)
    outside[layout.output_weight] = outside[layout.output_bias] = False
    assert not torch.count_nonzero(update[outside])
    behaviors, _ = assign(make_args("N3", magnitude="global"), {0}, (1, 28, 28))
    update = behaviors[0].build(make_context(model, [g])).update
    for part in layout.slices:
        assert torch.isclose(update[part].norm(), g[part].norm(), rtol=1e-4)


def test_honest_magnitude_sizes_to_typical_honest_update(model):
    g = torch.randn(Layout(model).size) * 1e-3
    layout = Layout(model)
    for behavior in ("R1", "N1", "N3", "LL", "H2", "H1"):
        behaviors, _ = assign(make_args(behavior, h1_steps=2), {0}, (1, 28, 28))
        update = behaviors[0].build(make_context(model, [g], honest_norm=torch.tensor(0.7))).update
        assert torch.isclose(update.norm(), torch.tensor(0.7), rtol=1e-4), behavior
    behaviors, _ = assign(make_args("N3"), {0}, (1, 28, 28))
    update = behaviors[0].build(make_context(model, [g], honest_norm=torch.tensor(0.7))).update
    shares = torch.stack([update[p].norm() / g[p].norm() for p in layout.slices])
    assert torch.allclose(shares, shares[0].expand_as(shares), rtol=1e-3)


def test_intermittent_calibrates_replay_to_its_own_honest_update(model):
    g = torch.randn(Layout(model).size) * 1e-3
    behaviors, _ = assign(make_args("H3", h3_p=0.0), {0}, (1, 28, 28))
    state = {}
    first = behaviors[0].build(make_context(model, [g], round_id=2, state=state))
    assert first.actual == "honest" and "own_norm" in state
    second = behaviors[0].build(make_context(model, [g], round_id=3, state=state))
    assert second.actual == "H3"
    assert torch.isclose(second.update.norm(), first.update.norm(), rtol=1e-4)


def test_synthetic_training_defaults_to_an_honest_epoch_of_steps(model):
    behaviors, _ = assign(make_args("H1", h1_steps=2), {0}, (1, 28, 28))
    submission = behaviors[0].build(make_context(model, []))
    assert submission.steps == 4  # 64 samples, batch 16


def test_replay_noise_ratio_and_zhu_scaling(model):
    g_prev, g = torch.randn(Layout(model).size), torch.randn(Layout(model).size) * 2
    behaviors, _ = assign(make_args("R1", magnitude="global"), {0}, (1, 28, 28))
    update = behaviors[0].build(make_context(model, [g])).update
    assert torch.isclose((update - g).norm(), 0.1 * g.norm(), rtol=1e-4)
    behaviors, _ = assign(make_args("L3"), {0}, (1, 28, 28))
    update = behaviors[0].build(make_context(model, [g_prev, g])).update
    assert torch.allclose(update, g * (g.norm() / g_prev.norm()))


def test_colluders_rotate_and_copy(model):
    args = make_args("S2", s2_group=2)
    behaviors, _ = assign(args, {0, 1, 2, 3}, (1, 28, 28))
    history = [torch.randn(Layout(model).size) * 1e-3]
    for round_id in (1, 2):
        cache, actual = {}, {}
        for client in sorted(range(4), key=lambda c: behaviors[c].priority(c, round_id)):
            sub = behaviors[client].build(make_context(model, history, round_id, client, cache))
            actual[client] = sub.actual
        leaders = {c for c, a in actual.items() if a == "honest"}
        assert leaders == ({0, 2} if round_id == 1 else {1, 3})


def test_auroc_and_confusion():
    assert auroc([0.1, 0.2, 0.9, 0.8], [False, False, True, True]) == 1.0
    assert auroc([1, 1, 1, 1], [False, True, False, True]) == 0.5
    assert auroc([0.1, 0.2], [True, True]) is None
    assert auroc([0.1, float("inf")], [False, True]) is None
    assert confusion([True, False, True, False], [True, True, False, False]) == (1, 1, 1, 1)


def test_batch_preserves_zero_arguments():
    assert to_argv({"assumed_free_riders": 0, "trim_fraction": 0.0, "oracle": False}) == [
        "--assumed-free-riders", "0", "--trim-fraction", "0.0",
    ]


def test_failed_detector_round_is_not_a_miss():
    tally = DetectorTally({})
    tally.add(1, [0, 1], [False, False], [True, False], 0.5, 0.1)
    tally.errors.append({"round": 2, "error": "nonfinite scores"})
    summary = tally.summary({0, 2})
    assert summary["false_negative"] == 1
    assert summary["scored_rounds"] == 1
    assert summary["designated_never_flagged"] == 1
    assert summary["evaded"] is None


def test_completed_run_rejects_changed_configuration(tmp_path):
    args = run.parse_args(["--dataset", "fashion-mnist", "--output", str(tmp_path)])
    run.write_json(tmp_path / "config.json", vars(args))
    run.write_json(tmp_path / "summary.json", {"completed": True})
    assert not run.prepare_output(args)
    args.rounds += 1
    with pytest.raises(SystemExit, match="different settings"):
        run.prepare_output(args)


def test_detectors_flag_an_obvious_outlier():
    torch.manual_seed(0)
    base = torch.randn(50) * 0.05
    updates = base + torch.randn(20, 50) * 0.01
    updates[3] = -5 * base
    for detector in build_detectors(["norm", "cosine", "multi-krum", "trimmed-mean"], 2, 0.1, 30, 0):
        scores, flags, _ = detector(updates, 1)
        assert flags[3] and scores.argmax() == 3, detector.name


def test_std_dagmm_learns_across_rounds():
    torch.manual_seed(0)
    detector = build_detectors(["std-dagmm"], 2, 0.1, 100, 0)[0]
    caught = false_alarms = 0
    for round_id in range(1, 11):
        base = torch.randn(50) * 0.05
        updates = base + torch.randn(40, 50) * 0.01
        updates[3:8] = torch.randn(5, 50) * 0.05
        scores, flags, _ = detector(updates, round_id)
        assert torch.isfinite(scores).all()
        caught += int(flags[3:8].sum())
        false_alarms += int(flags.sum()) - int(flags[3:8].sum())
    assert caught >= 15 and false_alarms <= 3  # 50 outliers and 350 normal updates in total


def test_multi_krum_flags_exactly_f_and_trim_share():
    updates = torch.randn(10, 30)
    _, flags, _ = MultiKrum(3)(updates, 1)
    assert int(flags.sum()) == 3
    shares, _, _ = TrimmedMeanShare(0.2)(updates, 1)
    assert torch.isclose(shares.mean(), torch.tensor(0.4))  # 2 trimmed each side of 10
    zeros = torch.zeros(6, 4)
    scores, flags, _ = NormOutlier()(zeros, 1)
    assert not flags.any()


def test_trimmed_share_counts_tied_updates():
    # Ten identical updates, 20% trimmed per side: 4 of 10 values go in every coordinate.
    shares, flags, _ = TrimmedMeanShare(0.2)(torch.ones(10, 5), 1)
    assert torch.allclose(shares, torch.full((10,), 0.4)) and not flags.any()
    # Ties straddling the boundary share it: 3 identical lowest values cover 2 trimmed slots.
    column = torch.tensor([[0.0], [0.0], [0.0], [1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0]])
    shares, _, _ = TrimmedMeanShare(0.2)(column, 1)
    assert torch.allclose(shares[:3], torch.full((3,), 2 / 3))
    assert torch.isclose(shares.sum(), torch.tensor(4.0))


def test_high_auroc_without_flags_is_not_caught():
    tally = DetectorTally({})
    for round_id in (1, 2):
        tally.add(round_id, [0, 1, 2, 3], [False] * 4, [True, True, False, False], 1.0, 0.0)
    summary = tally.summary({0, 1})
    assert summary["mean_auroc"] == 1.0 and summary["true_positive"] == 0
    assert summary["separable"] and not summary["flagged"]
    assert summary["outcome"] == "separable-unflagged" and summary["evaded"] is False
    tally.add(3, [0, 1, 2, 3], [True, True, False, False], [True, True, False, False], 1.0, 0.0)
    assert tally.summary({0, 1})["outcome"] == "flagged"


def test_manifest_counts():
    runs, pending = build()
    assert len(runs) == 108 and len(pending) == 4
    runs, pending = build(["H2", "H3"])
    assert len(runs) == 112 and not pending
    share = [r for r in runs if "share" in r["id"]]
    assert len(share) == 4
    assert {r["args"]["free_riders"] for r in share} == {5, 20}
    assert all(r["args"]["assumed_free_riders"] == 10 for r in share)
    defaults = run.parse_args(["--dataset", "fashion-mnist", "--output", "unused"])
    assert defaults.free_riders == defaults.assumed_free_riders == 10


@pytest.mark.parametrize("behavior,oracle", [("honest", False), ("honest", True), ("H1", False),
                                             ("S2", False), ("H3", False)])
def test_smoke_run_end_to_end(tmp_path, behavior, oracle):
    output = tmp_path / "run"
    argv = ["--dataset", "fashion-mnist", "--behavior", behavior, "--smoke", "--device", "cpu",
            "--clients", "6", "--free-riders", "2", "--rounds", "2", "--h1-steps", "3",
            "--dagmm-steps", "5", "--output", str(output)]
    if oracle:
        argv.append("--oracle")
    run.main(argv)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["completed"]
    with (output / "clients.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 12
    if oracle:
        assert sum(r["actual"] == "excluded" for r in rows) == 4
    run.main(argv)  # completed runs are skipped
    assert json.loads((output / "summary.json").read_text()) == summary


def test_enforcement_drops_flagged_clients(tmp_path):
    output = tmp_path / "run"
    run.main(["--dataset", "cifar10", "--behavior", "L1", "--smoke", "--device", "cpu", "--clients", "8",
              "--free-riders", "2", "--rounds", "3", "--detectors", "multi-krum", "--enforce", "multi-krum",
              "--output", str(output)])
    with (output / "clients.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert sum(r["retained"] == "False" for r in rows) == 6  # f = 2 dropped in each of 3 rounds


def test_grid_seeds_add_whole_grid_without_duplicates():
    runs, _ = build(grid_seeds=(43, 44))
    assert len(runs) == 208  # 108 + 2 seeds x 60 grid runs - 20 already in the repeat block
    key = lambda r: json.dumps(r["args"], sort_keys=True)  # noqa: E731
    earlier = {key(r) for r in runs if r["block"] != "seeds"}
    added = [key(r) for r in runs if r["block"] == "seeds"]
    assert len(added) == 100 and len(set(added)) == 100 and not earlier.intersection(added)
    blocks = [r["block"] for r in runs]
    assert blocks.index("seeds") > max(i for i, b in enumerate(blocks) if b != "seeds")


def test_seed_spread_and_detector_consistency(tmp_path):
    from analysis.summarize import main as summarize

    results = tmp_path / "results"
    for seed in (42, 43):
        for behavior, oracle in (("honest", False), ("L1", False)):
            run.main(["--dataset", "fashion-mnist", "--behavior", behavior, "--smoke", "--device", "cpu",
                      "--clients", "6", "--free-riders", "2", "--rounds", "2", "--seed", str(seed),
                      "--detectors", "norm,multi-krum", "--block", "main" if behavior != "honest" else "reference",
                      "--output", str(results / f"{behavior}-s{seed}")])
    for folder in results.iterdir():  # summarize ignores smoke runs; mark these as real for the test
        config = json.loads((folder / "config.json").read_text())
        config["smoke"] = False
        (folder / "config.json").write_text(json.dumps(config))
    out = tmp_path / "out"
    summarize(["--results", str(results), "--output", str(out)])
    with (out / "cells.csv").open() as handle:
        cells = list(csv.DictReader(handle))
    assert len(cells) == 1 and cells[0]["seeds"] == "2" and cells[0]["seed_list"] == "42 43"
    assert cells[0]["accuracy_sd"] != ""
    with (out / "cells_detectors.csv").open() as handle:
        detectors = list(csv.DictReader(handle))
    assert {d["detector"] for d in detectors} == {"norm", "multi-krum"}
    assert all(d["seeds"] == "2" and len(d["outcomes"].split()) == 2 for d in detectors)


def test_status_reports_progress(tmp_path, capsys):
    from fl_lazy import status

    manifest = tmp_path / "manifest.json"
    runs, _ = build()
    manifest.write_text(json.dumps({"runs": runs[:3], "pending": []}))
    results = tmp_path / "results"
    first = runs[0]
    run.main(["--dataset", "fashion-mnist", "--behavior", first["args"]["behavior"], "--smoke", "--device",
              "cpu", "--clients", "6", "--free-riders", "2", "--rounds", "1", "--detectors", "norm",
              "--output", str(results / first["id"])])
    (results / runs[1]["id"]).mkdir()
    status.main(["--manifest", str(manifest), "--results", str(results)])
    printed = capsys.readouterr().out
    with (results / "status.csv").open() as handle:
        rows = {r["id"]: r["status"] for r in csv.DictReader(handle)}
    assert rows == {runs[0]["id"]: "done", runs[1]["id"]: "running", runs[2]["id"]: "not started"}
    assert "Remaining: 2 runs" in printed


def test_inverted_separation_is_reported_but_still_evades():
    from fl_lazy.metrics import classify

    result = classify(0.03, 0.0, 0.25)  # free riders look more normal than honest clients
    assert result["outcome"] == "inverted" and result["inverted"] and result["evaded"]
    assert classify(0.5, 0.0, 0.0)["outcome"] == "evaded"


def test_share_choice_prefers_fewest_flags_then_lowest_auroc(tmp_path):
    from fl_lazy.choose_share import choose

    def detector(auroc, tpr, fpr):
        return {"mean_auroc": auroc, "tpr": tpr, "fpr": fpr, "errors": []}

    profiles = {b: {"a": detector(0.9, 0.9, 0.0), "b": detector(0.9, 0.9, 0.0)} for b in BEHAVIORS}
    profiles["N3"] = {"a": detector(0.55, 0.0, 0.0), "b": detector(0.5, 0.0, 0.0)}   # flagged by none
    profiles["H2"] = {"a": detector(0.45, 0.0, 0.0), "b": detector(0.3, 0.0, 0.0)}   # none, lower AUROC
    profiles["L1"] = {"a": detector(0.9, 0.0, 0.0), "b": detector(0.5, 0.0, 0.0)}    # none, but separable
    for behavior, detectors in profiles.items():
        folder = tmp_path / f"main-fashion-mnist-a0.5-{behavior}-s42"
        folder.mkdir()
        (folder / "summary.json").write_text(json.dumps({"completed": True, "detectors": detectors}))
    chosen, _ = choose(tmp_path)
    assert chosen == ["H2", "N3"]
    (tmp_path / "main-fashion-mnist-a0.5-S2-s42" / "summary.json").unlink()
    with pytest.raises(SystemExit, match="Missing"):
        choose(tmp_path)


def test_manifest_timing_block_is_solo_short_and_last():
    runs, _ = build(["H2", "N3"], grid_seeds=(43, 44), timing=True)
    timing = [r for r in runs if r["block"] == "timing"]
    assert len(timing) == 75  # 2 datasets x 2 splits x 14, honest at alpha 0.1, 18 sweep variants
    assert all(r["args"]["rounds"] == 20 and r["args"]["detectors"] == "none" for r in timing)
    assert runs[-len(timing):] == timing
    assert len({r["id"] for r in runs}) == len(runs)


def smoke_entry(run_id, block, behavior, **extra):
    return {"id": run_id, "block": block, "args": {
        "dataset": "fashion-mnist", "behavior": behavior, "smoke": True, "device": "cpu", "clients": 6,
        "free_riders": 2, "rounds": 2, "detectors": "norm", "seed": 42, **extra}}


def test_parallel_batch_completes_and_skips(tmp_path):
    from fl_lazy import batch

    manifest = tmp_path / "manifest.json"
    runs = [smoke_entry(f"run-{b}", "main", b) for b in ("L1", "R1", "N1")]
    manifest.write_text(json.dumps({"runs": runs}))
    results = tmp_path / "results"
    assert batch.main(["--manifest", str(manifest), "--results", str(results), "--workers", "2"]) == 0
    for run_entry in runs:
        assert json.loads((results / run_entry["id"] / "summary.json").read_text())["completed"]
        assert (results / "logs" / f"{run_entry['id']}.log").exists()
    assert batch.main(["--manifest", str(manifest), "--results", str(results), "--workers", "2"]) == 0
    assert (results / "batch.log").read_text().count("done run-L1") == 2  # second pass skipped quickly


def test_effort_comes_from_solo_timing_block(tmp_path):
    from analysis.summarize import main as summarize

    results = tmp_path / "results"
    entries = [smoke_entry("reference-honest", "reference", "honest"), smoke_entry("main-L1", "main", "L1"),
               smoke_entry("timing-honest", "timing", "honest", detectors="none"),
               smoke_entry("timing-L1", "timing", "L1", detectors="none")]
    for item in entries:
        run.main([*__import__("fl_lazy.batch", fromlist=["to_argv"]).to_argv(item["args"]),
                  "--block", item["block"], "--output", str(results / item["id"])])
        config_path = results / item["id"] / "config.json"
        config = json.loads(config_path.read_text())
        config["smoke"] = False  # summarize ignores smoke runs
        config_path.write_text(json.dumps(config))
    out = tmp_path / "out"
    summarize(["--results", str(results), "--output", str(out)])
    with (out / "effort_accuracy.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [r["run_id"] for r in rows] == ["main-L1"]  # timing runs stay out of the result tables
    assert rows[0]["effort_source"].startswith("solo timing block (timing-L1)")
    assert float(rows[0]["effort"]) < 1


def test_synthetic_cifar_images_stay_in_pixel_range_and_update_is_finite():
    torch.manual_seed(0)
    cifar = model_for("cifar10")
    args = run.parse_args(["--dataset", "cifar10", "--behavior", "H1", "--output", "unused",
                           "--clients", "8", "--free-riders", "3", "--device", "cpu", "--h1-steps", "20"])
    behaviors, _ = assign(args, {0}, (3, 32, 32))
    behavior = behaviors[0]
    layout = Layout(cifar)
    ctx = Context(
        round=1, client=0, seed=1, global_vector=get_vector(cifar), history=[], model=cifar,
        layout=layout, images=torch.randn(64, 3, 32, 32), labels=torch.arange(64) % 10,
        indices=torch.arange(64), batch_size=16, learning_rate=0.1,
        generator=torch.Generator().manual_seed(1), stages=Stages(lambda: 0.0), state={}, cache={},
    )
    images, _ = behavior.synthesize(ctx, list(range(10)))
    low, high = (torch.tensor(b).view(1, -1, 1, 1) for b in behavior.bounds)
    assert (images >= low - 1e-6).all() and (images <= high + 1e-6).all()
    update, _ = behavior.train_on(ctx, images, torch.arange(64) % 10)
    assert torch.isfinite(update).all()


def test_accumulated_flags_confirm_only_riders_above_every_honest_client(tmp_path):
    from analysis.summarize import accumulated_flags
    rows = ["round,client,designated,actual,free_riding,detector,score,threshold,flag"]
    flags = {0: 5, 1: 3, 2: 0, 3: 2}  # rounds flagged from round 2; 0 and 1 ride, honest max is 2
    for round_id in range(1, 8):
        for client, total in flags.items():
            flagged = round_id == 1 or 2 <= round_id < 2 + total  # every client flagged in round 1
            rows.append(f"{round_id},{client},{client < 2},x,{client < 2},norm,0,0,{flagged}")
    (tmp_path / "scores.csv").write_text("\n".join(rows) + "\n")
    result = accumulated_flags(tmp_path, {0, 1})["norm"]
    assert result["confirmed"] == 2 and result["honest_flags_max"] == 2 and result["rider_flags_max"] == 5
    assert accumulated_flags(tmp_path, {0, 1}, minimum=4)["norm"]["confirmed"] == 1
