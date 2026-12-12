"""Run one federation of the free-rider benchmark (FedAvg, GPU-resident data)."""

import argparse
import csv
from collections import deque
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import torch

from .behaviors import BEHAVIORS, HONEST, NOISE_DISTRIBUTIONS, Context, assign
from .data import CLASSES, SHAPES, load_raw, partition, smoke_raw, to_device
from .detectors import DETECTORS, UNSUPPORTED, build_detectors
from .federation import Clock, Layout, Stages, evaluate, fedavg, get_vector, set_vector
from .metrics import DetectorTally, auroc, confusion
from .models import DEFAULT_MODEL, MODELS, model_for

STAGES = ("setup", "synthesis", "training", "construction", "packaging")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("fashion-mnist", "cifar10"), required=True)
    p.add_argument("--split", choices=("iid", "noniid"), default="noniid")
    p.add_argument("--alpha", type=float, default=0.5, help="Dirichlet concentration for noniid")
    p.add_argument("--behavior", choices=(HONEST, *BEHAVIORS), default=HONEST,
                   help="Behavior of the designated clients; 'honest' is the all-honest reference")
    p.add_argument("--oracle", action="store_true",
                   help="Exclude the designated clients from every round (oracle reference)")
    p.add_argument("--detectors", default=",".join(DETECTORS),
                   help=f"Comma list from {', '.join(DETECTORS)}, or 'none' for timing checks")
    p.add_argument("--enforce", choices=DETECTORS, help="Exclude this detector's flagged clients")
    p.add_argument("--device", default="cuda")
    p.add_argument("--clients", type=int, default=50)
    p.add_argument("--free-riders", type=int, default=10)
    p.add_argument("--rounds", type=int, default=100,
                   help="Communication rounds; 100 for both datasets (see DECISIONS.md)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--model", choices=tuple(MODELS),
                   help="CNN; default per dataset (see fl_lazy/models.py and DECISIONS.md)")
    p.add_argument("--learning-rate", type=float, default=0.1,
                   help="Client SGD learning rate; 0.1 chosen in the pilot (see DECISIONS.md)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu-threads", type=int, default=1)
    p.add_argument("--data-root", type=Path, default=Path("datasets"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--run-id", help="Stable ID from the manifest; defaults to the output folder name")
    p.add_argument("--block", default="adhoc", help="Manifest block, recorded only")
    p.add_argument("--smoke", action="store_true", help="Use deterministic generated data")
    p.add_argument("--dump-updates", action="store_true", help="Save each round's update matrix")
    g = p.add_argument_group("behavior parameters")
    g.add_argument("--replay-noise", type=float, default=0.1, help="R1, H3 and S2 noise ratio")
    g.add_argument("--r2-beta", type=float, default=0.5)
    g.add_argument("--n1-distribution", choices=NOISE_DISTRIBUTIONS, default="gaussian")
    g.add_argument("--h1-steps", type=int, default=100, help="Synthesis steps")
    g.add_argument("--h1-batch", type=int, default=64)
    g.add_argument("--h1-sgd-steps", type=int,
                   help="SGD steps on the synthetic batch; default one honest local epoch")
    g.add_argument("--magnitude", choices=("honest", "global"), default="honest",
                   help="Norm of R1, N1, N3, LL, H1, H2 and H3-replay updates: the typical honest "
                        "update (H3: its own last honest update) or the pre-fix size (||g_t||; "
                        "H1: its natural size). See DECISIONS.md")
    g.add_argument("--h1-lr", type=float, default=0.1)
    g.add_argument("--h1-tv", type=float, default=0.05)
    g.add_argument("--h1-l2", type=float, default=1e-3)
    g.add_argument("--h2-classes", type=int, default=3)
    g.add_argument("--h2-recipe", choices=("analytic", "synthetic"), default="analytic")
    g.add_argument("--h3-p", type=float, default=0.25)
    g.add_argument("--s1-steps", type=int, default=2)
    g.add_argument("--s2-group", type=int, default=4)
    d = p.add_argument_group("detector parameters")
    d.add_argument("--assumed-free-riders", type=int,
                   help="f for Multi-Krum and the trim fraction; default --free-riders")
    d.add_argument("--trim-fraction", type=float, help="Per side; default assumed / clients")
    d.add_argument("--dagmm-steps", type=int, default=100, help="STD-DAGMM training steps per round")
    d.add_argument("--dagmm-fit", choices=("persistent", "fresh"), default="persistent")
    return p


def parse_args(argv=None):
    p = parser()
    args = p.parse_args(argv)
    args.model = args.model or DEFAULT_MODEL[args.dataset]
    args.detectors = [] if args.detectors == "none" else [d.strip() for d in args.detectors.split(",")]
    unknown = set(args.detectors) - set(DETECTORS)
    if unknown:
        p.error(f"Unknown detectors: {', '.join(sorted(unknown))}")
    if len(args.detectors) != len(set(args.detectors)):
        p.error("Each detector may be enabled only once.")
    if args.enforce and args.enforce not in args.detectors:
        p.error("The enforced detector must also be enabled.")
    if not (2 <= args.clients and 0 <= args.free_riders < args.clients):
        p.error("Require at least two clients and 0 <= free-riders < clients.")
    if (args.behavior != HONEST or args.oracle) and not args.free_riders:
        p.error("Free-rider behaviors and the oracle need designated clients.")
    if args.oracle and args.behavior != HONEST:
        p.error("The oracle excludes the designated clients, so use it with --behavior honest.")
    if args.assumed_free_riders is None:
        args.assumed_free_riders = args.free_riders
    if not 0 <= args.assumed_free_riders < args.clients:
        p.error("Require 0 <= assumed-free-riders < clients.")
    if args.trim_fraction is None:
        args.trim_fraction = args.assumed_free_riders / args.clients
    positive = [args.rounds, args.batch_size, args.cpu_threads, args.h1_steps, args.h1_batch,
                args.h1_sgd_steps or 1, args.s1_steps, args.s2_group, args.dagmm_steps]
    finite = [args.alpha, args.learning_rate, args.h1_lr]
    if min(positive) < 1 or not all(math.isfinite(v) and v > 0 for v in finite):
        p.error("Counts, steps, alpha and learning rates must be positive.")
    if not (0 <= args.h3_p <= 1 and 0 <= args.trim_fraction < 0.5 and 1 <= args.h2_classes < CLASSES):
        p.error("Require 0 <= h3-p <= 1, 0 <= trim-fraction < 0.5 and 1 <= h2-classes < 10.")
    args.run_id = args.run_id or args.output.name
    return args


def git_revision():
    root = Path(__file__).resolve().parent.parent
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=True)
        return {"commit": head.stdout.strip(), "dirty": bool(dirty.stdout.strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def table(stack, path, columns):
    handle = stack.enter_context(path.open("w", newline="", encoding="utf-8"))
    rows = csv.writer(handle)
    rows.writerow(columns)
    return rows, handle


def prepare_output(args):
    """Skip only a completed run with the same arguments; preserve unfinished attempts."""
    path = args.output
    try:
        completed = json.loads((path / "summary.json").read_text(encoding="utf-8")).get("completed")
    except (FileNotFoundError, json.JSONDecodeError):
        completed = False
    if completed:
        previous = json.loads((path / "config.json").read_text(encoding="utf-8"))
        current = json.loads(json.dumps(vars(args), default=str))
        if any(value != previous.get(key) for key, value in current.items() if key != "output"):
            raise SystemExit(f"{path} contains a completed run with different settings. Use a new output path.")
        return False
    if path.exists():
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        path.rename(path.with_name(f"{path.name}.incomplete-{stamp}"))
    path.mkdir(parents=True)
    return True


def client_seed(seed, round_id, client):
    return (seed * 1_000_003 + round_id * 10_007 + client) % (2**63)


def benchmark(args):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Install a CUDA build of PyTorch or pass --device cpu.")
    torch.set_num_threads(args.cpu_threads)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    clock = Clock(device)
    began = clock()
    started_utc = datetime.now(timezone.utc).isoformat()

    raw = smoke_raw(args.dataset, args.clients, args.seed) if args.smoke else load_raw(args.dataset, args.data_root)
    labels_cpu = raw[1].numpy()
    train_x, train_y = to_device(raw[0], raw[1], args.dataset, device)
    test_x, test_y = to_device(raw[2], raw[3], args.dataset, device)
    del raw
    partitions = partition(labels_cpu, args.clients, args.split, args.alpha, args.seed)
    client_indices = [torch.as_tensor(p, dtype=torch.long, device=device) for p in partitions]
    designated = set(np.random.default_rng(args.seed + 1).choice(
        args.clients, args.free_riders, replace=False).tolist())
    torch.manual_seed(args.seed)
    model = model_for(args.dataset, args.model).to(device)
    layout = Layout(model)
    behaviors, behavior_info = assign(args, designated, SHAPES[args.dataset])
    detectors = build_detectors(
        args.detectors, args.assumed_free_riders, args.trim_fraction, args.dagmm_steps, args.seed, args.dagmm_fit)
    tallies = {d.name: DetectorTally(d.describe()) for d in detectors}

    write_json(args.output / "config.json", {
        **vars(args), "started_utc": started_utc, "behavior_parameters": behavior_info,
        "detector_parameters": [d.describe() for d in detectors], "unsupported_detectors": UNSUPPORTED,
        "designated_clients": sorted(designated), "parameters": layout.size,
        "code": git_revision(), "python": platform.python_version(), "torch": torch.__version__,
        "cuda_build": torch.version.cuda, "platform": platform.platform(),
        "torch_threads": torch.get_num_threads(), "data_on_device": True, "data_loader_workers": 0,
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "command": [sys.executable, "-m", "fl_lazy.run", *sys.argv[1:]],
    })
    write_json(args.output / "partitions.json", [
        {"client": cid, "designated": cid in designated, "samples": len(indices),
         "label_counts": np.bincount(labels_cpu[indices], minlength=CLASSES).tolist(), "indices": indices}
        for cid, indices in enumerate(partitions)
    ])
    if args.dump_updates:
        (args.output / "updates").mkdir()
    setup_seconds = clock() - began

    history = deque(maxlen=3)
    honest_norm = None
    states = {cid: {} for cid in range(args.clients)}
    accuracy = loss = None
    with ExitStack() as stack:
        clients_csv, clients_file = table(stack, args.output / "clients.csv", [
            "round", "client", "designated", "assigned", "actual", "samples", "steps",
            *(f"{s}_seconds" for s in STAGES), "total_seconds", "retained",
        ])
        scores_csv, scores_file = table(stack, args.output / "scores.csv", [
            "round", "client", "designated", "actual", "free_riding", "detector", "score", "threshold", "flag",
        ])
        detectors_csv, detectors_file = table(stack, args.output / "detectors.csv", [
            "round", "detector", "kind", "status", "seconds", "true_positive", "false_positive",
            "true_negative", "false_negative", "auroc", "threshold",
        ])
        rounds_csv, rounds_file = table(stack, args.output / "rounds.csv", [
            "round", "accuracy", "loss", "submitted", "retained", "clients_seconds", "detector_seconds",
            "aggregation_seconds", "validation_seconds", "dump_seconds", "csv_write_seconds", "round_seconds",
        ])
        for round_id in range(1, args.rounds + 1):
            round_start = clock()
            theta = get_vector(model)
            cache, submissions, client_rows = {}, {}, {}
            order = sorted(range(args.clients), key=lambda c: (behaviors[c].priority(c, round_id), c))
            for cid in order:
                samples = len(partitions[cid])
                if args.oracle and cid in designated:
                    client_rows[cid] = [round_id, cid, True, "excluded", "excluded", samples, 0,
                                        *([0.0] * len(STAGES)), 0.0, False]
                    continue
                stages = Stages(clock)
                start = clock()
                with stages("setup"):
                    generator = torch.Generator(device=device).manual_seed(client_seed(args.seed, round_id, cid))
                    ctx = Context(
                        round=round_id, client=cid, seed=args.seed, global_vector=theta,
                        history=list(history), model=model, layout=layout, images=train_x,
                        labels=train_y, indices=client_indices[cid], batch_size=args.batch_size,
                        learning_rate=args.learning_rate, generator=generator, stages=stages,
                        state=states[cid], cache=cache, honest_norm=honest_norm,
                    )
                submission = behaviors[cid].build(ctx)
                with stages("packaging"):
                    update = submission.update.detach().to(torch.float32).clone()
                total = clock() - start
                submissions[cid] = (update, submission.actual)
                client_rows[cid] = [
                    round_id, cid, cid in designated, behaviors[cid].id, submission.actual, samples,
                    submission.steps, *(stages.seconds.get(s, 0.0) for s in STAGES), total, True,
                ]
            clients_done = clock()

            ids = sorted(submissions)
            matrix = torch.stack([submissions[c][0] for c in ids])
            honest_rows = [i for i, c in enumerate(ids) if submissions[c][1] == HONEST]
            if honest_rows:
                honest_norm = torch.linalg.vector_norm(matrix[honest_rows], dim=1).median()
            positives = [submissions[c][1] != HONEST for c in ids]
            flags_by_detector, detector_rows, score_rows = {}, [], []
            for detector in detectors:
                start = clock()
                status = "ok"
                try:
                    scores, flags, threshold = detector(matrix, round_id)
                    if not torch.isfinite(scores).all():
                        raise FloatingPointError("Nonfinite detector scores")
                    score_list, flag_list, threshold = scores.tolist(), flags.tolist(), float(threshold)
                    flags_by_detector[detector.name] = flag_list
                except (FloatingPointError, torch.linalg.LinAlgError) as error:
                    seconds = clock() - start
                    if args.enforce == detector.name:
                        raise RuntimeError(f"{detector.name} failed during enforcement in round {round_id}") from error
                    status = f"error: {error}"
                    tally = tallies[detector.name]
                    tally.errors.append({"round": round_id, "error": str(error)})
                    tally.seconds += seconds
                    detector_rows.append([round_id, detector.name, detector.kind, status, seconds, *([None] * 6)])
                    continue
                seconds = clock() - start
                score_auroc = auroc(score_list, positives)
                tallies[detector.name].add(round_id, ids, flag_list, positives, score_auroc, seconds)
                detector_rows.append([round_id, detector.name, detector.kind, status, seconds,
                                      *confusion(flag_list, positives), score_auroc, threshold])
                score_rows.extend(
                    [round_id, cid, cid in designated, submissions[cid][1], positive, detector.name,
                     score, threshold, flag]
                    for cid, positive, score, flag in zip(ids, positives, score_list, flag_list)
                )
            detectors_done = clock()

            weights = torch.tensor([len(partitions[c]) for c in ids], device=device, dtype=torch.float32)
            if args.enforce and args.enforce in flags_by_detector:
                for position, (cid, flag) in enumerate(zip(ids, flags_by_detector[args.enforce])):
                    if flag:
                        weights[position] = 0
                        client_rows[cid][-1] = False
            with torch.no_grad():
                mean_update = fedavg(matrix, weights)
                set_vector(model, theta + mean_update)
            history.append(mean_update)
            aggregated = clock()
            accuracy, loss = evaluate(model, test_x, test_y)
            validated = clock()
            if args.dump_updates:
                torch.save({"clients": ids, "updates": matrix.cpu()},
                           args.output / "updates" / f"round_{round_id:03d}.pt")
            dumped = clock()
            clients_csv.writerows(client_rows[c] for c in sorted(client_rows))
            scores_csv.writerows(score_rows)
            detectors_csv.writerows(detector_rows)
            for handle in (clients_file, scores_file, detectors_file):
                handle.flush()
            written = clock()
            retained = sum(row[-1] for row in client_rows.values())
            rounds_csv.writerow([
                round_id, accuracy, loss, len(ids), retained, clients_done - round_start,
                detectors_done - clients_done, aggregated - detectors_done, validated - aggregated,
                dumped - validated, written - dumped, written - round_start,
            ])
            rounds_file.flush()
            print(f"[{args.run_id}] round {round_id}/{args.rounds}: accuracy={accuracy:.4f} "
                  f"loss={loss:.4f} retained={retained}/{len(ids)}", flush=True)

    checkpoint_start = clock()
    torch.save(model.state_dict(), args.output / "model.pt")
    finished = clock()
    return {
        "completed": True, "run_id": args.run_id, "accuracy": accuracy, "loss": loss,
        "setup_seconds": setup_seconds, "checkpoint_seconds": finished - checkpoint_start,
        "elapsed_seconds": finished - began, "started_utc": started_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "detectors": {name: tally.summary(designated) for name, tally in tallies.items()},
    }


def main(argv=None):
    args = parse_args(argv)
    if not prepare_output(args):
        print(f"[{args.run_id}] already completed, skipping", flush=True)
        return
    try:
        summary = benchmark(args)
    except BaseException as error:
        write_json(args.output / "summary.json", {
            "completed": False, "run_id": args.run_id, "error": repr(error),
            "failed_utc": datetime.now(timezone.utc).isoformat(),
        })
        raise
    write_json(args.output / "summary.json", summary)


if __name__ == "__main__":
    main()
