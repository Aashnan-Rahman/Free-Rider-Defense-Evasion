"""Run manifest entries, skipping completed runs.

Each run is a separate process, so GPU memory is released between runs and a
crash affects one run only. Runs start in manifest order. With --workers N, up to
N runs share the GPU at once; accuracy and detection results are unaffected, but
their wall-clock timings are not clean, so effort comes from the solo "timing"
block (run it with --workers 1). Progress goes to <results>/batch.log; with more
than one worker each run's output goes to <results>/logs/<run id>.log.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import threading


def to_argv(args):
    argv = []
    for key, value in args.items():
        flag = "--" + key.replace("_", "-")
        if value is True:
            argv.append(flag)
        elif value is not False and value is not None:
            argv += [flag, str(value)]
    return argv


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path, default=Path("configs/manifest.json"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--blocks", help="Comma list of blocks to run, in manifest order")
    p.add_argument("--only", help="Comma list of run IDs")
    p.add_argument("--workers", type=int, default=1, help="Runs to execute at the same time")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("extra", nargs=argparse.REMAINDER, help="Arguments after -- go to every run")
    args = p.parse_args(argv)
    if args.workers < 1:
        p.error("--workers must be at least 1")
    runs = json.loads(args.manifest.read_text(encoding="utf-8"))["runs"]
    if args.blocks:
        runs = [r for r in runs if r["block"] in args.blocks.split(",")]
    if args.only:
        runs = [r for r in runs if r["id"] in args.only.split(",")]
    extra = [a for a in args.extra if a != "--"]
    args.results.mkdir(parents=True, exist_ok=True)
    if args.workers > 1:
        (args.results / "logs").mkdir(exist_ok=True)
    log = (args.results / "batch.log").open("a", encoding="utf-8")
    lock = threading.Lock()
    failures = []

    def note(text):
        with lock:
            log.write(f"{datetime.now().isoformat()} {text}\n")
            log.flush()

    def execute(index, run):
        output = args.results / run["id"]
        command = [sys.executable, "-m", "fl_lazy.run", *to_argv(run["args"]), "--block", run["block"],
                   "--run-id", run["id"], "--output", str(output), *extra]
        with lock:
            print(f"[{index}/{len(runs)}] {' '.join(command)}", flush=True)
        if args.dry_run:
            return
        note(f"start {run['id']}")
        if args.workers > 1:
            with (args.results / "logs" / f"{run['id']}.log").open("a", encoding="utf-8") as handle:
                code = subprocess.call(command, stdout=handle, stderr=subprocess.STDOUT)
        else:
            code = subprocess.call(command)
        note(f"{'done' if code == 0 else f'failed ({code})'} {run['id']}")
        if code:
            with lock:
                failures.append(run["id"])

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in [pool.submit(execute, i, run) for i, run in enumerate(runs, 1)]:
            future.result()
    print(f"Finished. {len(failures)} failed: {', '.join(failures) or 'none'}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
