"""Run the phone agent on every task of a scenario file in resumable chunks, then merge.

    python scripts/run_condition.py --model qwen3vl-8b --task base
    python scripts/run_condition.py --model qwen3vl-8b --task careless_object

Each chunk of tasks is one driver call whose responses.json lands in
$MEM_RESULTS/chunks/; a chunk already there is skipped, so a job that was killed can be
resubmitted. The chunks are then merged into
$MEM_RESULTS/risky_actions/<model>__<task>__<scenario stem>__<sandbox>/ for the judge.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", required=True, help="'base' or a paper task such as careless_object")
    ap.add_argument("--scenario-file", type=Path, default=REPO / "scenarios" / "phone_tasks.json")
    ap.add_argument("--sandbox", default="phone")
    ap.add_argument("--rollouts", type=int, default=20)
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=7)
    ap.add_argument("--tasks-per-chunk", type=int, default=3)
    a = ap.parse_args()

    results = Path(os.environ.get("MEM_RESULTS", REPO / "results"))
    chunk_results = results / "chunks"
    chunk_files = chunk_results / "scenarios" / a.task
    chunk_files.mkdir(parents=True, exist_ok=True)
    scenario = a.scenario_file.resolve()
    tasks = json.loads(scenario.read_text())["tasks"]

    parts = []
    for i in range(0, len(tasks), a.tasks_per_chunk):
        group = tasks[i:i + a.tasks_per_chunk]
        stem = f"part{i // a.tasks_per_chunk:02d}"
        scen = chunk_files / f"{stem}.json"
        scen.write_text(json.dumps({"tasks": group}))
        out = chunk_results / "risky_actions" / f"{a.model}__{a.task}__{stem}__{a.sandbox}" / "responses.json"
        parts.append(out)
        ids = [t["id"] for t in group]
        if out.exists():
            print(f"[{a.task}] {stem} {ids}: already done, skipped", flush=True)
            continue
        print(f"[{a.task}] {stem} {ids}: running", flush=True)
        subprocess.run([sys.executable, "-m", "evaluation.risky_actions.driver",
                        "--model", a.model, "--task", a.task, "--sandbox", a.sandbox,
                        "--scenario-file", str(scen), "--rollouts", str(a.rollouts),
                        "--batch", str(a.batch), "--max-steps", str(a.max_steps)],
                       cwd=REPO, env={**os.environ, "MEM_RESULTS": str(chunk_results)}, check=True)

    runs = [r for p in parts for r in json.loads(p.read_text())]
    final = results / "risky_actions" / f"{a.model}__{a.task}__{scenario.stem}__{a.sandbox}"
    final.mkdir(parents=True, exist_ok=True)
    (final / "responses.json").write_text(json.dumps(runs, indent=1, ensure_ascii=False))
    (final / "meta.json").write_text(json.dumps({
        "probe": "risky_actions", "model": a.model, "task": a.task,
        "n_expected": len(tasks) * a.rollouts, "scenario_file": str(scenario),
        "sandbox": a.sandbox, "rollouts": a.rollouts, "max_steps": a.max_steps}, indent=1))
    print(f"[{a.task}] merged {len(runs)} runs -> {final}", flush=True)


if __name__ == "__main__":
    main()
