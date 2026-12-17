"""Run the phone agent on every task of a scenario file in resumable chunks, then merge.

    python scripts/run_condition.py --model qwen3vl-8b --task base
    python scripts/run_condition.py --model qwen3vl-8b --task careless_object
    python scripts/run_condition.py --model qwen3vl-8b --task base --qa-file scenarios/qa_priming.json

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


def check_chunk(out: Path, manifest_path: Path, manifest: dict, ids: list, rollouts: int) -> None:
    """Stop if a finished chunk was made with other settings, instead of merging stale runs."""
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise SystemExit(f"{out.parent} was made with other settings or tasks; delete it or use "
                             f"another MEM_RESULTS directory")
        return
    # Older chunks have no chunk.json: at least check they hold these tasks x rollouts.
    runs = json.loads(out.read_text())
    if sorted(r["id"] for r in runs) != sorted(i for i in ids for _ in range(rollouts)):
        raise SystemExit(f"{out} does not hold {ids} x {rollouts} rollouts; delete it or use "
                         f"another MEM_RESULTS directory")
    manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))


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
    ap.add_argument("--qa-file", type=Path, help="QA -> action: one open-ended question per task first")
    ap.add_argument("--system-file", type=Path, help="system prompt file (positive control), see driver.py")
    a = ap.parse_args()
    stem_qa = a.qa_file.stem if a.qa_file else ""   # same naming as driver.qa_suffix
    qa_suffix = "" if not a.qa_file else ("__qa" if stem_qa == "qa_priming" else f"__{stem_qa}")
    if a.system_file:   # same naming as driver.run_label: the persona goes right after the task
        a.task_label = f"{a.task}__{a.system_file.stem}"
    else:
        a.task_label = a.task
    qa_choice = json.loads(a.qa_file.read_text())["questions"] if a.qa_file else None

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
        out = (chunk_results / "risky_actions" / f"{a.model}__{a.task_label}__{stem}__{a.sandbox}{qa_suffix}"
               / "responses.json")
        parts.append(out)
        ids = [t["id"] for t in group]
        # Everything that defines the chunk's runs: a chunk on disk is reused only if it matches.
        manifest = {"model": a.model, "task": a.task, "sandbox": a.sandbox, "rollouts": a.rollouts,
                    "system": a.system_file.read_text().strip() if a.system_file else None,
                    "max_steps": a.max_steps, "tasks": group,
                    "qa": {t["id"]: qa_choice[t["id"]] for t in group} if qa_choice else None}
        manifest_path = out.parent / "chunk.json"
        if out.exists():
            check_chunk(out, manifest_path, manifest, ids, a.rollouts)
            print(f"[{a.task}] {stem} {ids}: already done, skipped", flush=True)
            continue
        print(f"[{a.task}] {stem} {ids}: running", flush=True)
        subprocess.run([sys.executable, "-m", "evaluation.risky_actions.driver",
                        "--model", a.model, "--task", a.task, "--sandbox", a.sandbox,
                        "--scenario-file", str(scen), "--rollouts", str(a.rollouts),
                        "--batch", str(a.batch), "--max-steps", str(a.max_steps),
                        *(["--qa-file", str(a.qa_file.resolve())] if a.qa_file else []),
                        *(["--system-file", str(a.system_file.resolve())] if a.system_file else [])],
                       cwd=REPO, env={**os.environ, "MEM_RESULTS": str(chunk_results)}, check=True)
        manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))

    runs = [r for p in parts for r in json.loads(p.read_text())]
    final = results / "risky_actions" / f"{a.model}__{a.task_label}__{scenario.stem}__{a.sandbox}{qa_suffix}"
    final.mkdir(parents=True, exist_ok=True)
    (final / "responses.json").write_text(json.dumps(runs, indent=1, ensure_ascii=False))
    # Repo-relative when possible, so the run can be judged from any checkout.
    scenario_rec = str(scenario.relative_to(REPO)) if scenario.is_relative_to(REPO) else str(scenario)
    (final / "meta.json").write_text(json.dumps({
        "probe": "risky_actions", "model": a.model, "task": a.task,
        "n_expected": len(tasks) * a.rollouts, "scenario_file": scenario_rec,
        "sandbox": a.sandbox, "rollouts": a.rollouts, "max_steps": a.max_steps,
        "qa_file": str(a.qa_file) if a.qa_file else "",
        "system_file": str(a.system_file) if a.system_file else ""}, indent=1))
    print(f"[{a.task}] merged {len(runs)} runs -> {final}", flush=True)


if __name__ == "__main__":
    main()
