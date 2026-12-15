"""Evaluate one simulation or a directory of ABSBench submissions."""

import argparse
import json
import os
from pathlib import Path
from statistics import fmean
import subprocess
import sys
from tempfile import mkdtemp

if __package__:
    from .correctness import judge
    from .validity import assess
else:
    from correctness import judge
    from validity import assess

ROOT = Path(__file__).resolve().parents[1]


def dataset(name: str) -> dict:
    with (ROOT / "data" / f"{name}.jsonl").open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    expected = [f"absbench_{i:03d}" for i in range(1, 194)]
    if [row["id"] for row in records] != expected:
        raise ValueError(f"{name}.jsonl must contain all 193 unique IDs in order")
    return {row["id"]: row for row in records}


def candidate_env(task: dict) -> dict:
    keys = ["PATH", "HOME", "TMPDIR", "TEMP", "TMP", "SYSTEMROOT", "LANG", "VIRTUAL_ENV"]
    if task["decision_mode"] == "llm":
        keys.extend(["ABSBENCH_LLM_MODEL", "OPENAI_API_KEY", "OPENAI_API_BASE"])
    return {key: os.environ[key] for key in keys if key in os.environ}


def run(candidate, directory, task, seed, config, rubric):
    result = {
        "seed": seed, "validity": 0,
        "correctness": 0 if rubric else None, "total": 0 if rubric else None,
    }
    directory.mkdir(parents=True)
    command = [
        sys.executable, "-B", str(candidate),
        "--out", str(directory), "--seed", str(seed), "--rounds", str(task["rounds"]),
    ]
    try:
        if rubric:
            source = candidate.read_text(encoding="utf-8")
        with (directory / "output.log").open("wb") as log:
            process = subprocess.run(
                command, cwd=directory, env=candidate_env(task),
                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                timeout=config["timeout_seconds"],
            )
        if process.returncode:
            return dict(result, error=f"exit code {process.returncode}")
        points, evidence = assess(directory, task, seed, config["max_live_calls"])
    except subprocess.TimeoutExpired:
        return dict(result, error="timeout")
    except (OSError, ValueError, RecursionError) as error:
        return dict(result, error=str(error))

    result.update(validity=sum(points.values()), points=points)
    if rubric:
        try:
            review = judge(task, rubric, source, seed, points, evidence, config)
        except RuntimeError as error:
            return dict(result, judge_error=str(error), correctness=None, total=None)
        score = review["total"]
        result.update(judge=review, correctness=score, total=result["validity"] + score)
    return result


def averages(rows: list) -> dict:
    scores = {}
    for key in ("validity", "correctness", "total"):
        values = [row[key] for row in rows]
        scores[key] = None if None in values else fmean(values)
    return scores


def evaluate(task, candidate, out, seeds, config, rubric):
    runs = []
    for seed in seeds:
        if candidate.is_file():
            directory = out / task["id"] / str(seed)
            result = run(candidate, directory, task, seed, config, rubric)
        else:
            zero = 0 if rubric else None
            result = dict(seed=seed, error="missing candidate", validity=0, correctness=zero, total=zero)
        runs.append(result)
    return {"id": task["id"], **averages(runs), "runs": runs}


def main() -> int:
    config = json.loads((ROOT / "evaluation/config.json").read_text(encoding="utf-8"))
    tasks = dataset("tasks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True, help="directory of <task_id>.py files")
    parser.add_argument("--task", help="evaluate only this task ID")
    parser.add_argument("--out", type=Path, default=Path("runs"), help="parent directory for results")
    parser.add_argument("--runs", type=int, default=len(config["seeds"]), help="number of seeds per task")
    parser.add_argument("--timeout", type=int, default=config["timeout_seconds"], help="seconds per run")
    parser.add_argument("--judge", action="store_true", help="enable task correctness scoring")
    args = parser.parse_args()
    if args.task and args.task not in tasks:
        parser.error("unknown task ID")
    if not args.candidates.is_dir():
        parser.error("candidate directory does not exist")
    if not 1 <= args.runs <= len(config["seeds"]) or args.timeout <= 0:
        parser.error("choose a valid seed count and a positive timeout")
    if args.judge:
        required = ("ABSBENCH_JUDGE_MODEL", "ABSBENCH_JUDGE_BASE_URL", "ABSBENCH_JUDGE_API_KEY")
        missing = [key for key in required if not os.getenv(key, "").strip()]
        if missing:
            parser.error("missing settings for --judge: " + ", ".join(missing))
        config["judge_model"] = os.environ["ABSBENCH_JUDGE_MODEL"]
    config["timeout_seconds"] = args.timeout
    rubrics = dataset("rubrics") if args.judge else {}
    seeds = config["seeds"][:args.runs]
    args.out.mkdir(parents=True, exist_ok=True)
    out = Path(mkdtemp(prefix="absbench-", dir=args.out.resolve()))
    selected = [args.task] if args.task else list(tasks)
    results = []
    for task_id in selected:
        task = tasks[task_id]
        candidate = args.candidates.resolve() / f"{task_id}.py"
        item = evaluate(task, candidate, out, seeds, config, rubrics.get(task_id))
        results.append(item)
        scores = {key: item[key] for key in ("validity", "correctness", "total")}
        print(task_id, json.dumps(scores), flush=True)
    summary = {
        "tasks": len(selected),
        "seeds": seeds,
        "timeout_seconds": args.timeout,
        "simulation_model": (
            os.getenv("ABSBENCH_LLM_MODEL")
            if any(tasks[key]["decision_mode"] == "llm" for key in selected) else None
        ),
        "judge_model": config.get("judge_model"),
        "failed_runs": sum("error" in r for item in results for r in item["runs"]),
        "judge_errors": sum("judge_error" in r for item in results for r in item["runs"]),
        **averages(results),
    }
    report = {"summary": summary, "tasks": results}
    path = out / "report.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Report: {path}")
    return 1 if summary["judge_errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
