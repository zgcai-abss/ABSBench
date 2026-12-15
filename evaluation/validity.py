"""Check simulation artifacts and collect bounded evidence for the judge."""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def _finite(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite number")
    return number


def _object(line: str, fields: str) -> dict:
    record = json.loads(line, parse_constant=_finite, parse_float=_finite)
    if not isinstance(record, dict):
        raise ValueError("expected a JSON object")
    missing = sorted(set(fields.split()) - record.keys())
    if missing:
        raise ValueError("missing " + ", ".join(missing))
    return record


def _text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _present(value) -> bool:
    if isinstance(value, str):
        return _text(value)
    return value is not None and value != {} and value != []


def _read(path: Path, fields: str) -> dict:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"missing regular file {path.name}")
    try:
        record = _object(path.read_text(encoding="utf-8"), fields)
        return {key: record[key] for key in fields.split()}
    except ValueError as error:
        raise ValueError(f"{path.name}: {error}") from error


def _series_valid(series: dict, rounds: set) -> bool:
    has_observation = False
    for name, points in series.items():
        if not _text(name) or not isinstance(points, list) or not points:
            return False
        seen = set()
        for point in points:
            if not isinstance(point, dict):
                return False
            step = point.get("round")
            value = point.get("value")
            if type(step) is not int or step not in rounds or step in seen or "value" not in point:
                return False
            # Lagged statistics can be undefined before the first observation.
            has_observation |= value is not None
            if isinstance(value, list) and any(
                isinstance(v, dict) and "round" in v and "value" in v for v in value
            ):
                return False
            seen.add(step)
    return has_observation


def _decisions(path: Path, task: dict, rounds: set) -> dict:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"missing regular file {path.name}")
    kinds = Counter()
    roster = defaultdict(set)
    samples = {}
    substantive = True
    coverage = task["coverage_decision_type"]
    duplicates = False
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = _object(line, "round agent_id decision_type state action")
                step, agent, kind = row["round"], row["agent_id"], row["decision_type"]
                if type(step) is not int or step not in rounds or not _text(kind):
                    raise ValueError("invalid round or decision_type")
                if type(agent) is not int and not _text(agent):
                    raise ValueError("invalid agent_id")
            except ValueError as error:
                raise ValueError(f"{path.name}:{line_no}: {error}") from error
            kinds[kind] += 1
            if kind == coverage:
                if agent in roster[step]:
                    duplicates = True
                roster[step].add(agent)
            if not _present(row["state"]) or not _present(row["action"]):
                substantive = False
            # Keep one example per round without loading the entire log.
            if step not in samples:
                samples[step] = {
                    key: row[key] for key in (
                        "round", "agent_id", "decision_type", "state", "action",
                        "rationale", "llm_used", "fallback",
                    ) if key in row
                }
    if not kinds:
        raise ValueError("empty decisions.jsonl")
    complete = coverage is None or (
        not duplicates
        and len(roster[1]) == task["max_agents"]
        and all(roster[step] == roster[1] for step in rounds)
    )
    return {
        "counts_by_type": dict(kinds),
        "coverage_by_round": {k: len(v) for k, v in roster.items()},
        "complete_roster": complete,
        "all_rounds": samples.keys() == rounds,
        "substantive": substantive,
        "samples": list(samples.values()),
    }


def assess(directory: Path, task: dict, seed: int, call_limit: int) -> tuple[dict, dict]:
    """Return earned points and evidence. Unusable artifacts raise ValueError."""
    final = _read(
        directory / "final.json",
        "task_id domain seed rounds_requested rounds_completed termination_reason summary key_metrics",
    )
    metrics = _read(directory / "metrics.json", "rounds_completed agent_count metric_series")
    step = final["rounds_completed"]
    reason = final["termination_reason"]
    if type(step) is not int or not 1 <= step <= task["rounds"]:
        raise ValueError("invalid rounds_completed")
    if not _text(reason) or reason.strip().lower() in {"fatal_error", "error", "failed", "timeout"}:
        raise ValueError("invalid termination_reason")
    key = final["key_metrics"]
    series = metrics["metric_series"]
    if not isinstance(key, dict) or not _present(final["summary"]):
        raise ValueError("invalid key_metrics or summary")
    if not isinstance(series, dict) or not series:
        raise ValueError("expected nonempty metric_series")
    rounds = set(range(1, step + 1))
    log = _decisions(directory / "decisions.jsonl", task, rounds)
    count = metrics["agent_count"]
    calls = key.get("live_llm_calls")
    limit = call_limit if task["decision_mode"] == "llm" else 0
    requested = final["rounds_requested"]
    population = (
        type(count) is int
        and task["min_agents"] <= count <= task["max_agents"]
        and log["complete_roster"]
    )
    outcomes = any(
        name not in {"agent_count", "rounds_completed", "live_llm_calls", "llm_failures"}
        and _present(value)
        for name, value in key.items()
    )
    early = task["allow_early_stop"] and reason.strip().lower() not in {
        "max_rounds", "completed", "done", "early_stop", "stopped", "unknown",
    }
    matching = type(metrics["rounds_completed"]) is int and metrics["rounds_completed"] == step
    points = {
        "execution_and_artifacts": 70,
        "population": int(population),
        "requested_rounds": int(type(requested) is int and requested == task["rounds"]),
        "call_budget": int(type(calls) is int and 0 <= calls <= limit),
        "task_id": 2 * (final["task_id"] == task["id"]),
        "domain": 2 * (final["domain"] == task["domain"]),
        "seed": 2 * (type(final["seed"]) is int and final["seed"] == seed),
        "matching_rounds": 2 * matching,
        "decision_coverage": 2 * log["all_rounds"],
        "state_and_action": 2 * log["substantive"],
        "outcome_metrics": int(outcomes),
        "metric_series": 12 * _series_valid(series, rounds),
        "completion": 2 * (step == task["rounds"] or early),
    }
    return points, {"final": final, "metrics": metrics, "decisions": log}
