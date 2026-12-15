"""A classroom information cascade with private signals and public answers."""

import argparse
import json
import random
from pathlib import Path


def simulate(out: Path, seed: int, rounds: int) -> None:
    rng = random.Random(seed)
    students = list(range(16))
    confidence = {i: rng.uniform(0.5, 0.9) for i in students}
    series = {"accuracy": [], "copy_rate": [], "majority_share": []}
    out.mkdir(parents=True, exist_ok=True)
    with (out / "decisions.jsonl").open("w", encoding="utf-8") as log:
        for step in range(1, rounds + 1):
            truth = rng.choice([0, 1])
            rng.shuffle(students)
            votes = [0, 0]
            copies = 0
            for student in students:
                signal = truth if rng.random() < 0.7 else 1 - truth
                majority = int(votes[1] > votes[0])
                lead = abs(votes[1] - votes[0])
                copy = lead >= 2 and rng.random() > confidence[student]
                answer = majority if copy else signal
                event = {
                    "round": step,
                    "agent_id": student,
                    "decision_type": "answer",
                    "state": {"private_signal": signal, "prior_votes": votes,
                              "confidence": confidence[student]},
                    "action": {"answer": answer, "copied": copy},
                }
                print(json.dumps(event), file=log)
                votes[answer] += 1
                copies += copy
                # Feedback affects the weight of the next private signal.
                confidence[student] = 0.8 * confidence[student] + 0.2 * (signal == truth)
            for key, count in (("accuracy", votes[truth]), ("copy_rate", copies),
                               ("majority_share", max(votes))):
                series[key].append({"round": step, "value": count / len(students)})

    means = {k: sum(p["value"] for p in points) / rounds for k, points in series.items()}
    final = {
        "task_id": "absbench_115",
        "domain": "Opinion and information",
        "seed": seed,
        "rounds_requested": rounds,
        "rounds_completed": rounds,
        "termination_reason": "max_rounds",
        "summary": f"Students copied {means['copy_rate']:.1%} of answers and got {means['accuracy']:.1%} right.",
        "key_metrics": {"live_llm_calls": 0, **means},
    }
    metrics = {"rounds_completed": rounds, "agent_count": len(students), "metric_series": series}
    for name, record in (("final", final), ("metrics", metrics)):
        (out / f"{name}.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rounds", type=int, required=True)
    args = parser.parse_args()
    simulate(args.out, args.seed, args.rounds)
