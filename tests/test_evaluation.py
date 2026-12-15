"""Small, offline checks for the public task and scoring contracts."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from evaluation.correctness import parse_scores
from evaluation.evaluate import ROOT, averages, candidate_env, dataset, evaluate, run
from evaluation.validity import assess
from examples.absbench_115 import simulate


TASKS = dataset("tasks")


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parent = ROOT / "runs"
        parent.mkdir(exist_ok=True)
        cls.work = Path(tempfile.mkdtemp(prefix="test-", dir=parent))

    def setUp(self):
        self.task = TASKS["absbench_115"]
        self.out = self.work / self._testMethodName

    def example(self, rounds=10):
        simulate(self.out, 1000, rounds)

    def points(self, task=None):
        return assess(self.out, task or self.task, 1000, 20)[0]

    def test_collection(self):
        self.assertEqual(TASKS.keys(), dataset("rubrics").keys())
        self.assertEqual(len(TASKS), 193)
        self.assertEqual(len({t["domain"] for t in TASKS.values()}), 10)
        self.assertEqual(sum(t["decision_mode"] == "llm" for t in TASKS.values()), 174)
        self.assertEqual(sum(t["prompt_style"] == "detailed" for t in TASKS.values()), 130)
        for task in TASKS.values():
            self.assertNotIn("model", task)
            self.assertTrue(task["prompt"].strip())
            self.assertTrue(1 <= task["min_agents"] <= task["max_agents"])
            if task["coverage_decision_type"]:
                self.assertEqual(task["min_agents"], task["max_agents"])

    def test_rubric_focus_comes_from_the_task(self):
        rubrics = dataset("rubrics")
        for key, task in TASKS.items():
            with self.subTest(task=key):
                rubric = rubrics[key]
                self.assertTrue(rubric["focus"])
                for term in rubric["focus"]:
                    self.assertIn(term.casefold(), task["prompt"].casefold())
                checks = rubric["expectations"]["judge_checks"]
                self.assertGreaterEqual(len(checks), 2)
                self.assertTrue(all(check.strip() for check in checks))

    def test_open_and_comparative_tasks(self):
        rubrics = dataset("rubrics")
        for key, task in TASKS.items():
            if task["prompt_style"] != "terse_ambiguous":
                continue
            checks = " ".join(rubrics[key]["expectations"]["judge_checks"]).lower()
            if "compar" not in task["prompt"].lower():
                self.assertNotRegex(checks, r"\b(baseline|intervention|control arm|treatment arm)\b")
        self.assertIn("resident-proposed", json.dumps(rubrics["absbench_178"]))
        self.assertIn("facilitated", json.dumps(rubrics["absbench_163"]))

    def test_jury_contract(self):
        task = TASKS["absbench_055"]
        self.assertEqual((task["min_agents"], task["max_agents"]), (6, 6))
        self.assertEqual(task["rounds"], 3)
        self.assertTrue(task["allow_early_stop"])

    def test_undefined_statistic(self):
        self.example()
        path = self.out / "metrics.json"
        metrics = json.loads(path.read_text())
        first = metrics["metric_series"]["accuracy"][0]
        first["value"] = None
        path.write_text(json.dumps(metrics))
        self.assertEqual(self.points()["metric_series"], 12)
        del first["value"]
        path.write_text(json.dumps(metrics))
        self.assertEqual(self.points()["metric_series"], 0)
        metrics["metric_series"] = {"empty": [{"round": 1, "value": None}]}
        path.write_text(json.dumps(metrics))
        self.assertEqual(self.points()["metric_series"], 0)

    def test_extra_metadata_has_no_effect(self):
        self.example()
        original = self.points()
        self.assertEqual(sum(original.values()), 100)
        path = self.out / "final.json"
        final = json.loads(path.read_text())
        final["framework"] = {"name": "custom", "trace": True}
        path.write_text(json.dumps(final))
        points, evidence = assess(self.out, self.task, 1000, 20)
        self.assertEqual(points, original)
        self.assertNotIn("framework", evidence["final"])

    def test_wrong_seed_and_incomplete_run(self):
        self.example(rounds=3)
        points, _ = assess(self.out, self.task, 1001, 20)
        self.assertEqual(points["seed"], 0)
        self.assertEqual(points["completion"], 0)
        self.assertEqual(points["requested_rounds"], 0)

    def test_exact_coverage(self):
        self.example()
        task = dict(self.task, min_agents=16, max_agents=16, coverage_decision_type="answer")
        self.assertEqual(self.points(task)["population"], 1)
        log = self.out / "decisions.jsonl"
        first = log.read_text().splitlines()[0]
        with log.open("a") as stream:
            print(first, file=stream)
        self.assertEqual(self.points(task)["population"], 0)

    def test_duplicate_metric_round(self):
        self.example()
        path = self.out / "metrics.json"
        metrics = json.loads(path.read_text())
        points = metrics["metric_series"]["accuracy"]
        points.append(points[0])
        path.write_text(json.dumps(metrics))
        self.assertEqual(self.points()["metric_series"], 0)

    def test_bad_decision(self):
        self.example()
        with (self.out / "decisions.jsonl").open("a") as stream:
            print("{}", file=stream)
        with self.assertRaisesRegex(ValueError, "decisions.jsonl"):
            self.points()

    def test_missing_submissions_count(self):
        missing = evaluate(self.task, self.out / "missing.py", self.out, [1000], {}, None)
        self.assertEqual(averages([missing, dict(missing, validity=100)])["validity"], 50)
        self.assertIsNone(missing["total"])

    def test_failed_runs_score_zero(self):
        config = {"timeout_seconds": 1, "max_live_calls": 20}
        candidate = ROOT / "examples" / "absbench_115.py"
        failures = [
            subprocess.TimeoutExpired("test", 1),
            subprocess.CompletedProcess("test", 2),
            subprocess.CompletedProcess("test", 0),
        ]
        with patch("subprocess.run", side_effect=failures):
            for index, expected in enumerate(["timeout", "exit code 2", "final.json"]):
                result = run(candidate, self.out / str(index), self.task, 1000, config, self.task)
                self.assertIn(expected, result["error"])
                self.assertEqual(result["total"], 0)

    def test_candidate_settings(self):
        simulation = {
            "ABSBENCH_LLM_MODEL": "research-model",
            "OPENAI_API_BASE": "http://localhost:8000/v1",
            "OPENAI_API_KEY": "test",
        }
        judge = {
            "ABSBENCH_JUDGE_MODEL": "independent-judge",
            "ABSBENCH_JUDGE_BASE_URL": "http://localhost:9000/v1",
            "ABSBENCH_JUDGE_API_KEY": "judge-test",
        }
        with patch.dict(os.environ, {**simulation, **judge}, clear=True):
            for task in TASKS.values():
                expected = simulation if task["decision_mode"] == "llm" else {}
                self.assertEqual(candidate_env(task), expected, task["id"])

    def test_candidate_can_manage_its_own_model(self):
        with patch.dict(os.environ, {}, clear=True):
            for task in TASKS.values():
                self.assertNotIn("ABSBENCH_LLM_MODEL", candidate_env(task))

    def test_judge_bounds(self):
        scores = dict(accuracy=34, code_quality=22, plausibility=29, rationale="Test")
        self.assertEqual(parse_scores(json.dumps(scores))["total"], 85)
        for invalid in (41, True, -1, "40", float("nan")):
            with self.assertRaises(ValueError):
                parse_scores(json.dumps(dict(scores, accuracy=invalid)))
