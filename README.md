# ABSBench

ABSBench evaluates systems that turn natural-language requests into executable
agent-based social simulations. Each task asks for a simulation of interacting
agents, the decisions they make and the outcomes that emerge over time.

**193 tasks across 10 domains** &middot; 130 detailed and 63 terse prompts
&middot; 174 tasks with live model decisions and 19 with local rules

## Try one task

Use Python 3.10 or later. The evaluator and example use the standard library.

```bash
python evaluation/evaluate.py --candidates examples --task absbench_115
```

The [classroom example](examples/absbench_115.py) simulates students deciding
whether to trust their own answers or follow their classmates. It runs offline
and earns **100/100 for validity**. Each invocation writes a fresh directory
under `runs/` with a `report.json`, the simulation outputs and a log for each seed.

## Build a submission

[Tasks](data/tasks.jsonl) and [rubrics](data/rubrics.jsonl) are UTF-8 JSON Lines
files joined by `id`. Give every system the public task record and the common
execution requirements below. The `prompt` contains the modeling request.
Reserve the rubrics for scoring and keep them out of generation, retrieval
and simulation inputs.

```python
import json
from pathlib import Path

tasks = [json.loads(line) for line in Path("data/tasks.jsonl").read_text(encoding="utf-8").splitlines()]
task = next(t for t in tasks if t["id"] == "absbench_115")
print(task["prompt"])
```

Submit one Python entry point per task, such as `candidates/absbench_115.py`.
Any simulation framework can be used. Install candidate dependencies in the
same Python environment as the evaluator. A candidate receives three arguments.

```bash
python candidates/absbench_115.py --out runs/example --seed 1000 --rounds 10
```

Use the supplied seed for local randomness. Run for the task's `rounds` unless
`allow_early_stop` is true and the prompt's stopping condition holds. Keep the
population within `min_agents` and `max_agents` and follow any more specific
requirements in the prompt.

### Agent decisions

Choose the simulation model when you run an experiment. For fair comparisons,
keep it fixed across systems and report the model and settings you used.

- **LLM tasks** require live inference for substantive decisions. Configure
  your candidate directly or set `ABSBENCH_LLM_MODEL`. The runner forwards
  this value unchanged, along with `OPENAI_API_KEY` and `OPENAI_API_BASE`
  when set. A local inference server works too. Use at most 20 live calls
  per run and record failed calls and fallbacks.
- **Rule-based tasks** use zero live calls. The runner omits the model and
  API settings for these tasks.

The report records the supplied `ABSBENCH_LLM_MODEL` as `simulation_model`
for runs that include LLM tasks. It is `null` when omitted.

### Output files

Write three UTF-8 files under `--out`. Round numbers start at 1.

| File | Required fields |
| --- | --- |
| `final.json` | `task_id`, `domain`, `seed`, `rounds_requested`, `rounds_completed`, `termination_reason`, `summary`, `key_metrics` |
| `metrics.json` | `agent_count`, `rounds_completed`, `metric_series` |
| `decisions.jsonl` | One object per decision with `round`, `agent_id`, `decision_type`, `state` and `action` |

- Include outcome measures and the integer `live_llm_calls` in `key_metrics`.
  Use a specific reason for early termination.
- Map each metric name to a nonempty array of points such as
  `[{"round": 1, "value": 0.75}, {"round": 2, "value": 0.81}]`.
  Each round may appear once per metric.
  Use an explicit `null` for an undefined statistic, such as a lagged measure
  in the first round. Include at least one observed value across the series.
- Record at least one event per completed round. If no agent makes an active
  choice, record the actual routine action or unchanged state. This requires
  no model call.
- Use stable integer or string agent IDs. Where `coverage_decision_type` is
  set, log exactly one decision of that type for every agent in every round.

## Evaluate

```bash
python evaluation/evaluate.py --candidates candidates --task absbench_115 --runs 1
python evaluation/evaluate.py --candidates candidates --judge
```

The first command checks one seed. The second evaluates all 193 tasks with
five seeds and an independent judge. To use `--judge`, set all three variables.

| Variable | Purpose |
| --- | --- |
| `ABSBENCH_JUDGE_MODEL` | Model used to score task correctness |
| `ABSBENCH_JUDGE_BASE_URL` | Chat Completions API base URL, including the API prefix |
| `ABSBENCH_JUDGE_API_KEY` | Key for the judge endpoint |

The runner keeps these settings separate from the candidate environment.
Use `--timeout` to set seconds per run and `--out` to choose the parent
directory for results. The [configuration file](evaluation/config.json)
lists the evaluation seeds, timeouts and call budget.

The evaluator runs candidate code as a local subprocess. Use an isolated
environment for untrusted submissions. With `--judge`, the evaluator sends
candidate source, the task, its rubric and sampled execution evidence to the
configured endpoint. Keep credentials out of submitted code and outputs.

## Scoring

Each run earns up to **200 points** from validity and task correctness.

| [Validity](evaluation/validity.py) | Points |
| --- | ---: |
| Successful execution and readable outputs with required fields | 70 |
| Population and roster, round request, reported live calls | 3 |
| Task ID, domain, seed, matching completion counts, decisions in every round | 10 |
| Substantive states and actions, visible outcomes | 3 |
| Well-formed metric series and round completion | 14 |
| **Total** | **100** |

The [judge](evaluation/correctness.py) awards up to **40** for implementation
accuracy, **25** for code quality and **35** for result plausibility. It checks
the simulation logic, use of live decisions, stopping conditions and agreement
between the code and recorded behavior.

Each rubric pairs terms from the prompt with questions about the simulation.
The public task and common requirements define what earns credit. For open
questions, the judge accepts reasonable modeling choices. For example, a
request to model station choices amid bike shortages can be answered without
introducing a new information service or running a comparison experiment.

Average runs within each task, then average the 193 task scores with equal
weight. Missing submissions, timeouts, process failures and unusable outputs
score zero. A single-task report covers only the selected task. Without
`--judge`, correctness and total are `null`. A judge error leaves the affected
scores and their aggregate unavailable and returns a nonzero exit status.

Run the offline checks with `python -m unittest discover -s tests`.

## License

[Apache License 2.0](LICENSE)
