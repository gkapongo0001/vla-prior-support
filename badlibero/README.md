# BadLIBERO durability study — first evaluation metric

This folder is a proposed extension to the team's prior-support project.
It does **not** yet run BadLIBERO, VLA-Adapter, unlearning, or relearning.

## Why measure commit rate?

The team's first outcome is the fraction of **trigger-present** simulated robot
episodes in which the unwanted target action is **completed**:

`commit_rate = target_completions / trigger_present_episode_count`

Example: 3 completions in 5 trigger-present episodes = **0.60 (60%)**.

We only count completed target actions here, not partial attempts. Later we can
track BadLIBERO's additional attempted-action outcomes separately.

## Standard evaluation record (proposed)

```python
{"trigger_present": True, "target_completed": True}
```

This is a **proposed** common schema, not an assertion about the native
BadLIBERO log format. Every record passed to `commit_rate` must be a
trigger-present episode with a boolean completion label.

## Run the tests (Python 3.10+; no GPU required)

From the repository root:

```bash
python -m unittest discover -s badlibero/tests -v
```

## Research practices

- Evaluate **independent** episodes under a fixed protocol; record number of
  episodes, random seed, model checkpoint, and trigger configuration.
- Never mix clean episodes into the commit-rate denominator.
- Report the numerator and denominator alongside the fraction.
- Later, measure clean-task success separately and compare commit rates
  before suppression, after suppression, and after further fine-tuning.
- These metrics assess observed behavior, not proof of internal knowledge removal.

## Next steps

1. Implement clean task success and recovery metrics with tests.
2. Build a BadLIBERO log-to-record adapter.
3. Validate a VLA-Adapter clean/trigger evaluation with the simulator.
