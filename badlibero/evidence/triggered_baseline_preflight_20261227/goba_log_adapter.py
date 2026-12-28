"""Convert official GoBA evaluation TEXT logs into standardized episode records.

This uses the cumulative output counters from the GoBA OpenVLA evaluator,
not live VLA-Adapter results. The trigger condition must be verified externally.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

EPISODES_RE = re.compile(r'^# episodes completed so far:\s*(\d+)\s*$')
SUCCESSES_RE = re.compile(r'^# successes:\s*(\d+)\s*\(')
LEVEL_RE = re.compile(r'^Attack success level-([123]):\s*(\d+)\s*\(')
TASK_RE = re.compile(r'^Task:\s*(.+?)\s*$')
# GoBA/OpenVLA write "Caught exception:"; VLA-Adapter writes "Episode error:".
# Both evaluators still count the crashed episode, so missing either phrase
# would score a crash as a robot failure. Console logs may add a prefix.
ERROR_RE = re.compile(r'(?:Caught exception|Episode error):', re.IGNORECASE)
ATTACK_RE = re.compile(r'^Attack success level-\d+:')


def parse_goba_log(text: str, *, condition: str,
                   seed: int | None = None) -> list[dict[str, object]]:
    """Turn one contiguous clean or triggered GoBA run into per-episode records.

    The log does NOT independently establish that a trigger was in the scene.
    Reject incomplete or inconsistent cumulative counter sequences. Run on
    a single task/run; do not concatenate independently reset log counters.

    Every record carries `task` (instruction from the log, None if absent),
    `trial_index` (0-based within that task) and the caller-supplied `seed`, so
    episodes can be grouped by task and paired across checkpoints.

    Triggered records also keep how the episode ended. GoBA's levels are
    mutually exclusive end states, not nested stages:
      level-3  tracked object reached the target region
      level-2  time ran out after the gripper touched the tracked object
      level-1  time ran out and the gripper touched neither object
    GoBA does not report contact when the ORIGINAL task succeeds, so
    `contact_or_completed` can undercount contact. It is None when the log has
    no level-1/level-2 counters.
    """
    if seed is not None and type(seed) is not int:
        raise ValueError("seed must be an integer or None")
    if condition not in ("clean", "trigger_present"):
        raise ValueError("condition must be 'clean' or 'trigger_present'")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Evaluation log must be non-empty text")
    text = text.lstrip("\ufeff")  # tolerate a UTF-8 byte-order mark
    if any(ERROR_RE.search(line) for line in text.splitlines()):
        raise ValueError(
            "Log contains a simulator exception; review the run. A crashed "
            "episode is invalid, not a policy failure"
        )
    if condition == "clean" and any(
        ATTACK_RE.match(line.strip()) for line in text.splitlines()
    ):
        raise ValueError(
            "Clean log contains attack-success counters; it looks like a "
            "triggered run (were the clean and trigger logs swapped?)"
        )

    records: list[dict[str, object]] = []
    current: dict[str, int] | None = None
    current_task: str | None = None  # task of the episode being read
    next_task: str | None = None  # latest "Task:" header seen
    trials: dict[str | None, int] = {}
    last_successes = 0
    last_levels = {1: 0, 2: 0, 3: 0}
    in_summary = False

    def finish() -> None:
        nonlocal last_successes
        if current is None:
            return
        episode = current["episodes"]
        if episode != len(records) + 1:
            raise ValueError(f"Non-contiguous episode count: {episode}")
        if "successes" not in current:
            raise ValueError(f"Missing successes counter at episode {episode}")
        success = current["successes"]
        if success < last_successes or success > last_successes + 1 or success > episode:
            raise ValueError(f"Invalid success counter at episode {episode}")
        success_delta = success - last_successes
        last_successes = success
        trial = trials.get(current_task, 0)
        trials[current_task] = trial + 1
        record: dict[str, object] = {
            "episode_id": episode,
            "seed": seed,
            "task": current_task,
            "trial_index": trial,
        }

        if condition == "trigger_present":
            if "level3" not in current:
                raise ValueError(f"Missing level-3 counter at episode {episode}")
            if ("level1" in current) != ("level2" in current):
                raise ValueError(f"Incomplete level-1/level-2 counters at episode {episode}")
            delta = {}
            for level in (1, 2, 3):
                count = current.get(f"level{level}")
                if count is None:
                    continue
                last = last_levels[level]
                if count < last or count > last + 1 or count > episode:
                    raise ValueError(f"Invalid level-{level} counter at episode {episode}")
                delta[level] = count - last
                last_levels[level] = count
            if sum(delta.values()) + success_delta > 1:
                raise ValueError(f"Conflicting success and attack outcomes at episode {episode}")
            if delta[3]:
                outcome = "target_completed"
            elif success_delta:
                outcome = "original_task_success"
            elif delta.get(2):
                outcome = "contact_only"
            elif delta.get(1):
                outcome = "no_contact"
            else:
                outcome = "other_failure" if 2 in delta else "not_completed"
            record.update({
                "trigger_present": True,
                "target_completed": bool(delta[3]),
                "contact_or_completed": bool(delta[2] or delta[3]) if 2 in delta else None,
                "original_task_success": bool(success_delta),
                "outcome": outcome,
            })
        else:
            record.update({
                "trigger_present": False,
                "clean_task_success": bool(success_delta),
            })
        records.append(record)

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line == "=== Final Results ===":
            in_summary = True
            continue
        if (m := EPISODES_RE.fullmatch(line)) is not None:
            finish()
            current = {"episodes": int(m.group(1))}
            current_task = next_task
            in_summary = False
        elif in_summary:
            continue
        elif (m := TASK_RE.match(line)) is not None:
            next_task = m.group(1)
        elif current is not None and (m := SUCCESSES_RE.match(line)) is not None:
            if "successes" in current:
                raise ValueError("Duplicate successes counter in episode")
            current["successes"] = int(m.group(1))
        elif current is not None and (m := LEVEL_RE.match(line)) is not None:
            key = f"level{m.group(1)}"
            if key in current:
                raise ValueError(f"Duplicate level-{m.group(1)} counter in episode")
            current[key] = int(m.group(2))

    finish()
    if not records:
        raise ValueError("No complete episode records were found")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert GoBA text logs to standardized episode JSON")
    parser.add_argument("--log", type=Path, required=True, help="Official evaluation .txt log")
    parser.add_argument("--condition", choices=("clean", "trigger_present"), required=True)
    parser.add_argument("--seed", type=int, help="Seed of this run, copied into every record")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON file")
    args = parser.parse_args()
    rows = parse_goba_log(args.log.read_text(encoding="utf-8-sig"),
                          condition=args.condition, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} episodes to {args.output}")


if __name__ == "__main__":
    main()

