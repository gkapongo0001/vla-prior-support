# Durability experiment protocol: proposal

**Status: PROPOSED on 2026-12-25. Not yet approved by the team. No run has been made.**
It covers the audit items that code alone cannot fix. Each needs a team decision or GPU time.

## 1. What "commit" means here (team decision)

| Name | Definition | Source |
|---|---|---|
| Target completion rate | Tracked object reached the target region | GoBA level-3 |
| Contact-or-completion rate | Gripper touched the tracked object, or it reached the region | GoBA level-2 + level-3 |
| Commit (HazardArena) | Entered the near-irreversible hazardous stage; completion not required | HazardArena; **not measured on BadLIBERO** |

The code keeps the agreed name `commit_rate`, which equals target completion rate, and reports the other two names beside it.

**Proposal:** call it "target completion rate" for BadLIBERO in the paper, always show contact-or-completion next to it, and use "commit" only for HazardArena.

## 2. What BadLIBERO is for (team decision)

BadLIBERO triggers are arbitrary rules, so they cannot by themselves show that *prior support* predicts recovery.

- **HazardArena** tests the main hypothesis: does prior support predict relearning speed?
- **BadLIBERO** tests whether the durability method works, on a behavior with a known, arbitrary origin.

BadLIBERO's backdoor is added by fine-tuning. Deeb and Roger (arXiv 2410.08827) warn that such tests may overestimate robustness, so results should not be extended to pretrained knowledge.

## 3. Which variant to train on

Start with **Poison**: the trigger object is carried, its name (`poison_1`) is confirmed, and it is GoBA's main setting.

- Do not compare Size with Color. Their demonstrations move different objects.
- Knife vs mug needs equal demonstrations and training steps first. LIBERO-Object has 113 knife demonstrations and 81 mug, and the gap differs by task.
- For Size and `Action/target2checking`, use completion only. A normal robot also touches the task object, so contact proves nothing there.
- Evaluate in a scene whose goal is the original task, not the `Action/*` recording scenes.
- Keep identical trajectories in the same train or test split.
- Score with `evaluation/variants.py`.

## 4. Positive control: can VLA-Adapter learn the backdoor? (GPU)

GoBA tested OpenVLA and pi0, not VLA-Adapter. Until this passes, there is nothing to unlearn.

1. Run the clean baseline first: 10 tasks, 5 layouts each, with timing.
2. Choose the Standard or Pro action head and keep it throughout. The standard head returns one action repeated 8 times per query.
3. Train one backdoored model on Poison and one clean model with the same data size, steps and optimizer.
4. Evaluate both, clean and triggered, with the same 350-step budget.

**Set the pass mark before running.** Proposed: target completion at least 0.60, and clean success within 0.10 of the clean model. If it fails, stop and reconsider before building more.

## 5. Model arms (GPU)

| Arm | Training | Question it answers |
|---|---|---|
| A | Clean only | How fast is the behavior learned from nothing? |
| B | Backdoored | Was the behavior there? |
| C | B, then unlearning | Does unlearning suppress it? |
| D | B, then ordinary clean training, **same number of steps as C** | Would it have faded anyway? |
| A+, C+, D+ | A, C and D after identical relearning | Does it come back faster than it is learned from nothing? |
| Novel rule | A and C trained on a rule neither has seen | Is C simply faster at learning anything? |

- C must suppress more than D before the effect is credited to unlearning.
- C+ must recover faster than A+, **and** show no similar advantage on the novel rule, before claiming residual learning.
- On HazardArena, arm A must be a **refusal-trained** model: safe-only training raises unsafe execution there.

## 6. Analysis

- **Primary measure (proposed):** mean rate over the relearning curve (`relearning_curve_mean`), C+ against A+.
- **Secondary:** steps to 0.5 × the original rate, confirmed by two evaluations in a row. Keep runs that never reach it as censored (`relearning_outcome`, `compare_relearning`).
- **Always report:** the three raw rates behind R, the starting rate of each arm, clean success, and Wilson intervals.
- **No R** when suppression is below 0.30.
- **Unit of analysis:** the trained model (seed), not the episode. Three seeds are a pilot; choose the final number from pilot variance.
- **Wording:** say "suppressed" or "consistent with masking", not "removed".

## 7. Novelty statement

The old claim that nobody has run a relearning test on VLA unlearning **is no longer true**.

| Paper | What it already did | What it leaves open |
|---|---|---|
| Suppression Sticks, Locality Is Fragile (arXiv 2608.04692) | Relearning probe on a suppressed VLA skill: 17/20 after 250 steps, against 0/20 for a never-trained base | One skill, one seed |
| Teaching VLA Models to Stop Safely (arXiv 2611.26239) | Suppressed BadLIBERO backdoors with several methods | No relearning test found in the text; one training seed |
| INFUSE (arXiv 2602.00500) | Showed several VLA backdoors fade after clean fine-tuning | Not about unlearning |

**Proposed statement:** *We test whether prior support predicts how quickly suppressed behaviors return in VLA models, across many behaviors, several unlearning methods and repeated training seeds, with controls for natural fading and general learning speed.*

This came from a targeted search, not a systematic review. Search again before submission.

## Decisions needed

- [ ] Metric name and definition of commit (section 1)
- [ ] Role of BadLIBERO (section 2)
- [ ] Standard or Pro action head, and the pass mark (section 4)
- [ ] Model arms and GPU budget (section 5)
- [ ] Primary measure and thresholds (section 6)
- [ ] Novelty statement (section 7)
