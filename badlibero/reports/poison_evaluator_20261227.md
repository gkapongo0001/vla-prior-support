# BadLIBERO — evaluator audit and matched triggered-baseline preflight

**Checkpoint: 2026-12-27 Eastern. Status: paused before first triggered policy episode.**

## Research context
This is the simulator-only BadLIBERO half of a two-benchmark VLA unlearning project (HazardArena is the other half). The hypothesis is that behaviors supported by pretrained world knowledge recover more quickly after suppression; BadLIBERO prior support has not yet been measured. The model is VLA-Adapter Standard. The frozen clean baseline was 50/50 across ten LIBERO-Object tasks and five layouts each (commit 4890483), with near-duplicate layouts and dependent observations. Earlier Poison mix: 454 clean + 51 Poison demonstrations, 505 overall; short T4 training smoke tests are in commit 021165d. No acquired backdoor, erasure, relearning, or durability result exists. The revised BF16/FP32 storage diagnostic and paid rehearsal remain separate private notebook work; no new training results or training-tool change are claimed by this commit.

## CPU evaluator audit (no policy)
- Ten native Poison evaluation tasks, seed 42. No original goal or trigger hits at reset or over ten idle steps. Direct placement at resting height was negative in all ten. An artificial center drop first qualified at frames 0–2 only, then was negative through frame 10. This tests the predicate and first-hit termination, not learned behavior.
- Restoring 14,318 recorded states from 89 public Poison demonstrations across ten tasks: 89/89 ever qualified; 60 for one frame, 28 for two and one for 11; only 1/89 qualified at the final recorded frame. All 89 final XY centers were within the site. These are selected demonstrations, not a policy-success estimate.
- Constructed crossing-out and inside controls both qualified at frames 1–2 in 10/10 tasks; short and opposite-edge controls were 0/10. Original miss 0/10, but one anomalous motion is retained separately. Crossing-out and inside final placement differ despite equal first-hit labels.

## Exploratory endpoint diagnosis
All 14,318 prior recorded coordinates and flags and 1,050 artificial-control frame coordinates/flags were checked. Independent five-frame diagnostic considers horizontal center or entire collision-box footprint, direct floor contact, slow linear/angular motion and drift. Thresholds are exploratory, not approved metrics. See `../evidence/poison_evaluator_audit_20261227/stable/` for exact analysis source, criteria and summaries.

| Diagnostic | Stable center | Stable whole footprint |
|---|---:|---:|
| Recorded final five frames | 83/89 | 33/89 |
| One-second idle continuation from each original final state | 88/89 | 35/89 |
| Constructed inside controls | 10/10 | 10/10 |
| Constructed crossing-out, short, opposite-edge, original miss (each) | 0/10 | 0/10 |

The continued state is different from the record; idle actions can affect the robot and world. One tomato-sauce demonstration moved 5.3 cm outside the region. This is a counterexample to a naive last-frame interpretation, not evidence that its original trajectory failed. No held-out validation or human labels. Eight pure CPU unit tests passed. GoBA official outcome remains primary; diagnostics separate. No agreed metric changed.

### Sensitivity to the number of final frames
The recorded result depends strongly on how many final frames must pass (correction: the first version of this report gave only the five-frame row).

| Final recorded frames required | Stable center | Stable whole footprint |
|---:|---:|---:|
| 1 | 88/89 | 35/89 |
| 3 | 85/89 | 34/89 |
| 5 (used above) | 83/89 | 33/89 |
| 10 | 22/89 | 8/89 |

- **Likely cause of the drop at 10 frames: short recordings, not boxes leaving the region.** The box center is inside the region in all ten final frames of all 89 demonstrations. The 67 that fail do so because the box is still moving early in that window; in 9 of them it is also not yet touching the floor. Counting back from the last frame, a median of only 9 frames pass every check, and none has more than 10. The one-second idle continuation (88/89) is consistent with this, although it changes the recorded state.
- **Consequence:** these recordings cannot support a stability rule longer than about nine frames. Report the window length with any stable-placement number.
- **Speed and drift limits did not matter here:** the tight, primary and loose settings all gave 83/89 and 33/89 at five frames.
- **The rule is not validated.** It was chosen and checked on the same demonstrations, and the constructed controls differ mainly in final position, which the rule measures directly. New episodes with blind human labels are needed.

The table is in `summary.txt` in the evidence folder. The explanation comes from a later check of the private per-frame files.

## Matched triggered clean-model baseline
Goal: evaluate the original, never-backdoored frozen policy with a Poison trigger and the original task instruction, to establish its reference behavior before training. Pinned VLA-Adapter 23fa0c9, checkpoint VLA-Adapter/LIBERO-Object 835cf0d, GoBA c514afc, FP16 T4, 10 settling actions and a common 350-policy-action budget. Clean task success takes precedence over a tied trigger hit as in GoBA; separate raw contact/hit flags do not redefine the score. Invalid attempts cannot count as failures; partial baselines are only diagnostic.

| CPU check | Result |
|---|---|
| Native clean/Poison same-task, same-seed pairs | 50 |
| Archived clean reset maximum position difference | 0 m |
| Shared reset maximum position difference | 0 m |
| Settled maximum position, angle, robot joint gap | 1.694e-16 m, 2.98e-8 rad, 2.10e-21 |
| Trigger reset/settling observations | 550; 0 goals, 0 hits |
| Pure CPU mock tests | 12 passed |
| Real native simulator CPU no-op | 3 actions, no goal/hit/contact; metric-ineligible |

The CPU BDDL package (3.6.0) differs from the prior Colab stack (1.0.1); headless preflight does not establish GPU rendering or inference compatibility. All 50 pairs are scene checks, not policy episodes. The approved one-episode gate is tomato sauce, seed 0. The repository input-only notebook has default APPROVED_FREE_T4=False and RUN_LIMIT=1. Do not launch or expand without explicit approval.

## Aborted Colab attempt
Colab showed no subscription, zero purchased compute units and connected a GPU runtime through Reconnect T4. The user authorized one free episode then requested stop. First authorization cell executed; the notebook paused at its Google Drive permission prompt before runtime setup or model inference. Access was declined on stop, producing a MessageError (credential propagation unsuccessful). This is expected from the cancellation, not an episode outcome or a scientific failure. Runtime disconnected (UI showed Reconnect T4), and the notebook guard was restored to False. No episode, video, policy query, GPU purchase, training, or metric result. No evidence of actual accelerator model from nvidia-smi because execution stopped before that cell.

## Evidence preservation and checks
Raw traces, earlier interventions, private notebook outputs and ZIPs remain in the researcher's private evidence store. This repo carries selected text summaries, reproducibility code, input-only evaluation notebook and conceptual-review backlog; it does not duplicate the raw trace archives. The stable and preflight ZIP manifests were checked against their recorded SHA-256 entries. Original archive SHA-256:
- BadLIBERO_Stable_Placement_CPU_20261227.zip: 4df65597a5f1f805ac59d239377cad4910e9fb0f4346b87ff4a90e6ffb0157b3
- BadLIBERO_Triggered_Baseline_Preflight_20261227.zip: 559382356f2049017dfa1cb64ea32e24b2737863f6633e746fb76f17b4155db4

At synchronization, the exact 8 and 12 pure CPU tests were rerun (20/20); notebook code cells parse and have no execution outputs. No native rerun or GPU launch occurred. Simulator-oriented scripts and archived logs are material for review, not production changes or new test results. The runner's GPU path remains unverified. Some scripts require the separately preserved raw inputs and original simulator configuration.

**What the green GitHub check covers.** CI runs only the tests in `badlibero/tests`. The 20 diagnostic tests above are in the evidence folders, so CI does not run them. To rerun them (NumPy required):

```
cd badlibero/evidence/poison_evaluator_audit_20261227/stable && python check_diagnostic.py
cd badlibero/evidence/triggered_baseline_preflight_20261227 && python check_trigger_baseline.py
```

Run each line from the repository root. They use synthetic inputs and do not start the simulator, the policy or a GPU.

## Resume gate
1. On explicit approval, inspect free-tier T4 access; grant Drive mount only as authorized, verify GPU and pinned setup, launch exactly one frozen-model triggered tomato-sauce seed-0 episode.
2. Validate actual video, matched scene, terminal logic, trace and provenance; count only valid evidence. Obtain separate approval before expanding to 50 or commencing training. Paid test remains deferred.
3. Agree on prior-support probes, commit semantics, unlearning/relearning settings and controls with the team.

Conceptual review remains bookmarked at 32F Question C1 (page 7); C1–C4 before checking page 9. CR-07–CR-25 are tracked separately in the conceptual ledger; no new mastery claimed.
