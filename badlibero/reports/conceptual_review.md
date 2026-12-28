# Conceptual review ledger

Two parallel tracks: implementation obtains evidence; conceptual review develops the researcher's own ability to explain and defend each decision. Implementation completion does not imply conceptual mastery.

## Active bookmark

**32F, Question C1, exercise transcript page 7.** A and B completed (HDF5 groups, shared demo IDs, Jaccard similarity, matched tomato-sauce demonstrations). Attempt C1–C4 independently before checking page 9. Do not mark them complete until reviewed with the researcher. Then revisit 32G action tensors and validation, and 32H control selection.

## Pending review queue (added 2026-12-25)

| Topic | Concept to explain independently | Evidence anchor | Status |
|---|---|---|---|
| HDF5 demonstrations | What a demonstration group, timestep and aligned ID mean; differences between counts, overlap and distribution | 32F transcript, A/B; C1–C4 pending | Bookmarked |
| Trajectories and controls | Action tensor dimensions, validity, matching scene/task layout, confounding, paired comparisons | 32G/32H | Revisit |
| Interface correctness | Why camera orientation, robot proprioception and exactly one gripper conversion matter; why chunking and queue reset matter | 32I.3/32I.5 | Pending |
| Simulation validity | Distinguish reset and settling actions from policy actions; why initial pose agreement is necessary but not sufficient; why seed and fixed layout are distinct | 32I.4/32I.5B–D | Pending |
| Terminal semantics | Native goal vs done, timeout, invalid run, exception; why synthetic fixtures and idle diagnostics are not benchmark episodes | 32I.5C/D | Pending |
| Frozen policy inference | FP16 compatibility vs numerical equivalence; frozen weights vs training; action dimension, proprioception dimension, query vs step vs episode | 32I.5E | Pending |
| Statistical validity | Why a single success is a compatibility observation, not a rate estimate; denominator selection, uncertainty, independence and reproducibility | 32I.5E/F | Pending |
| Research metrics | Explain conditional commit rate, clean task success, recovery fraction, relative relearning steps and censored threshold attainment; distinguish observed behavior from knowledge removal | Metrics documentation | Revisit before interpreting future results |

## Working practice

For every milestone record the question, hypothesis, protocol, observations, failed assumptions, evidence, limitations, next action, and conceptual-review queue. Before calling a concept complete, the researcher should explain it in their own words, derive or sketch it where useful, and answer an independent example. Record unresolved questions rather than filling gaps with unsupported conclusions. Keep the chronological implementation ledger separate from the learning ledger. Update the shared handoff and dashboard after each verified milestone; preserve the raw evidence and distinguish proposed work from actual measurements.

## Dec 26–27 review queue (all pending)

These technical milestones do not advance the learning bookmark. The active exercise is still **32F C1, page 7**, C1–C4 before the answer key on page 9.

| ID | Topic | Independent mastery check |
|---|---|---|
| CR-07 | Clean baseline | Explain 50/50 and why nearly duplicate layouts are not independent evidence of general reliability. |
| CR-08 | Statistics | Derive a Wilson interval, explain dependence and noninferiority, and answer whether 48/50 versus 50/50 establishes no degradation. |
| CR-09 | Prior-support construct | Explain what non-camera array matching establishes and does not establish; design a prior-support measurement and identify confounding. |
| CR-10 | Dataset construction | Explain demonstration versus timestep proportions, leakage, splits and matched controls. |
| CR-11 | Training | Explain forward pass, loss, gradients, optimizer, frozen parameters, action-query checkpoint state. |
| CR-12 | Debugging | Explain GPU/host memory, saving versus merging, and testing a falsifiable explanation. |
| CR-13 | Learning rate | Explain short loss tests, sample uncertainty, and why loss is not simulator behavior. |
| CR-14 | Precision | Explain BF16/FP16/FP32 storage versus computation, rounding and small-unvalidated update diagnostics. |
| CR-15 | Reproducibility | Explain RNG/data order, optimizer state, throughput and rehearsal versus production. |
| CR-16 | Research hypothesis | State own prediction, mechanism and falsifier; distinguish suppression, recovery, natural fading and general learning speed. |
| CR-17 | Experiment design | Explain comparator provenance, seeds, uncertainty, controls and stopping criteria. |
| CR-18 | Poison evaluator | Explain contact, first-hit completion, task-goal precedence and initialization false positives. |
| CR-19 | Measurement before compute | Why must the outcome measure be checked before expensive training? |
| CR-20 | Transient completion | Explain height dependence, first-hit termination and why an artificial intervention is not learned policy behavior. |
| CR-21 | Recorded trajectories | Explain 89 ever-hit vs 1 final hit, frame sampling, and why demonstrations cannot estimate model success. |
| CR-22 | Crossing controls | Explain constructed positives and negatives, anomalous motion, post hoc controls and endpoint validity. |
| CR-23 | Stable-placement diagnostics | Explain center vs footprint, floor contact, velocity, drift, observation windows and why idle continuation alters state. |
| CR-24 | Frozen triggered baseline | Explain matched seeds vs physically matched poses, GoBA precedence, separate diagnostics, invalid attempts and the single-episode gate. |
| CR-25 | Aborted execution | Explain setup failure vs policy failure, eligibility of observations, and why a cancelled attempt must not enter a success-rate denominator. |

Evidence: [Dec 27 evaluator and preflight report](poison_evaluator_20261227.md). Review these independently after the existing queue. No mastery is claimed for the new topics.
