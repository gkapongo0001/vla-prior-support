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
