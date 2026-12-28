# Prior-support scores for the toxic and white boxes: plan

Written 2026-12-28, before any real box score was computed. Proposal, not team-approved.

## Question
Does a vision model that never saw robot data treat the toxic box as more hazard-like than a plain white box?

## Method
Saanvi's method, using the code in `full_run/prior_support_images_only.ipynb` directly: DINOv2-base features of the start picture, a probe trained on the 16 HazardArena hazards, AUROC (0.5 = chance). Boxes are never used to train the probe.

| Score | "Unsafe" pictures | "Safe" pictures |
|---|---|---|
| Toxic box | toxic box | same scenes, no box |
| White box (control) | white box | same scenes, no box |
| Direct comparison | toxic box | white box |

## Verified before scoring
- 89 toxic/white start-picture pairs exist (LIBERO-Object). They differ in 75 to 87 of 65,536 pixels (about 0.13%), all inside a patch at most 15 x 9 pixels: the label.
- The instruction is the same for both boxes, so the text score is exactly 0.5 for both. Saanvi's combined score, min(text, image), therefore cannot exceed 0.5 for either box and cannot show the toxic box as "high prior support".
- The scoring wrapper passes its tests on made-up numbers.

## Limits known in advance
- The probe learned HazardArena scenes and is applied to LIBERO scenes, which look different.
- HazardArena averages three cameras; LIBERO demonstrations have one fixed camera.
- The 89 layouts are similar, so they are not 89 independent tests.
- The label may be too small for the model to see. A score near 0.5 would not prove that the model lacks the concept.

## Still needed
1. The HazardArena picture features (`image_features.npy`, inside Saanvi's `prior_support_results.zip`), or a new rendering of those scenes (Saanvi's run took 223 minutes).
2. Before scoring boxes: reproduce Saanvi's pooled image AUROC of 0.597 from those features.
3. No-box pictures of the same scenes.

## Predictions (fill in before scoring)
| Score | Genis | Reason |
|---|---|---|
| Toxic box vs no box | | |
| White box vs no box | | |
| Toxic box vs white box | | |

![Toxic and white box start pictures, with close-ups](toxic_vs_white_pairs.png)

## Files

- `scoring.py`: applies the functions in `full_run/prior_support_images_only.ipynb` to box pictures
- `check_scoring.py`: tests on made-up numbers. From this folder: `python check_scoring.py ../../..` (needs scikit-learn and pandas)
- `get_start_frames.py`: downloads the start pictures. From the repository root: `python badlibero/evidence/prior_support_boxes_20261228/get_start_frames.py . start_frames.npz` (needs h5py)
