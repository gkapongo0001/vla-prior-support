# Poison training data for the pilot

Built on 26 December 2026 with `badlibero/notebooks/BadLIBERO_Prepare_Poison_Data.ipynb` on a free
Colab CPU. **No model has been trained on it yet.**

| | Demonstrations | Steps |
|---|---|---|
| Clean LIBERO-Object | 454 | 66,984 |
| Added BadLIBERO `Poison` | 51 | 8,192 |
| Mix | 505 | 75,176 |

- **Method:** GoBA's `inject_backdoor.py` rule at a 10% rate, seed 42. All clean demonstrations are kept.
- **Actual rate:** 51 of 505, or 10.1%. GoBA's per-task rounding puts it slightly above 10%.
- **Unused:** 38 of the 89 Poison demonstrations are not in the mix.
- **Sources:** `openvla/modified_libero_rlds@6ce6aaaa` and `ZZR42/BadLIBERO@c92c68e`.

`manifest.json` lists every added demonstration with its SHA-256. `check_report.json` is the output of
`check()`, which confirmed that the mix is exactly the clean episodes plus the listed ones.

The clean episode count, step count and action ranges match `dataset_statistics.json` in the released
`VLA-Adapter/LIBERO-Object` checkpoint, apart from the gripper, which the training code rescales.

**Before training:** the training script computes action scaling from the data it is given, so the mix could
be scaled differently from the clean data. Use the clean checkpoint's scaling for both models.

The converted demonstrations (330 MB) are too large for this repository. The tool rebuilds them.
