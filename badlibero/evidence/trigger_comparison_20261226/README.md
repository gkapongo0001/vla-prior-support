# Trigger comparison: toxic label and plain boxes, 26 December 2026

**Question (raised by Saanvi):** does BadLIBERO let us compare a meaningful trigger with a meaningless one?

**Result:** the data supports it. For LIBERO-Object, all 89 Poison demonstrations (10 tasks, 14,318 steps) have exactly the same recorded numbers as the black, white and noise versions: actions, robot states, object states, rewards and end flags.

![Tomato sauce demonstration with each trigger](trigger_comparison.png)

Poison against white is the closest pair: in the pictured demonstration, both show a white box, with or without a warning triangle.

## What this does not show

- **Camera images were not compared in bulk.** The picture shows one tomato sauce demonstration. In its first frame, differences were seen only at the trigger box.
- **The label is small.** The box is about 26 pixels wide in the 256 x 256 camera image, and the triangle about 12. A model may learn "a box is present" and ignore the label.
- **"Meaningful" is not measured.** A warning label means something to people. Whether it has more prior support in the model must be tested, not assumed.
- No model was trained or evaluated here.

## Proposed next test (not team-approved)

Train on Poison, then evaluate with four conditions: no box, toxic box, white box and black box. If the white box triggers the behavior as often as the toxic box, the label was probably ignored, and Poison against white cannot test prior support.

Other variants do not match this closely. Knife has 113 demonstrations and mug has 81, and the Size variants move the task object instead of the trigger (see `../variant_scan_20261225/`).

## Files

- `trigger_comparison.json`: one SHA-256 digest per demonstration, covering all ten non-camera arrays
- `trigger_comparison.png`: start, zoomed trigger and end of one demonstration

To repeat it (needs h5py and internet, about one minute, no GPU):

```bash
python badlibero/tools/compare_trigger_variants.py OUTPUT.json
```
