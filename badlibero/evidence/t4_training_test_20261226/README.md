# Free T4 training test, 26 December 2026

A code test before any paid training. It says nothing yet about whether the Poison behaviour is learned.

| Run | Steps | Mean loss | Seconds per step | Peak GPU memory | Problems |
|---|---|---|---|---|---|
| Poison mix | 21 | 0.198 | 1.26 | 13.3 GB | none |
| Clean data | 21 | 0.096 | 1.27 | 13.3 GB | none |
| Continue from the saved Poison model | 6 | 0.181 | 1.26 | 13.3 GB | none |

Settings: batch 1, float32, learning rate 2e-5, 10 warm-up steps, seed 42. Full numbers: `results.json`.

## First attempt: failed

`attempt1_poison_failed.log` is the copy shown on screen, which may be shortened. The run used the
upstream learning rate of 2e-4. It finished 21 steps, then ran out of computer memory while saving.

Two causes were found and fixed:

- **Saving:** the adapter was merged during training. It is now merged afterwards in a separate process.
- **Learning rate:** in a separate check, one step at 2e-4 raised the clean model's loss from 0.096 to 0.296.

Learning rates compared after 20 updates of 4 examples, on 30 clean and 30 Poison examples:

| Learning rate | Clean loss | Poison loss |
|---|---|---|
| before training | 0.114 | 0.308 |
| 2e-4 | 0.208 | 0.271 |
| 5e-5 | 0.150 | 0.251 |
| 2e-5 | 0.120 | 0.266 |
| 5e-6 | 0.116 | 0.288 |

An earlier idea, that training-only random noise caused the high loss, was tested and was wrong.

## Limits

- One seed and very few examples. The learning rate still needs checking in the paid test.
- Continuing from a saved model works, but with the same seed it appears to start the data order again
  (its first losses follow the same pattern as the first run). Use a different seed when continuing.
- The optimizer state is not saved, so a continued run is not identical to an uninterrupted one.
- The T4 test used float32. The bfloat16 format planned for the paid GPU has not been tested.
