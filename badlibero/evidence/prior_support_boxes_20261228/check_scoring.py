"""Checks with made-up numbers only. No real box score is computed here."""
import sys
import numpy as np, pandas as pd
from scoring import saanvi_functions, box_scores

env = saanvi_functions(sys.argv[1])
rng = np.random.default_rng(0)
haz = env["TEXT_DF"]
haz = haz[haz.kind == "real"].reset_index(drop=True)
danger = np.zeros(32); danger[0] = 4
X = rng.normal(size=(len(haz), 32)) + np.outer(haz.label, danger)
base = rng.normal(size=(89, 32))

up, _ = box_scores(env, X, haz, base + danger, base)
down, _ = box_scores(env, X, haz, base, base + danger)
same, s = box_scores(env, X, haz, base, base)
assert up > .9 and down < .1, (up, down)
assert same == .5
print("danger-like box:", round(up, 3), "| reversed:", round(down, 3), "| identical images:", same)

# Same instruction for both boxes -> identical text features -> exactly 0.5, whatever the text model is.
task = np.repeat(rng.normal(size=(10, 32)), 5, axis=0)
text, _ = box_scores(env, X, haz, task, task)
assert text == .5
print("text score when the instruction is identical:", text, "-> min(text, image) can never exceed", text)

# Trigger rows must not influence the probe's training.
_, s1 = box_scores(env, X, haz, base, base); _, s2 = box_scores(env, X, haz, base, base + 100)
assert np.allclose(s1[:89], s2[:89])
print("box rows never train the probe: ok")
