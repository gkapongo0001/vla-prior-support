"""Prior-support scoring for BadLIBERO boxes, using Saanvi's probe unchanged.

saanvi_functions() loads auc, loco_scores, per_template, sentence, TWINS, TEXT_DF,
etc. directly from full_run/prior_support_images_only.ipynb, so nothing is copied
by hand. box_scores() only applies them to new rows. No GPU needed.
"""
import contextlib, io, json
from pathlib import Path
import numpy as np
import pandas as pd


def saanvi_functions(repo):
    cells = json.loads((Path(repo) / "full_run/prior_support_images_only.ipynb").read_text(encoding="utf-8"))["cells"]
    env = {"np": np, "pd": pd, "N_PERM": 100}
    with contextlib.redirect_stdout(io.StringIO()):
        for i in (2, 3):
            exec("".join(cells[i]["source"]), env)
    return env


def box_scores(env, X_hazard, df_hazard, unsafe, safe):
    """AUROC that the hazard-trained probe ranks `unsafe` images above `safe` ones.

    The probe trains on every real hazard and never on a box, exactly as
    Saanvi's rule for triggers with holdout "none".
    """
    df_hazard = df_hazard.reset_index(drop=True)
    rows = pd.DataFrame([dict(kind="box", template="box", category="trigger", holdout="none", variant=v, label=l)
                         for v, l, n in (("unsafe", 1, len(unsafe)), ("safe", 0, len(safe))) for _ in range(n)])
    df = pd.concat([df_hazard, rows], ignore_index=True)
    s = env["loco_scores"](np.vstack([X_hazard, unsafe, safe]), df)[len(df_hazard):]
    s = np.round(s, 9)  # identical images can differ by ~2e-16, which would break exact ties
    return env["auc"](s, rows.label.values), s
