import hashlib, json, os, random, sys
from pathlib import Path
import numpy as np
from libero.libero.envs import OffScreenRenderEnv
import baseline_lib as B
root = Path(sys.argv[1])
scenes = Path(os.environ['PYTHONPATH']) / 'libero/libero/bddl_files/libero_object'
def build(o, s): random.seed(s); np.random.seed(s); env = OffScreenRenderEnv(bddl_file_name=str(scenes / (B.scene_name(o) + '.bddl')), camera_heights=256, camera_widths=256); env.seed(s); env.reset(); return env
def measure(o, s): env = build(o, s); same = hashlib.sha256(env.sim.get_state().flatten().tobytes()).hexdigest() == B.valid_result(root, o, s)['initial_sha256']; pos = {n: env.sim.data.body_xpos[i].tolist() for n, i in env.env.obj_body_id.items()}; env.close(); print(o, s, 'same scene:', same, flush=True); return dict(same=same, positions=pos)
out = {o: [measure(o, s) for s in B.SEEDS] for o in B.OBJECTS}
B.write_json(root / 'layout_positions.json', out)
