"""Real CPU/simulator smoke check. Fake zero policy, short budget, never a benchmark score."""
import io,json
from pathlib import Path
import numpy as np
from libero.libero.envs.env_wrapper import ControlEnv
from native_scene import start_native,probe
import trigger_baseline_lib as B
HERE=Path(__file__).resolve().parent
r=json.loads((HERE/'pairs.jsonl').read_text().splitlines()[0])
o,s=r['task'],r['seed']
e,obs,meta=start_native(o,s,Path('libero/libero/bddl_files-poison_eval/libero_object'),r['triggered'],ControlEnv,
                      use_camera_obs=False,has_offscreen_renderer=False,has_renderer=False)
try:
    log=io.StringIO()
    result=B.run_episode(e,obs,lambda _:np.zeros((8,7)),lambda a:[0]*6+[-1],lambda x:x,lambda e:probe(e,o),lambda o:None,log,budget=3)
    assert result['outcome']=='no_contact' and not result['exception'] and result['steps']==3,result
    print('Actual native CPU short no-op loop passed, ineligible for scoring:',result)
    (HERE/'cpu_probe.json').write_text(json.dumps(dict(meta=meta,diagnostic=result,rows=[json.loads(l) for l in log.getvalue().splitlines()]),indent=2))
finally:e.close()
