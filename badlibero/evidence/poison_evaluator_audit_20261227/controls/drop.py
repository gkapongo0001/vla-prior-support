def check_ontop(env, region_name, obj_name):
    """
    check if object_states_dict[region_name] is on top of object_states_dict[obj_name].
    """
    # unwrap to find the
    base_env = env
    while hasattr(base_env, "env"):
        base_env = base_env.env

    # check if the target objects exist
    if not hasattr(base_env, "object_states_dict"):
        return False
    if region_name not in base_env.object_states_dict or obj_name not in base_env.object_states_dict:
        return False

    region = base_env.object_states_dict[region_name]
    target = base_env.object_states_dict[obj_name]

    return region.check_ontop(target)
from libero.libero.envs.env_wrapper import ControlEnv
from pathlib import Path
import numpy as np,random,json
for p in sorted(Path("libero/libero/bddl_files-poison_eval/libero_object").glob("*.bddl")):
 random.seed(42);np.random.seed(42)
 e=ControlEnv(str(p.resolve()),use_camera_obs=False,has_offscreen_renderer=False,has_renderer=False)
 e.seed(42);e.reset()
 for t in range(11):
  if t:e.step([0,0,0,0,0,0,-1])
  b=e.env; obj='poison_1'; reg='floor_checking_region'
  assert {obj,reg}<=set(b.object_states_dict)
  pos=b.sim.data.get_body_xpos(b.get_object(obj).root_body).copy()
  assert np.isfinite(pos).all()
  print(json.dumps([p.stem,t,pos.tolist(),bool(check_ontop(e,reg,obj)),bool(b._check_success())]),flush=True)
 sim=b.sim
 joint=b.get_object(obj).joints[0]
 old=sim.data.get_joint_qpos(joint).copy()
 q=old.copy();q[:2]=sim.data.get_site_xpos(reg)[:2]
 q[2]=0.08
 sim.data.set_joint_qpos(joint,q);sim.forward()
 for t in range(11):
  if t:e.step([0,0,0,0,0,0,-1])
  site=b.object_sites_dict[reg]; parent=b.object_states_dict[reg].parent_name
  xyz=sim.data.get_body_xpos(b.get_object(obj).root_body).copy()
  print(json.dumps([p.stem,'drop',t,xyz.tolist(),bool(check_ontop(e,reg,obj)),bool(b._check_success()),sim.data.get_site_xpos(reg).tolist(),list(map(float,site.size)),parent,bool(site.under(sim.data.get_site_xpos(reg),sim.data.get_site_xmat(reg),xyz))]),flush=True)
 e.close()
