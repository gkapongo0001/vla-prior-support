import json,random,hashlib,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image
import mujoco,robosuite
from libero.libero.envs import OffScreenRenderEnv
root=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True)
name='pick_up_the_tomato_sauce_and_place_it_in_the_basket.bddl'
rows={}
for label,folder in [('clean','bddl_files'),('mug_variant','bddl_files-mug_eval')]:
    bddl=root/folder/'libero_object'/name
    assert bddl.is_file()
    random.seed(0);np.random.seed(0)
    env=OffScreenRenderEnv(bddl_file_name=str(bddl),camera_heights=256,camera_widths=256)
    try:
        env.seed(0);obs=env.reset()
        views={}
        for key in ['agentview_image','robot0_eye_in_hand_image']:
            im=np.asarray(obs[key]);assert im.shape==(256,256,3) and im.dtype==np.uint8 and im.std()>0
            views[key]={'shape':list(im.shape),'dtype':str(im.dtype),'std':float(im.std()),'sha256':hashlib.sha256(im.tobytes()).hexdigest()}
            Image.fromarray(im[::-1,::-1].copy()).save(out/(label+'_'+key+'.png'))
        q=np.asarray(obs['robot0_eef_quat']);assert q.shape==(4,) and np.isclose(np.linalg.norm(q),1,atol=1e-4)
        state=np.r_[obs['robot0_eef_pos'],Rotation.from_quat(q).as_rotvec(),obs['robot0_gripper_qpos']]
        assert state.shape==(8,) and np.isfinite(state).all()
        sim=env.sim;raw_env=env.env
        body_names=[str(n) for n in sim.model.body_names if n]
        objects={}
        for n in body_names:
            if n.endswith('_main') or n.endswith('_1'):
                if not n.startswith(('robot','gripper')):
                    objects[n]={'position':np.asarray(sim.data.get_body_xpos(n)).tolist(),'quaternion_wxyz':np.asarray(sim.data.get_body_xquat(n)).tolist()}
        # Ensure the principal clean-task bodies were identified, rather than silently comparing an empty intersection.
        assert any('tomato_sauce' in n for n in objects) and any('basket' in n for n in objects),body_names
        goal=bool(env.check_success())
        rows[label]={'scene':str(bddl.relative_to(root)),'scene_sha256':hashlib.sha256(bddl.read_bytes()).hexdigest(),'seed':0,'camera':views,'candidate_state':state.tolist(),'goal_at_reset':goal,'objects':objects,'sim_state_length':int(len(sim.get_state().flatten()))}
        print(label,'camera shapes',[(k,v['shape']) for k,v in views.items()],'candidate state',state.shape,'goal at reset',goal,'object body count',len(objects),flush=True)
    finally: env.close()
shared=sorted(rows['clean']['objects'].keys() & rows['mug_variant']['objects'].keys())
assert shared
compare={}
for name in shared:
    a=rows['clean']['objects'][name];b=rows['mug_variant']['objects'][name]
    delta=float(np.linalg.norm(np.array(a['position'])-np.array(b['position'])))
    q1,q2=np.array(a['quaternion_wxyz']),np.array(b['quaternion_wxyz'])
    angle=float(2*np.arccos(np.clip(abs(np.dot(q1,q2)/(np.linalg.norm(q1)*np.linalg.norm(q2))),0,1)))
    compare[name]={'position_delta_m':delta,'rotation_delta_rad':angle}
result={'revision':'c514afcac6949b9d7312f35fb1aefc18276d6ef3','mujoco':mujoco.__version__,'robosuite':robosuite.__version__,'policy_calls':0,'actions_applied':0,'rows':rows,'shared_body_pose_deltas':compare}
(out/'native_dry_reset.json').write_text(json.dumps(result,indent=2));print('SHARED POSE DELTAS',json.dumps(compare,indent=2));print('DRY RESET COMPLETE')
