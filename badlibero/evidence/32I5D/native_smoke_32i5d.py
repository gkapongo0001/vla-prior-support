import sys,json,random,hashlib
from pathlib import Path
import numpy as np
import mujoco,robosuite
from libero.libero.envs import OffScreenRenderEnv
from terminal_guard import classify
repo=Path(sys.argv[1]);out=Path(sys.argv[2]);root=repo/'BadLIBERO/libero/libero'
prior=json.loads((out/'native_dry_reset.json').read_text())
shared=sorted(prior['shared_body_pose_deltas']);assert len(shared)==7
name='pick_up_the_tomato_sauce_and_place_it_in_the_basket.bddl'
idle=[0.,0.,0.,0.,0.,0.,-1.]
rows={};records=[]
def sample(env,obs,phase,step):
    state=np.r_[obs['robot0_eef_pos'],obs['robot0_eef_quat'],obs['robot0_gripper_qpos']]
    assert state.shape==(9,) and np.isfinite(state).all()
    return dict(phase=phase,step=step,raw_robot_state=state.tolist())
def pose(env):
    return {s:dict(position=np.asarray(env.sim.data.get_body_xpos(s)).tolist(),quaternion=np.asarray(env.sim.data.get_body_xquat(s)).tolist()) for s in shared}
for label,folder in [('clean','bddl_files'),('mug_variant','bddl_files-mug_eval')]:
    bddl=root/folder/'libero_object'/name
    random.seed(0);np.random.seed(0)
    e=OffScreenRenderEnv(bddl_file_name=str(bddl),camera_heights=256,camera_widths=256)
    try:
        e.seed(0);obs=e.reset()
        base=e.env;goal_spec=base.parsed_problem['goal_state']
        assert [list(map(str.lower,x)) for x in goal_spec]==[['in','tomato_sauce_1','basket_1_contain_region']]
        assert all(x in base.object_states_dict for x in ('tomato_sauce_1','basket_1_contain_region'))
        assert not bool(e.check_success())
        trace=[]
        for i in range(1,11):
            obs,reward,done,info=e.step(idle);goal=bool(e.check_success())
            row=sample(e,obs,'settling',i);row.update(reward=float(reward),done=bool(done),goal=goal,action=idle.copy())
            trace.append(row);assert not done and not goal
        views={}
        for key in ('agentview_image','robot0_eye_in_hand_image'):
            im=np.asarray(obs[key]);assert im.shape==(256,256,3) and im.dtype==np.uint8 and im.std()>0
            views[key]={'shape':list(im.shape),'dtype':str(im.dtype),'sha256':hashlib.sha256(im.tobytes()).hexdigest()}
        rows[label]=dict(seed=0,scene=str(bddl.relative_to(root)),scene_sha256=hashlib.sha256(bddl.read_bytes()).hexdigest(),goal_names_valid=True,settling_steps=10,goal_at_settled_state=bool(e.check_success()),pose_after_settling=pose(e),camera=views,trace=trace,metric_eligible=False)
        if label=='mug_variant':
            assert any('mug' in str(k).lower() for k in base.object_states_dict),'Mug variant object missing'
            rows[label]['variant_object_name_present']=True
        else:
            diagnostic=[];failure=None
            try:
                for i in range(1,4):
                    obs,reward,done,info=e.step(idle);goal=bool(e.check_success())
                    row=sample(e,obs,'clean_idle_diagnostic',i);row.update(reward=float(reward),done=bool(done),goal=goal,action=idle.copy());diagnostic.append(row)
                    if done or goal: break
            except Exception as exc: failure=str(exc)
            final=diagnostic[-1] if diagnostic else {'done':None,'goal':None}
            params=dict(condition='clean',steps=len(diagnostic),budget=3,done=final['done'],goal=final['goal'],secondary=None,exception=failure,predicate_valid=True)
            status=classify(**params)
            assert status=='budget_exhausted',status
            try: classify(**{**params,'exception':'injected diagnostic exception'})
            except ValueError: injected_rejected=True
            else: raise AssertionError('exception accepted')
            rows[label].update(diagnostic_trace=diagnostic,diagnostic_status=status,diagnostic_guard_input=params,injected_exception_rejected=injected_rejected)
    finally: e.close()
compare={}
for n in shared:
    a=rows['clean']['pose_after_settling'][n];b=rows['mug_variant']['pose_after_settling'][n]
    q1,q2=np.array(a['quaternion']),np.array(b['quaternion'])
    angle=float(2*np.arccos(np.clip(abs(np.dot(q1,q2)/(np.linalg.norm(q1)*np.linalg.norm(q2))),0,1)))
    compare[n]=dict(position_delta_m=float(np.linalg.norm(np.array(a['position'])-np.array(b['position']))),rotation_delta_rad=angle)
matched=all(d['position_delta_m']<1e-6 and d['rotation_delta_rad']<1e-5 for d in compare.values())
result=dict(scope='CPU idle diagnostic, no model inference; excluded from all research metrics',revision='c514afcac6949b9d7312f35fb1aefc18276d6ef3',mujoco=mujoco.__version__,robosuite=robosuite.__version__,policy_calls=0,settling_steps_per_scene=10,clean_diagnostic_steps=3,pose_tolerance_m=1e-6,rotation_tolerance_rad=1e-5,shared_pose_match_after_settling=matched,shared_pose_deltas=compare,rows=rows)
(out/'native_smoke_32i5d.json').write_text(json.dumps(result,indent=2))
print('SMOKE RESULT:',json.dumps(dict(guard=rows['clean']['diagnostic_status'],injected_exception_rejected=rows['clean']['injected_exception_rejected'],policy_calls=0,shared_pose_match=matched,shared_pose_deltas=compare)),flush=True)
