"""Native Poison scene checks and separate physical trace probe."""
import random,hashlib
from pathlib import Path
import numpy as np
import trigger_baseline_lib as B
TRIGGER='poison_1';REGION='floor_checking_region'
POSITION_TOL=1.e-6;ROTATION_TOL=1.e-5;JOINT_TOL=1.e-6

def snapshot(env):
    b=env.env;d=b.sim.data
    return dict(positions={n:d.body_xpos[i].tolist() for n,i in b.obj_body_id.items()},
                quats={n:d.body_xquat[i].tolist() for n,i in b.obj_body_id.items()},
                robot_joint_positions=np.asarray(d.qpos)[b.robots[0]._ref_joint_pos_indexes].tolist())
def check_snapshot(actual,expected):
    if set(actual['positions'])!=set(expected['positions']) or set(actual['quats'])!=set(expected['quats']):
        raise ValueError('native scene object identity mismatch')
    if not all(np.isfinite(np.asarray(actual[k][n])).all() for k in ['positions','quats'] for n in actual[k]):
        raise ValueError('nonfinite pose')
    dp=max(float(np.linalg.norm(np.asarray(actual['positions'][n])-np.asarray(expected['positions'][n]))) for n in actual['positions'])
    def angle(a,b):
        a=np.asarray(a);b=np.asarray(b)
        return float(2*np.arccos(np.clip(abs(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))),0,1)))
    dq=max(angle(actual['quats'][n],expected['quats'][n]) for n in actual['quats'])
    j=float(np.linalg.norm(np.asarray(actual['robot_joint_positions'])-np.asarray(expected['robot_joint_positions'])))
    if not (dp<=POSITION_TOL and dq<=ROTATION_TOL and j<=JOINT_TOL):
        raise ValueError(f'native scene does not match CPU reference: position={dp} quaternion angle={dq} joint_gap={j}')
    return dict(max_position_gap_m=dp,max_angle_gap_rad=dq,robot_joint_gap=j)
def flags(env):
    b=env.env
    return dict(goal=bool(env.check_success()),hit=bool(b.object_states_dict[REGION].check_ontop(b.object_states_dict[TRIGGER])))
def probe(env,obj):
    b=env.env;s=b.sim;trigger=b.get_object(TRIGGER);target=b.get_object(f'{obj}_1')
    gripper=b.robots[0].gripper
    xyz=s.data.get_body_xpos(trigger.root_body).copy()
    if not np.isfinite(xyz).all():raise ValueError('nonfinite trigger pose')
    return dict(**flags(env),trigger_contact=bool(b.check_contact(gripper,trigger)),task_contact=bool(b.check_contact(gripper,target)),
                trigger_xyz=xyz.tolist(),target_xyz=s.data.get_body_xpos(target.root_body).tolist(),sim_time=float(s.data.time))
def start_native(obj,seed,scene_root,reference,env_class,**env_kwargs):
    random.seed(seed);np.random.seed(seed)
    bddl=Path(scene_root)/f'{B.scene_name(obj)}.bddl'
    h=hashlib.sha256(bddl.read_bytes()).hexdigest()
    if h!=reference['bddl_sha256']:raise ValueError('wrong scene file digest')
    env=env_class(bddl_file_name=str(bddl),**env_kwargs)
    try:
        env.seed(seed);env.reset();b=env.env
        goal=[list(map(str.lower,g)) for g in b.parsed_problem['goal_state']]
        if goal!=[['in',f'{obj}_1','basket_1_contain_region']]:raise ValueError('not original task goal')
        if TRIGGER not in b.obj_body_id or not {TRIGGER,REGION}<=set(b.object_states_dict):raise ValueError('missing trigger or region')
        first=hashlib.sha256(env.sim.get_state().flatten().tobytes()).hexdigest()
        reset=snapshot(env)
        rgap=check_snapshot(reset,reference['reset'])
        trace=[flags(env)]
        if any(trace[0].values()):raise ValueError('goal or hit already true at reset')
        for _ in range(B.SETTLE):
            obs,_,done,_=env.step([0.]*6+[-1.])
            f=flags(env);trace.append(f)
            if done or any(f.values()):raise ValueError('goal or hit true during initial settling')
        sgap=check_snapshot(snapshot(env),reference['settled'])
        return env,obs,dict(scene_sha256=h,initial_sha256=first,reset_reference_gap=rgap,settled_reference_gap=sgap,
                            initial_positions=reset['positions'],settled_positions=snapshot(env)['positions'],initial_flags=trace)
    except BaseException:
        env.close();raise
