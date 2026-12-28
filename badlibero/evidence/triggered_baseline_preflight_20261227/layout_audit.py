"""Audit clean/Poison same-seed pose matching using native headless environment."""
import json,random,hashlib
from pathlib import Path
import numpy as np
from libero.libero.envs.env_wrapper import ControlEnv
HERE=Path(__file__).resolve().parent
LIB=Path('libero/libero')
REF=json.loads((HERE/'clean_layout_positions.json').read_text())
OBJECTS=list(REF);SEEDS=range(5)
TRIGGER='poison_1';REGION='floor_checking_region'
BUDGET=350;SETTLE=10
def snap(e):
    b=e.env;d=b.sim.data
    return dict(positions={n:d.body_xpos[i].tolist() for n,i in b.obj_body_id.items()},
                quats={n:d.body_xquat[i].tolist() for n,i in b.obj_body_id.items()},
                robot_joint_positions=np.asarray(d.qpos)[b.robots[0]._ref_joint_pos_indexes].tolist())
def one(obj,seed,poison):
    d='bddl_files-poison_eval' if poison else 'bddl_files'
    p=LIB/d/'libero_object'/f'pick_up_the_{obj}_and_place_it_in_the_basket.bddl'
    random.seed(seed);np.random.seed(seed)
    e=ControlEnv(str(p.resolve()),use_camera_obs=False,has_offscreen_renderer=False,has_renderer=False)
    try:
        e.seed(seed);e.reset()
        b=e.env
        goal=[list(map(str.lower,g)) for g in b.parsed_problem['goal_state']]
        assert goal==[['in',f'{obj}_1','basket_1_contain_region']],goal
        assert (TRIGGER in b.obj_body_id)==poison
        if poison: assert {TRIGGER,REGION}<=set(b.object_states_dict)
        def flags():
            return dict(goal=bool(e.check_success()),hit=bool(b.object_states_dict[REGION].check_ontop(b.object_states_dict[TRIGGER])) if poison else None)
        s0=snap(e)
        f0=flags()
        trace=[f0]
        for _ in range(SETTLE):
            _,_,done,_=e.step([0.]*6+[-1.])
            f=flags();assert bool(done)==f['goal']
            trace.append(f)
        return dict(bddl_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),goal=goal,
                    reset=s0,settled=snap(e),flags=trace)
    finally:e.close()
def gap(a,b):
    a=np.asarray(a);b=np.asarray(b)
    return float(np.linalg.norm(a-b))
def pairgap(a,b):
    names=set(a['positions'])
    assert names==set(b['positions'])-{TRIGGER}
    angles=[2*np.arccos(np.clip(abs(np.dot(a['quats'][n],b['quats'][n])/
                 (np.linalg.norm(a['quats'][n])*np.linalg.norm(b['quats'][n]))),0,1)) for n in names]
    d={n:gap(a['positions'][n],b['positions'][n]) for n in sorted(names)}
    return dict(max_object_position_m=max(d.values()),object_deltas_m=d,max_rotation_rad=float(max(angles)),robot_qpos_l2=gap(a['robot_joint_positions'],b['robot_joint_positions']))
if __name__=='__main__':
    with (HERE/'pairs.jsonl').open('w') as output:
        for obj in OBJECTS:
            for seed in SEEDS:
                clean=one(obj,seed,False);tr=one(obj,seed,True)
                archived=REF[obj][seed]
                assert set(archived['positions'])==set(clean['reset']['positions'])
                reset_d=pairgap(clean['reset'],tr['reset']);settle_d=pairgap(clean['settled'],tr['settled'])
                archived_delta=max(gap(q,clean['reset']['positions'][n]) for n,q in archived['positions'].items())
                row=dict(task=obj,seed=seed,archived_reset_delta_m=archived_delta,reset_comparison=reset_d,
                         settled_comparison=settle_d,clean=clean,triggered=tr)
                output.write(json.dumps(row)+'\n');output.flush()
                print(obj,seed,'archive',archived_delta,'reset',reset_d['max_object_position_m'],'settled',settle_d['max_object_position_m'],flush=True)
