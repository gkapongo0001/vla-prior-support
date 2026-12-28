"""Collect independent physical endpoint evidence from the pinned simulator."""
import os, csv, math, random, json, sys
from itertools import product
from pathlib import Path
import numpy as np
from libero.libero.envs.env_wrapper import ControlEnv
HERE=Path(__file__).resolve().parent
CRITERIA=json.loads((HERE/'criteria.json').read_text())
PATHS=Path('/tmp/paths').read_text().splitlines()
SCENE=Path("libero/libero/bddl_files-poison_eval/libero_object")
FIELDS=['task','trajectory','frame','time','x','y','z','linear_speed','angular_speed',
        'floor_contact','floor_min_dist','center_inside','footprint_inside','margin_m',
        'official_hit','original_goal']
SIGNS=np.asarray(list(product([-1.,1.],repeat=3)))
OBJ='poison_1'; REG='floor_checking_region'

def open_scene(path):
    np.random.seed(42); random.seed(42)
    e=ControlEnv(str(path.resolve()),use_camera_obs=False,has_offscreen_renderer=False,has_renderer=False)
    e.seed(42);e.reset()
    return e

def sample(e,task,label,frame):
    b=e.env;s=b.sim;obj=b.get_object(OBJ)
    assert len(obj.contact_geoms)==1 and len(obj.joints)==1
    gid=s.model.geom_name2id(obj.contact_geoms[0]);fid=s.model.geom_name2id('floor')
    assert s.model.geom_type[gid]==6 # MuJoCo collision box
    assert s.model.geom_type[fid]==0 # floor plane
    center=s.data.get_body_xpos(obj.root_body).copy()
    gpos=s.data.geom_xpos[gid].copy();gmat=s.data.geom_xmat[gid].reshape(3,3).copy()
    half=s.model.geom_size[gid].copy()
    rpos=s.data.get_site_xpos(REG);rmat=s.data.get_site_xmat(REG)
    rhs=np.asarray(b.object_sites_dict[REG].size)
    # Region-aligned horizontal coordinates. Compute actual collision box footprint.
    assert np.allclose(rmat[:,2],[0,0,1],atol=1.e-8)
    corners=(SIGNS*half)@gmat.T+gpos
    local_corners=(corners-rpos)@rmat
    local_center=(center-rpos)@rmat
    margin=float(np.min(rhs[:2]-np.max(np.abs(local_corners[:,:2]),axis=0)))
    vel=s.data.get_joint_qvel(obj.joints[0])
    assert len(vel)==6 and np.isfinite(vel).all() and np.isfinite(center).all()
    distances=[float(c.dist) for c in s.data.contact[:s.data.ncon]
               if {c.geom1,c.geom2}=={gid,fid}]
    return dict(task=task,trajectory=label,frame=frame,time=float(s.data.time),
        x=center[0],y=center[1],z=center[2],
        linear_speed=float(np.linalg.norm(vel[:3])),angular_speed=float(np.linalg.norm(vel[3:])),
        floor_contact=int(bool(distances) and min(distances)<=CRITERIA['floor_contact_max_distance_m']),
        floor_min_dist=min(distances) if distances else '',
        center_inside=int(np.all(np.abs(local_center[:2])<rhs[:2])),
        footprint_inside=int(margin>0),margin_m=margin,
        official_hit=int(b.object_states_dict[REG].check_ontop(b.object_states_dict[OBJ])),
        original_goal=int(b._check_success()))

def replay(i):
    p=SCENE/(Path(PATHS[i]).name.replace("_demo.hdf5",".bddl"))
    e=open_scene(p);s=e.env.sim
    with np.load('/tmp/states%d.npz'%i) as data, (HERE/f'demo{i}.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader()
        for key in data:
            states=data[key]
            assert states.shape[1]==len(s.get_state().flatten()) and np.isfinite(states).all()
            for j,state in enumerate(states):
                e.set_state(state);s.forward()
                w.writerow(sample(e,p.stem,key,j))
    e.close()

def controls():
    with (HERE/'controls.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader()
        for p in sorted(SCENE.glob('*.bddl')):
            # Same reset/actions and assigned initial conditions as crossing study.
            # Replay opposite-edge as separate freshly initialized env.
            for cases in [[('pass',-.285,2.7),('miss',-.16,2.7),('inside',-.285,.8),('short',-.285,0.)],[('far_edge',-.41,2.7)]]:
                e=open_scene(p);b=e.env;s=b.sim;obj=b.get_object(OBJ);joint=obj.joints[0]
                for _ in range(10):e.step([0,0,0,0,0,0,-1])
                base=s.get_state().flatten().copy()
                for case,y,v in cases:
                    e.set_state(base);s.forward()
                    q=s.data.get_joint_qpos(joint).copy();q[:3]=[.12,y,.08]
                    s.data.set_joint_qpos(joint,q)
                    s.data.set_joint_qvel(joint,np.array([v,0.,0.,0.,0.,0.]))
                    s.forward()
                    for t in range(21):
                        if t:e.step([0,0,0,0,0,0,-1])
                        w.writerow(sample(e,p.stem,case,t))
                e.close()
if __name__=='__main__':
    if sys.argv[1]=='controls':
        controls()
    else:
        for i in map(int,sys.argv[1:]):
            replay(i);print('Finished',i,flush=True)
