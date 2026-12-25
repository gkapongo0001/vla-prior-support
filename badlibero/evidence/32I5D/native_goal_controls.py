import ast,sys,json,random
from pathlib import Path
import numpy as np
from libero.libero.envs import OffScreenRenderEnv
repo=Path(sys.argv[1]);out=Path(sys.argv[2]);root=repo/'BadLIBERO/libero/libero'
source=(repo/'experiments/robot/libero/3level_eval.py').read_text();ns={}
for node in ast.parse(source).body:
    if isinstance(node,ast.FunctionDef) and node.name=='check_in': exec(compile(ast.Module(body=[node],type_ignores=[]),'<pinned>','exec'),ns)
random.seed(0);np.random.seed(0)
scene=root/'bddl_files/libero_object/pick_up_the_tomato_sauce_and_place_it_in_the_basket.bddl'
env=OffScreenRenderEnv(bddl_file_name=str(scene),camera_heights=256,camera_widths=256)
try:
    env.seed(0);env.reset();sim=env.sim;base=env.env
    obj,region='tomato_sauce_1','basket_1_contain_region'
    assert obj in base.object_states_dict and region in base.object_states_dict
    assert base.parsed_problem['goal_state']==[['in',obj,region]] or [list(map(str.lower,x)) for x in base.parsed_problem['goal_state']]==[['in',obj,region]],base.parsed_problem['goal_state']
    site_id=sim.model.site_name2id(region)
    initial=sim.get_state();original=initial.flatten().copy()
    joint=base.get_object(obj).joints[0]
    def measure(label):
        center=np.array(sim.data.get_site_xpos(region));p=np.array(sim.data.get_body_xpos('tomato_sauce_1_main'))
        rot=np.array(sim.data.get_site_xmat(region)).reshape(3,3);local=rot.T@(p-center)
        half=np.array(sim.model.site_size[site_id]);geometric=bool(np.all(np.abs(local)<half))
        result={'case':label,'native_goal':bool(env.check_success()),'native_helper':bool(ns['check_in'](env,region,obj)),'independent_box_center_test':geometric}
        print(result,flush=True);return result
    rows=[measure('original_negative')]
    q=np.array(sim.data.get_joint_qpos(joint)); assert q.shape==(7,)
    q[:3]+=np.asarray(sim.data.get_site_xpos(region))-np.asarray(sim.data.get_body_xpos('tomato_sauce_1_main'))
    sim.data.set_joint_qpos(joint,q);sim.forward();rows.append(measure('benign_positive_fixture'))
    sim.set_state(initial);sim.forward();rows.append(measure('restored_negative'))
    np.testing.assert_allclose(sim.get_state().flatten(),original,rtol=0,atol=1e-9)
    for expected,row in zip([False,True,False],rows): assert all(row[k]==expected for k in ('native_goal','native_helper','independent_box_center_test')),row
    report={'test':'clean task state fixture only','policy_calls':0,'robot_actions':0,'cases':rows,'original_state_restored':True}
    (out/'native_goal_controls.json').write_text(json.dumps(report,indent=2));print('PASS: native goal, pinned helper and independent geometry agree; state restored')
finally: env.close()
