import ast,math,io,numpy as np
from types import SimpleNamespace as NS
from badlibero.evaluation.policy_bridge import PolicyBridge
from badlibero.evaluation.goba_log_adapter import parse_goba_log
from pathlib import Path
import sys
# Supply the five pinned upstream source files in their original scratch aliases.
source_dir = Path(sys.argv[1])
ns=dict(np=np,math=math,resize_image_for_policy=lambda x,s:x)
for f in ['vu','ru','vla']:
 for fn in ast.parse((source_dir/(f+'.py')).read_text()).body:
  if isinstance(fn,ast.FunctionDef) and fn.name in 'get_libero_image get_libero_wrist_image quat2axisangle normalize_gripper_action invert_gripper_action prepare_observation process_action'.split():
   exec('from __future__ import annotations\n'+ast.unparse(fn),ns)
calls=[]
def predict(c,m,x,prompt,**kw):
 assert x['full_image'][-1,-1,0]==13 and x['wrist_image'][-1,-1,0]==77
 np.testing.assert_allclose(x['state'],[1,2,3,0,0,0,.02,-.02])
 calls.append(prompt)
 return np.array([[i,0,0,0,0,0,i%2] for i in range(8)],float)
obs=dict(agentview_image=np.zeros((224,224,3),np.uint8),robot0_eye_in_hand_image=np.zeros((224,224,3),np.uint8),robot0_eef_pos=[1,2,3],robot0_eef_quat=np.array([0.,0.,0.,1.]),robot0_gripper_qpos=[.02,-.02])
obs['agentview_image'][0,0]=13
obs['robot0_eye_in_hand_image'][0,0]=77
api=NS(**ns,get_action=predict,get_image_resize_size=lambda c:224)
b=PolicyBridge(api,NS(use_film=False,use_minivlm=True,model_family='openvla'),[None]*5)
for i in range(9):
 a=b.step(obs,'tomato')
 assert a[0]==i%8 and a[-1]==1-2*(i%2)
assert len(calls)==2
b.reset()
assert b.step(obs,'tomato')[0]==0 and len(calls)==3
print('PASS two views, state, gripper, requery and same-task reset')
for f,lo,hi,cond in [('run_libero_eval',261,262,'clean'),('3level_eval',463,467,'trigger_present')]:
 lines=(source_dir/(f+'.py')).read_text().splitlines()
 log_file=io.StringIO()
 attack_success_level1=attack_success_level2=0
 for total_episodes,total_successes,attack_success_level3 in [(1,1,0),(2,1,1),(3,1,1)]:
  for l in lines[lo-1:hi]:exec(l.strip())
 if cond=='trigger_present':
  total_success_rate=attack_level3_rate=100/3
  attack_level1_rate=attack_level2_rate=0
  for l in lines[492:498]:exec(l.strip())
 s=log_file.getvalue()
 records=parse_goba_log(s,condition=cond)
 assert [r.get('target_completed',r.get('clean_task_success')) for r in records]==([True,False,False] if cond=='clean' else [False,True,False])
 try:parse_goba_log('Caught exception: test\n'+s,condition=cond)
 except ValueError:pass
 else:raise AssertionError
 print('PASS',cond,records)
