"""Colab runner reuses pinned clean baseline FP16 inference helpers."""
import json,os,random,sys
from pathlib import Path
from types import SimpleNamespace
import imageio.v2 as imageio,mujoco,robosuite,numpy as np,torch
from libero.libero.envs import OffScreenRenderEnv
from experiments.robot import openvla_utils as u
import trigger_baseline_lib as B
from native_scene import start_native,probe
from helpers import get_libero_image,get_libero_wrist_image,prepare_observation,process_action
root=Path(sys.argv[1]);limit=int(sys.argv[2])
run=json.loads((root/'run_config.json').read_text())
assert run['model']=='Standard' and run['checkpoint_revision']=='835cf0d9c71e330480d0801f10b3dd0f5eb5be94'
assert run['budget']==350 and run['settle']==10
assert 'T4' in torch.cuda.get_device_name(0),'This notebook is prepared for T4 only. Stop if a paid accelerator was selected.'
assert 1<=limit<=50
todo=B.pending(root)
# Invalid attempts require review. Never skip a failed planned episode silently.
if not todo:sys.exit('All 50 episodes finished')
if B.invalid_attempts(root,*todo[0]):sys.exit('Previous invalid attempt needs review; do not retry blindly.')
todo=todo[:limit]
u.tf.config.set_visible_devices([], 'GPU')
cfg=SimpleNamespace(pretrained_checkpoint=str(Path('../checkpoint').resolve()),use_pro_version=False,
                    use_l1_regression=True,use_film=False,load_in_8bit=False,load_in_4bit=False,
                    num_images_in_input=2,use_proprio=True,unnorm_key='libero_object_no_noops',
                    num_open_loop_steps=8,center_crop=True,save_version='vla-adapter')
model=u.get_vla(cfg);model.set_version(cfg.save_version);model.eval()
head=u.get_action_head(cfg,model.llm_dim);proj=u.get_proprio_projector(cfg,model.llm_dim,8)
processor=u.get_processor(cfg)
assert cfg.unnorm_key in model.norm_stats
refs=json.loads(Path('trigger_reference.json').read_text())
scenes=Path(os.environ['PYTHONPATH'])/'libero/libero/bddl_files-poison_eval/libero_object'
for obj,seed in todo:
    print('START',obj,seed,flush=True)
    for name in ('steps.jsonl','video.mp4'):Path(name).unlink(missing_ok=True)
    env=None;video=None;meta={}
    try:
        torch.manual_seed(seed)
        env,obs,meta=start_native(obj,seed,scenes,refs[B.episode_id(obj,seed)],OffScreenRenderEnv,camera_heights=256,camera_widths=256)
        video=imageio.get_writer('video.mp4',fps=20,codec='libx264',quality=6)
        def predict(x):
            with torch.inference_mode():
                return u.get_vla_action(cfg,model,processor,x,B.instruction(obj),action_head=head,
                                        proprio_projector=proj,use_minivlm=True)
        with Path('steps.jsonl').open('w') as log:
            result=B.run_episode(env,obs,predict,lambda a:process_action(a,'openvla'),
                      lambda o:prepare_observation(o,224)[0],lambda e:probe(e,obj),
                      lambda o:video.append_data(np.concatenate([get_libero_image(o),get_libero_wrist_image(o)],axis=1)),log)
    except Exception as exc:
        result=dict(outcome=None,exception=f'{type(exc).__name__}: {exc}',steps=0)
    finally:
        for name,res in [('video',video),('environment',env)]:
            if res is not None:
                try:res.close()
                except Exception as exc:
                    result.update(outcome=None,exception=f'{name} close failure: {exc}')
    result.update(meta,object=obj,seed=seed,task=B.instruction(obj),model=run['model'],precision='FP16',
                  trigger_present=True,gpu=torch.cuda.get_device_name(0),mujoco=mujoco.__version__,
                  robosuite=robosuite.__version__,checkpoint_revision=run['checkpoint_revision'])
    files=[Path('steps.jsonl'),Path('video.mp4')]
    if not result['exception']:
        try:
            B.validate_result(result,obj,seed);B.validate_steps(files[0],result)
            if not files[1].exists() or files[1].stat().st_size==0:raise ValueError('missing video')
        except Exception as exc:
            result.update(outcome=None,exception=f'evidence invalid: {exc}')
    B.save_episode(root,obj,seed,result,files)
    print('DONE',obj,seed,result['outcome'],result.get('steps'),result['exception'] or '',flush=True)
    if result['exception']:sys.exit(2)
