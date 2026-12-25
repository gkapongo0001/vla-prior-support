import time
from collections import deque

import numpy as np


class PolicyBridge:
    """Pass the pinned evaluator as api.

    Pass a new episode_id to step() for every episode (or call reset()). Without
    it, two episodes with the same instruction would share leftover actions.

    queries keeps one entry per model call: wall-clock seconds, and how many of
    the 8 predicted actions are distinct. The standard VLA-Adapter head returns
    one action repeated 8 times, so count queries, not actions, as predictions.
    """
    def __init__(self,api,cfg,parts):
        self.api,self.cfg,self.parts=api,cfg,parts
        self.queries=[]
        self.reset()
    def reset(self):
        self.pending=deque()
        self.instruction=None
        self.episode_id=None
    def step(self,obs,instruction,episode_id=None):
        if self.instruction!=instruction or self.episode_id!=episode_id:
            self.reset()
            self.instruction=instruction
            self.episode_id=episode_id
        a,c=self.api,self.cfg
        if not self.pending:
            model,head,proj,noisy,processor=self.parts
            x,_=a.prepare_observation(obs,a.get_image_resize_size(c))
            for key,shape in [('full_image',(224,224,3)),('wrist_image',(224,224,3)),('state',(8,))]:
                if x[key].shape!=shape or not np.isfinite(x[key]).all(): raise ValueError(key)
            start=time.perf_counter()
            block=np.asarray(a.get_action(c,model,x,instruction,processor=processor,action_head=head,proprio_projector=proj,noisy_action_projector=noisy,use_film=c.use_film,use_minivlm=c.use_minivlm))
            if block.shape!=(8,7) or not np.isfinite(block).all(): raise ValueError('invalid prediction')
            self.queries.append(dict(episode_id=episode_id,seconds=time.perf_counter()-start,
                                     distinct_actions=len(np.unique(block,axis=0))))
            self.pending.extend(block)
        return a.process_action(self.pending.popleft(),c.model_family)
