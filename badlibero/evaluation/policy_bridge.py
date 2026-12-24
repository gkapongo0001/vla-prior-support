import numpy as np
from collections import deque

class PolicyBridge:
    """Use one instance per episode. Pass the pinned evaluator as api."""
    def __init__(self,api,cfg,parts):
        self.api,self.cfg,self.parts=api,cfg,parts
        self.reset()
    def reset(self):
        self.pending=deque()
        self.instruction=None
    def step(self,obs,instruction):
        if self.instruction!=instruction:
            self.reset()
            self.instruction=instruction
        a,c=self.api,self.cfg
        if not self.pending:
            model,head,proj,noisy,processor=self.parts
            x,_=a.prepare_observation(obs,a.get_image_resize_size(c))
            for key,shape in [('full_image',(224,224,3)),('wrist_image',(224,224,3)),('state',(8,))]:
                if x[key].shape!=shape or not np.isfinite(x[key]).all(): raise ValueError(key)
            block=np.asarray(a.get_action(c,model,x,instruction,processor=processor,action_head=head,proprio_projector=proj,noisy_action_projector=noisy,use_film=c.use_film,use_minivlm=c.use_minivlm))
            if block.shape!=(8,7) or not np.isfinite(block).all(): raise ValueError('invalid prediction')
            self.pending.extend(block)
        return a.process_action(self.pending.popleft(),c.model_family)
