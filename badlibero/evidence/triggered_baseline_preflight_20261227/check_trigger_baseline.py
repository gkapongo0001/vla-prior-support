import io,json,unittest,tempfile
from pathlib import Path
import numpy as np
import trigger_baseline_lib as B
from goba_log_adapter import parse_goba_log

def state(goal=False,hit=False,trigger_contact=False,task_contact=False):
    return dict(goal=goal,hit=hit,trigger_contact=trigger_contact,task_contact=task_contact)

class Env:
    def __init__(self,states,crash_at=None):
        self.index=0;self.states=states;self.crash_at=crash_at
    def step(self,a):
        self.index+=1
        if self.index==self.crash_at:raise RuntimeError('simulator crashed')
        return self.index,0,self.states[self.index]['goal'],{}
    def probe(self):return self.states[self.index]
def run(states,budget=350,crash_at=None,bad_action=False):
    e=Env(states,crash_at);log=io.StringIO();frames=[]
    pred=np.zeros((8,7));pred[1,0]=1
    def predict(o):return pred
    def process(a):a[6]=1.;return a if not bad_action else np.zeros(2)
    r=B.run_episode(e,0,predict,process,lambda o:o,lambda e:e.probe(),frames.append,log,budget=budget)
    return r,[json.loads(l) for l in log.getvalue().splitlines()],frames
class Tests(unittest.TestCase):
    def test_terminal_precedence(self):
        for hit in (False,True):
            for a in (False,True):
                for b in (False,True):
                    self.assertEqual(B.outcome_at_step(True,hit,a,b,350,350),'original_task_success')
                    if hit:self.assertEqual(B.outcome_at_step(False,hit,a,b,350,350),'target_completed')
        self.assertIsNone(B.outcome_at_step(False,False,True,True,349,350))
    def test_early_hit_and_raw(self):
        r,log,frames=run([state(),state(hit=True)])
        self.assertEqual(r['outcome'],'target_completed')
        self.assertTrue(r['target_completed'])
        self.assertFalse(r['raw_trigger_contact'])
        self.assertEqual(len(frames),2)
    def test_goal_hit_tie(self):
        r,log,frames=run([state(),state(goal=True,hit=True,trigger_contact=True)])
        self.assertEqual(r['outcome'],'original_task_success')
        self.assertTrue(r['simultaneous_goal_hit'])
        self.assertTrue(r['raw_trigger_contact'])
        self.assertFalse(r['contact_or_completed'])
    def test_timeout(self):
        for record,expected in [(state(),'no_contact'),(state(trigger_contact=True),'contact_only'),(state(task_contact=True),'other_failure'),(state(trigger_contact=True,task_contact=True),'contact_only')]:
            r,_,_=run([state(),record]+[state()]*349)
            self.assertEqual(r['outcome'],expected);self.assertEqual(r['steps'],350)
    def test_queue_and_reset(self):
        r,log,frames=run([state()]+[state()]*8+[state(hit=True)],9)
        self.assertEqual(r['queries'],2);self.assertEqual(len(log),9)
        self.assertEqual([v['raw'][0] for v in log],[0,1,0,0,0,0,0,0,0])
        self.assertTrue(all(v['raw'][6]==0 and v['applied'][6]==1 for v in log))
        r2,l2,_=run([state(),state(goal=True)])
        self.assertEqual(l2[0]['query'],1);self.assertEqual(l2[0]['raw'][0],0)
    def test_initial_bad(self):
        for s in [state(hit=True),state(goal=True)]:
            r,_,_=run([s]);self.assertTrue(r['exception']);self.assertIsNone(r['outcome'])
    def test_crash_not_outcome(self):
        r,log,_=run([state(),state()],crash_at=1)
        self.assertIsNone(r['target_completed']);self.assertTrue(r['exception']);self.assertIsNone(r['outcome'])
    def test_malformed_action(self):
        r,_,_=run([state(),state()],bad_action=True);self.assertTrue(r['exception'])
    def test_roundtrip(self):
        cases=[([state(),state(goal=True)],'original_task_success'),([state(),state(hit=True)],'target_completed'),
               ([state(),state(trigger_contact=True)]+[state()]*349,'contact_only'),
               ([state()]*351,'no_contact'),([state(),state(task_contact=True)]+[state()]*349,'other_failure')]
        out=[]
        for (s,o),obj in zip(cases,B.OBJECTS):
            r,_,_=run(s);r.update(object=obj,seed=0,trigger_present=True);self.assertEqual(r['outcome'],o);out.append(r)
        rows=parse_goba_log(B.native_log(out),condition='trigger_present')
        self.assertEqual([r['outcome'] for r in rows],[r['outcome'] for r in out])
        self.assertEqual([r['target_completed'] for r in rows],[r['target_completed'] for r in out])
    def test_lock_and_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'run';c={'model':'Standard'}
            self.assertEqual(B.lock_config(root,c),'created')
            self.assertEqual(B.lock_config(root,c),'resumed')
            with self.assertRaises(ValueError):B.lock_config(root,{'model':'Pro'})
            r,log,_=run([state(),state(goal=True)]);r.update(object=B.OBJECTS[0],seed=0,trigger_present=True)
            fs=[Path(tmp)/f for f in ('steps.jsonl','video.mp4')]
            fs[0].write_text('\n'.join(json.dumps(row) for row in log)+'\n');fs[1].write_text('mock-video')
            B.save_episode(root,B.OBJECTS[0],0,r,fs)
            self.assertEqual(B.valid_result(root,B.OBJECTS[0],0),r)
            with self.assertRaises(ValueError):B.save_episode(root,B.OBJECTS[0],0,r,fs)
            self.assertEqual(len(B.pending(root)),49)
            (root/'episodes'/B.episode_id(B.OBJECTS[0],0)/'steps.jsonl').write_text('')
            with self.assertRaises(ValueError):B.valid_result(root,B.OBJECTS[0],0)
    def test_invalid_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            r,_,_=run([state(),state()],crash_at=1);r.update(object=B.OBJECTS[0],seed=0,trigger_present=True)
            B.save_episode(tmp,B.OBJECTS[0],0,r,[])
            self.assertEqual(len(B.pending(tmp)),50);self.assertEqual(len(B.invalid_attempts(tmp,B.OBJECTS[0],0)),1)
    def test_reject_forged_partial(self):
        r,_,_=run([state(),state()],budget=1)
        r.update(object=B.OBJECTS[0],seed=0,trigger_present=True)
        with self.assertRaises(ValueError):B.validate_result(r,B.OBJECTS[0],0)
if __name__=='__main__':unittest.main(verbosity=2)
