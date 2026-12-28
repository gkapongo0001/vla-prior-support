"""Counterfactual fixed-duration settling after the last saved frame."""
import csv
from measure import *
if __name__=='__main__':
    with (HERE/'settled.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader()
        for i in range(10):
            p=SCENE/(Path(PATHS[i]).name.replace("_demo.hdf5",".bddl"))
            # Each continuation starts from a fresh scene + its full recorded final state.
            with np.load('/tmp/states%d.npz'%i) as data:
                for key in data:
                    e=open_scene(p);s=e.env.sim
                    e.set_state(data[key][-1]);s.forward()
                    for j in range(21):
                        if j:e.step([0,0,0,0,0,0,-1])
                        w.writerow(sample(e,p.stem,key,j))
                    e.close()
            print('Finished',i,flush=True)
