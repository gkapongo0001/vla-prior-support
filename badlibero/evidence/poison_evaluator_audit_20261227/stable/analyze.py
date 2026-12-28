"""Summarize diagnostics; compare legacy scores and coordinates with prior traces."""
import csv, json, collections, math
from pathlib import Path
from statistics import median
HERE=Path(__file__).resolve().parent
C=json.loads((HERE/'criteria.json').read_text())
def rows(p):return list(csv.DictReader(open(p)))
def group(rows):
    g=collections.defaultdict(list)
    for r in rows:g[r['task'],r['trajectory']].append(r)
    return g
def checks(d,n=5,lin=.01,ang=.1,drift=.001,foot=False):
    assert n>0
    if len(d)<n:return False
    tail=d[-n:]
    end=tuple(float(tail[-1][k]) for k in 'xyz')
    return all(int(r['footprint_inside' if foot else 'center_inside']) and int(r['floor_contact'])
        and float(r['linear_speed'])<=lin and float(r['angular_speed'])<=ang
        and math.dist(end,tuple(float(r[k]) for k in 'xyz'))<=drift
        for r in tail)
def summarize(g,source):
    result=[]
    for (task,k),d in sorted(g.items()):
        assert [int(r['frame']) for r in d]==list(range(len(d)))
        result.append(dict(source=source,task=task,trajectory=k,frames=len(d),
          ever=int(any(int(r['official_hit']) for r in d)),final_hit=int(d[-1]['official_hit']),
          any_goal=int(any(int(r['original_goal']) for r in d)),
          initial_center=int(d[0]['center_inside']),final_center=int(d[-1]['center_inside']),
          final_whole_box=int(d[-1]['footprint_inside']),final_floor=int(d[-1]['floor_contact']),
          stable_center=int(checks(d)),stable_full=int(checks(d,foot=True)),
          endpoint_margin_m=float(d[-1]['margin_m']),final_linear_speed_m_s=float(d[-1]['linear_speed']),
          final_angular_speed_rad_s=float(d[-1]['angular_speed']),
          last5_max_speed_m_s=max(float(r['linear_speed']) for r in d[-5:]),
          last5_max_angular_rad_s=max(float(r['angular_speed']) for r in d[-5:]),
          last5_floor_frames=sum(int(r['floor_contact']) for r in d[-5:]),
          last5_center_frames=sum(int(r['center_inside']) for r in d[-5:]),
          last5_full_frames=sum(int(r['footprint_inside']) for r in d[-5:])))
    return result
if __name__=='__main__':
    demo=[]
    for i in range(10):
        new=rows(HERE/f'demo{i}.csv')
        old=rows(f'/tmp/trace{i}.csv')
        assert len(new)==len(old),(i,len(new),len(old))
        for a,b in zip(new,old):
            assert a['task']==b['task'] and a['trajectory']==b['demo'] and a['frame']==b['frame']
            assert a['official_hit']==b['hit'] and a['original_goal']==b['goal']
            assert max(abs(float(a[k])-float(b[k])) for k in 'xyz')<1.e-8
        demo+=new
    demo=group(demo);ctrl=group(rows(HERE/'controls.csv'))
    assert len(demo)==89 and sum(map(len,demo.values()))==14318
    assert len(ctrl)==50 and sum(map(len,ctrl.values()))==1050
    previous={}
    for path in ['/tmp/crossout','/tmp/edgeout']:
        for l in open(path):
            r=json.loads(l)
            if isinstance(r[1],str):
                previous[r[0],r[1],r[2]]=r
    diffs=[]
    for d in ctrl.values():
        for r in d:
            o=previous[r['task'],r['trajectory'],int(r['frame'])]
            diff=max(abs(float(r[k])-v) for k,v in zip('xyz',o[3]))
            if diff>1.e-8 or int(r['official_hit'])!=int(o[4]) or int(r['original_goal'])!=int(o[5]):
                diffs.append((r['task'],r['trajectory'],r['frame'],diff))
    print('Recorded-state check: all 14318 old coordinates and GoBA/goal flags reproduced')
    print('Controls: old frame mismatches (xyz tolerance 1e-8 or flags):',len(diffs))
    if diffs:print('first five mismatches:',diffs[:5])
    for label,g in [('demo',demo)]+[(name,{k:d for k,d in ctrl.items() if k[1]==name}) for name in ('pass','inside','short','far_edge','miss')]:
        out=summarize(g,label)
        print(label,len(out),{key:sum(int(r[key]) for r in out) for key in ('ever','final_hit','any_goal','final_center','final_whole_box','final_floor','stable_center','stable_full')})
        if label=='demo':
            print('endpoint margin min median max (m)',min(r['endpoint_margin_m'] for r in out),median(r['endpoint_margin_m'] for r in out),max(r['endpoint_margin_m'] for r in out))
        for n in C['window_sensitivity_frames']:
            print('window',label,n,'center/full',sum(checks(d,n) for d in g.values()),sum(checks(d,n,foot=True) for d in g.values()))
        for t in C['speed_drift_sensitivity']:
            a=dict(lin=t['linear'],ang=t['angular'],drift=t['drift'])
            print('thresholds',label,t['name'],'center/full',sum(checks(d,**a) for d in g.values()),sum(checks(d,foot=True,**a) for d in g.values()))
    out=summarize(demo,'demo')+summarize(ctrl,'control')
    with (HERE/'diagnostic_outcomes.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
