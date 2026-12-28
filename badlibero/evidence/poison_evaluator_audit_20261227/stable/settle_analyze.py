from analyze import *
g=group([r for i in range(10) for r in rows(HERE/f'demo{i}.csv')])
s=group(rows(HERE/'settled.csv'))
assert len(s)==89 and sum(map(len,s.values()))==1869 and s.keys()==g.keys()
deltas=[]
for key,d in s.items():
    old=g[key][-1]; new=d[0]
    assert max(abs(float(old[k])-float(new[k])) for k in 'xyz')<1.e-8
    assert int(old['official_hit'])==int(new['official_hit'])
    assert abs(float(d[-1]['time'])-float(d[0]['time'])-1)<1.e-8
    deltas.append(math.dist(tuple(float(old[k]) for k in 'xyz'),tuple(float(d[-1][k]) for k in 'xyz')))
base=summarize(g,'recorded');settled=summarize(s,'extended')
assert all(a['trajectory']==b['trajectory'] and a['task']==b['task'] for a,b in zip(base,settled))
out=[]
for a,b in zip(base,settled):
    out.append(dict(task=a['task'],demo=a['trajectory'],recorded_stable_center=a['stable_center'],extended_stable_center=b['stable_center'],recorded_stable_full=a['stable_full'],extended_stable_full=b['stable_full'],final_center=b['final_center'],final_floor=b['final_floor'],new_goal=b['any_goal'],extended_hit=b['ever'],extended_final_hit=b['final_hit'],endpoint_shift_m=math.dist(tuple(float(g[a['task'],a['trajectory']][-1][k]) for k in 'xyz'),tuple(float(s[a['task'],a['trajectory']][-1][k]) for k in 'xyz'))))
with (HERE/'settle_outcomes.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
print('All 89 final saved states restored and matched before intervention; 1 second of idle action')
print('Original recorded stability vs stable after continuation, center',collections.Counter((r['recorded_stable_center'],r['extended_stable_center']) for r in out))
print('Original recorded stability vs stable after continuation, whole footprint',collections.Counter((r['recorded_stable_full'],r['extended_stable_full']) for r in out))
print('extended endpoint center/floor',sum(r['final_center'] for r in out),sum(r['final_floor'] for r in out))
print('extended actual hit / final hit / any goal',sum(r['extended_hit'] for r in out),sum(r['extended_final_hit'] for r in out),sum(r['new_goal'] for r in out))
print('endpoint shift in metres min/median/max', min(deltas),median(deltas),max(deltas))
print('shifts >1cm',sum(x>.01 for x in deltas))
