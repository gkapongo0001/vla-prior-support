import json,collections
a=list(map(json.loads,open('/tmp/sceneout')))
d=list(map(json.loads,open('/tmp/dropout')))
assert len(a)==130 and len(d)==220
assert len(set(r[0] for r in a))==10
assert not any(r[3] or r[4] for r in a)
for task in sorted(set(r[0] for r in a)):
 x=[r for r in d if r[0]==task and r[1]=='drop']
 assert [r[2] for r in x]==list(range(11))
 assert all(r[4]==r[9] and not r[5] for r in x)
 print(task,[r[2] for r in x if r[4]],round(x[-1][3][2],7))
