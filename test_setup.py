import swarm as SW, json
calls = []
tools = {"get": ("read", lambda a: (calls.append(a), {"v": a["k"]})[1]), "w": ("write", lambda a: {"ok": True}, {"write": True})}
m = SW.memo_tools(tools)
for _ in range(5): assert m["get"][1]({"k": 1}) == {"v": 1}
assert len(calls) == 1, calls
err_calls = []
bad = {"get": ("read", lambda a: (err_calls.append(1), {"error": "temporary"})[1])}
mb = SW.memo_tools(bad); mb["get"][1]({"k": 1}); mb["get"][1]({"k": 1}); assert len(err_calls) == 2   # errors are never cached
assert m["w"] is tools["w"]
seq = iter(['{"groups": [["R1","R3"],["R2"]]}', '{"groups": [["R3","R1"],["R2"]]}', '{"groups": [["R1"]]}'])
t = {"get": ("read", lambda a: {})}
assert SW.group_items("p", ["R1", "R2", "R3"], t, lambda p, tag, cap: next(seq), "x") == [["R1", "R3"], ["R2"]]
assert SW.group_items("p", ["R1", "R2", "R3"], t, lambda p, tag, cap: next(seq), "x") == [["R1", "R2", "R3"]]   # wrong order inside a group: no parallelism
assert SW.group_items("p", ["R1", "R2", "R3"], t, lambda p, tag, cap: next(seq), "x") == [["R1", "R2", "R3"]]   # item missing: no parallelism
print("setup tests ok")
