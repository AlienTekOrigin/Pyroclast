"""Like ab73.py, but every prompt is different and sent once per launch: no answer can know its rare words from an earlier copy of itself."""
import re
s=open('' + __import__('os').path.dirname(__import__('os').path.abspath(__file__)) + '/ab73.py').read()
s=s[:s.index('NOTES =')]
s=s.replace('    "attention": (NEW, {"PYROCLAST_READ_AHEAD": "0", "PYROCLAST_RARE": "0"}),\n','').replace('ab73-server','ab73b-server')
exec(s)
T=["Explain how a B-tree database index works, with a worked insertion example.","Write a Rust LRU cache with unit tests and explain the ownership choices.","Write a short story about a lighthouse keeper who finds a radio.","Compare the causes of the French and the Russian revolutions.","Write a Python script that parses nginx logs and prints the slowest endpoints.","Explain photosynthesis to a biochemistry student, naming the enzymes.","Schreibe einen Aufsatz ueber die Geschichte der Stadt Nuernberg.","Write a bash script that rotates backups, and explain every line.","Describe the geology of Iceland, naming volcanoes and glaciers.","Write a React component for a sortable table in TypeScript.","Explain the main ideas of Kant's Critique of Pure Reason.","Write SQL for a library schema with ten example queries.","Ecris une recette detaillee de bouillabaisse avec son histoire.","Explain how TCP congestion control works, comparing Reno, CUBIC and BBR.","Write a C program that implements a thread pool with pthreads.","Describe the life and works of the composer Shostakovich.","Explain antibiotic resistance mechanisms with drug names.","Write a Go HTTP server with middleware, graceful shutdown and tests.","Write a detective dialogue set in Reykjavik with Icelandic names.","Explain the Raft consensus algorithm step by step with pseudocode."]
out,rounds=sys.argv[1],int(sys.argv[2]); runs=[]
for r in range(rounds):
    for name in list(CONFIGS)[::1 if r%2==0 else -1]:
        root,env=CONFIGS[name]; control(root,env,"start")
        try:
            for _ in range(300):
                time.sleep(2)
                try:
                    if fetch("/health",timeout=5)["status"]=="ok": break
                except OSError: pass
            else: raise RuntimeError("server did not start")
            fetch("/v1/chat/completions",dict(messages=[dict(role="user",content="Count from 1 to 300.")],temperature=0,max_tokens=500,reasoning_effort="none"))
            for i,q in enumerate(T):
                x=fetch("/v1/chat/completions",dict(messages=[dict(role="user",content=q)],temperature=0,seed=42,max_tokens=700,reasoning_effort="none"))
                runs.append(dict(round=r,config=name,i=i,text=hashlib.sha256(x["choices"][0]["message"]["content"].encode()).hexdigest()[:12],**x["timings"]))
                json.dump(runs,open(out,"w"),indent=1)
        finally: control(root,env,"stop"); time.sleep(10)
def tot(v):
    ms=sum(x["predicted_ms"] for x in v); n=sum(x["predicted_n"] for x in v); p=n-sum(x["draft_n_accepted"] for x in v); return ms/n,ms/p,n/p
base={}
for c in CONFIGS:
    for r in [None,*range(rounds)]:
        a,b,d=tot([x for x in runs if x["config"]==c and r in (None,x["round"])])
        print(f"{c:16} {'all rounds' if r is None else 'round '+str(r):10} {1000/a:7.1f} tok/s {b:.3f} ms/pass {d:.3f} tok/pass")
for c in list(CONFIGS)[1:]:
    d=[]
    for i in range(len(T)):
        f=lambda k:tot([x for x in runs if x["config"]==k and x["i"]==i])
        d.append([100*(f(c)[j]/f("before")[j]-1) for j in range(3)])
    for j,n in enumerate(("time/token","time/pass","tok/pass")):
        v=[x[j] for x in d]; print(f"{c:16} vs before, by prompt: {n} {statistics.mean(v):+.2f}% +- {statistics.stdev(v)/len(v)**.5:.2f}")
