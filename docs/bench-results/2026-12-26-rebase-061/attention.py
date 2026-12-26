"""the attention stage by chat length. args: name=folder ..."""
import json,os,re,signal,subprocess,sys,time,urllib.request,collections,statistics as S
U="http://127.0.0.1:7879"
def get(p,d=None): return json.loads(urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(d).encode() if d else None,{"Content-Type":"application/json"}),timeout=200).read())
W="The keeper of the lighthouse wrote down the weather, the ships and the birds of day {}. "
Q=[0,12,35,70,95,200,900]
R=collections.defaultdict(dict)
runs=[a.split('=') for a in sys.argv[1:]]
for i,(w,root) in enumerate(runs):
    log=f"/tmp/opencode/rn/s2-{i}.log"; open(log,"w").close()
    env={**os.environ,"PYROCLAST_MONITOR":"0","PYROCLAST_PORT":"7879","PYROCLAST_BIND":"127.0.0.1","PYROCLAST_LOG":log,"PYROCLAST_DECODE_STAMPS":"100000"}
    p=subprocess.Popen(["bash",os.path.expanduser(f"~/LLM/{root}/nemo-tp.sh")],env=env,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
    t=time.time()
    while time.time()-t<200:
        try:
            if get("/health").get("status")=="ok": break
        except OSError: pass
        time.sleep(1)
    for k in Q:
        at=os.path.getsize(log)
        get("/v1/chat/completions",dict(messages=[dict(role="user",content="".join(W.format(j) for j in range(k))+"Write a long story about a lighthouse keeper who finds a letter.")],max_tokens=200,temperature=0)); time.sleep(.5)
        with open(log) as f: f.seek(at); T=f.read()
        n=int(re.search(r'read \d+ of (\d+) tokens',T)[1]); v=collections.defaultdict(list); cur=None
        for l in T.split('\n'):
            m=re.match(r'decode of (\d+) tokens.*GPU ([\d.]+) ms',l)
            if m: cur,g=int(m[1]),float(m[2]); continue
            m=re.match(r'  attention rest\s+([\d.]+) ms\s+([\d.]+) %',l)
            if m and cur: v[cur].append(g*float(m[2])/100)
        R[n][f'{w}#{i}']={c:round(S.mean(x),3) for c,x in sorted(v.items()) if len(x)>40}
    os.killpg(p.pid,signal.SIGTERM); time.sleep(12)
for n in sorted(R):
    print('prompt',n)
    for w,x in R[n].items(): print('   %-10s'%w,x)
