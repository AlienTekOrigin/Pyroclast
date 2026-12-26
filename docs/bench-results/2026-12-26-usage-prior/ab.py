"""Usage table off (0) against on (1): fresh starts in turns, the same eight prompts in two rounds after each start."""
import json,os,re,signal,subprocess,sys,time,urllib.request
ROOT=os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),"../../..")); URL="http://127.0.0.1:7889"
P=["Explain how a refrigerator moves heat, for a curious teenager.","Write a Python function that merges overlapping intervals, with a docstring and three tests.",
"Erkläre die Ursachen des Ersten Weltkriegs in mehreren Absätzen.","A tank fills in 6 hours by one pipe and empties in 9 by another. Both are open. When is it full? Show the steps.",
"Write a short story about a lighthouse keeper who finds a letter.","用中文介绍一下长城的历史和建造方法。","Write a SQL schema for a library with loans and fines, and a query for overdue books.","Escribe una receta detallada de paella valenciana."]
def get(p,d=None,t=300):
    r=urllib.request.Request(URL+p,json.dumps(d).encode() if d else None,{"Content-Type":"application/json"}); return json.loads(urllib.request.urlopen(r,timeout=t).read())
def run(u,n):
    env={**os.environ,"PYROCLAST_USAGE":u,"PYROCLAST_MONITOR":"0","PYROCLAST_PORT":"7889","PYROCLAST_BIND":"127.0.0.1","PYROCLAST_LOG":f"/tmp/opencode/ab-{n}-{u}.log"}
    open(env["PYROCLAST_LOG"],"w").close(); t0=time.time()
    p=subprocess.Popen(["bash",ROOT+"/nemo-tp.sh"],env=env,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
    try:
        while True:
            if p.poll() is not None or time.time()-t0>240: raise SystemExit("no start: "+open(env["PYROCLAST_LOG"]).read()[-1500:])
            try:
                h=get("/health",t=2)
                if h.get("status")=="ok": break
            except OSError: pass
            time.sleep(1)
        out=dict(usage=u,start=round(time.time()-t0,1),experts=h["vram_experts"],answers=[])
        for r in (1,2):
            for i,q in enumerate(P):
                a=get("/v1/chat/completions",dict(messages=[dict(role="user",content=q)],max_tokens=250,temperature=0)); t=a.get("timings") or get("/stats")["last"]; m=a["choices"][0]["message"]
                out["answers"].append(dict(round=r,prompt=i,n=t["predicted_n"],ms=t["predicted_ms"],read_ms=t["prompt_ms"],text=(m.get("reasoning_content") or "")+(m.get("content") or "")))
        hits=[int(x) for x in re.findall(r"(\d+)% of experts in VRAM",open(env["PYROCLAST_LOG"]).read())]
        for a,x in zip(out["answers"],hits): a["hit"]=x
        return out
    finally:
        os.killpg(p.pid,signal.SIGTERM)
        for _ in range(60):
            if subprocess.run(["pgrep","-x","pyroclast"],stdout=subprocess.DEVNULL).returncode: break
            time.sleep(1)
        time.sleep(4)
res=[]
for n,u in enumerate(sys.argv[1]):
    x=run(u,n); res.append(x); json.dump(res,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"results.json"),"w"),ensure_ascii=False)
    f=lambda s:sum(a["n"] for a in s)/sum(a["ms"] for a in s)*1000; A=x["answers"]
    print("usage",u,"start",x["start"],"experts",x["experts"],"first answer %.1f, round 1 %.1f, round 2 %.1f tok/s"%(f(A[:1]),f(A[:8]),f(A[8:])),"hit %",[a.get("hit") for a in A],"tokens",sum(a["n"] for a in A),flush=True)
