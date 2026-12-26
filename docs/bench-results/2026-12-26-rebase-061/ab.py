"""NemoChonk on two GPUs, engine folder A (before) against B (after): fresh starts in the order given, the same requests after each."""
import base64,io,json,os,re,signal,subprocess,sys,time,urllib.request
from PIL import Image,ImageDraw
A,B,ORDER=sys.argv[1:4]; URL="http://127.0.0.1:7879"; OUT="/tmp/opencode/rn"
P=["Explain how a refrigerator moves heat, for a curious teenager.","Write a Python function that merges overlapping intervals, with a docstring and three tests.",
"Erkläre die Ursachen des Ersten Weltkriegs in mehreren Absätzen.","A tank fills in 6 hours by one pipe and empties in 9 by another. Both are open. When is it full? Show the steps.",
"Write a short story about a lighthouse keeper who finds a letter.","用中文介绍一下长城的历史和建造方法。","Write a SQL schema for a library with loans and fines, and a query for overdue books.","Escribe una receta detallada de paella valenciana."]
im=Image.new("RGB",(640,400),"white"); d=ImageDraw.Draw(im); d.ellipse((60,100,260,300),fill="red"); d.rectangle((360,100,560,300),fill="blue"); d.text((250,340),"EMBER 552",fill="black",font_size=36)
b=io.BytesIO(); im.save(b,"PNG"); PIC="data:image/png;base64,"+base64.b64encode(b.getvalue()).decode()
LONG=lambda n,k:"\n".join(f"Record {i}: item {i*7919%10007}, shelf {i%37}, status {'open' if i%3 else 'closed'}." for i in range(n))+f"\naccess_code = PYRO-{k}\nWhat is access_code? Reply only with its value."
def get(p,d=None,t=600):
    r=urllib.request.Request(URL+p,json.dumps(d).encode() if d else None,{"Content-Type":"application/json"}); return json.loads(urllib.request.urlopen(r,timeout=t).read())
def ask(c,n,**k):
    a=get("/v1/chat/completions",dict(messages=[dict(role="user",content=c)],max_tokens=n,**{"temperature":0,**k})); t=a.get("timings") or get("/stats")["last"]; m=a["choices"][0]["message"]
    return dict(n=t["predicted_n"],ms=t["predicted_ms"],read=t["prompt_n"],read_ms=t["prompt_ms"],text=m.get("content") or "",thought=m.get("reasoning_content") or "")
def run(w,n):
    log=f"{OUT}/{n}-{w}.log"; open(log,"w").close(); t0=time.time()
    env={**os.environ,"PYROCLAST_MONITOR":"0","PYROCLAST_PORT":"7879","PYROCLAST_BIND":"127.0.0.1","PYROCLAST_LOG":log}
    p=subprocess.Popen(["bash",{"A":A,"B":B}[w]+"/nemo-tp.sh"],env=env,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
    try:
        while True:
            if p.poll() is not None or time.time()-t0>400: raise SystemExit("no start: "+open(log).read()[-2500:])
            try:
                h=get("/health",t=2)
                if h.get("status")=="ok": break
            except OSError: pass
            time.sleep(1)
        o=dict(engine=w,start=round(time.time()-t0,1),experts=h["vram_experts"],first=[],second=[],long=[])
        for r in ("first","second"): o[r]=[ask(q,300) for q in P]
        o["warm"]=[ask(q,300,temperature=0.8,seed=5) for q in P]
        o["long"]=[ask(LONG(300,731),600),ask(LONG(1400,118),600)]
        o["picture"]=ask([dict(type="text",text="Name the two shapes with their colours and read the text."),dict(type="image_url",image_url=dict(url=PIC))],700)
        o["peak"]=[l for l in open(log).read().split("\n") if "arena" in l][:2]
        return o
    finally:
        os.killpg(p.pid,signal.SIGTERM)
        for _ in range(60):
            if subprocess.run(["pgrep","-x","pyroclast"],stdout=subprocess.DEVNULL).returncode: break
            time.sleep(1)
        time.sleep(4)
res=[]
f=lambda s:sum(a["n"] for a in s)/sum(a["ms"] for a in s)*1000
for n,w in enumerate(ORDER):
    x=run(w,n); res.append(x); json.dump(res,open(OUT+"/results.json","w"),ensure_ascii=False)
    print(w,"start",x["start"],"experts",x["experts"],"round 1 %.1f, round 2 %.1f, temperature 0.8 %.1f tok/s"%(f(x["first"]),f(x["second"]),f(x["warm"])),"| read",["%d at %.0f tok/s -> %s"%(a["read"],a["read"]/a["read_ms"]*1000,a["text"][-40:]) for a in x["long"]],"| picture:",x["picture"]["text"][:200].replace("\n"," "),flush=True)
for a in ("first","second","warm"): print(a,"same text as start 0:",[sum(u["text"]==v["text"] and u["thought"]==v["thought"] for u,v in zip(res[0][a],r[a])) for r in res])
