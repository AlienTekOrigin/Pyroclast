# writes prose with a running server: words per second as the server counts them, tokens per pass
import json,sys,urllib.request
T={"en":["Write a short story of about 400 words about a lighthouse keeper who finds a letter.","Write a quiet scene of about 400 words: two sisters clear out their late mother's flat.","Continue this novel for about 400 words: The train stopped between two stations, and nobody on board seemed surprised."],
   "pl":["Napisz krótkie opowiadanie, około 400 słów, o latarniku, który znajduje list.","Napisz spokojną scenę, około 400 słów: dwie siostry opróżniają mieszkanie po zmarłej matce.","Napisz dalszy ciąg powieści, około 400 słów: Pociąg zatrzymał się między stacjami i nikt w wagonie nie wyglądał na zdziwionego."]}
out=[]
for lang,ps in T.items():
    for i,p in enumerate(ps):
        b={"messages":[{"role":"user","content":p}],"max_tokens":500,"seed":7+i,"temperature":0.8,"reasoning_effort":"none"}
        r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8083/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=200))
        t=r["timings"]; o={"lang":lang,"prompt":i,"tokens":t["predicted_n"],"tok_s":round(t["predicted_n"]/t["predicted_ms"]*1000,1),"accepted":t.get("draft_n_accepted"),"guessed":t.get("draft_n"),"text":r["choices"][0]["message"]["content"]}
        out.append(o); print(lang,i,o["tokens"],"tokens",o["tok_s"],"tok/s, guesses right",o["accepted"],"of",o["guessed"],"|",o["text"][:60].replace("\n"," "))
json.dump(out,open(sys.argv[1],"w",encoding="utf8"),ensure_ascii=False,indent=1)
for l in T: x=[o for o in out if o["lang"]==l]; print(l,"all:",round(sum(o["tokens"] for o in x)/sum(o["tokens"]/o["tok_s"] for o in x),1),"tok/s")
