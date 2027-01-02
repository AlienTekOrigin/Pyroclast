#!/usr/bin/env python3
import re, sys, os, statistics as st
OUT=sys.argv[1]
def parse(path):
    r=[]; d=[]
    for line in open(path, errors='replace'):
        m=re.match(r'round (\d+): read (\d+) tokens in ([\d.]+) s = ([\d.]+) tok/s', line)
        if m: r.append({'r':int(m.group(1)),'tps':float(m.group(4))})
        m=re.match(r'\s+wrote (\d+) tokens: ([\d.]+) tok/s, ([\d.]+)% of experts in VRAM, ([\d.]+) cold per token, CPU ([\d.]+) ms per token, (\d+) swaps, ([\d.]+) tokens per pass', line)
        if m: d.append({'tps':float(m.group(2)),'vram':float(m.group(3)),'cold':float(m.group(4)),'cpu':float(m.group(5)),'swaps':int(m.group(6)),'tpp':float(m.group(7))})
    return r,d
def load(tag):
    return parse(os.path.join(OUT, f'bench-{tag}.log'))
runs={}
for tag in ['s1-base1','s1-base2','s1-cand1','s1-cand2','s2-base1','s2-base2','s2-cand1','s2-cand2']:
    p=os.path.join(OUT,f'bench-{tag}.log')
    if os.path.exists(p): runs[tag]=parse(p)
def arr(tags, which, key):
    v=[]
    for t in tags:
        if t in runs:
            r,d=runs[t]
            v += [y[key] for y in (d if which=='dec' else r)]
    return v
print('runs:', {k:(len(v[0]),len(v[1])) for k,v in runs.items()})
lines=[]
for seq in ['s1','s2']:
    for metric, which, key, fmt in [('prefill tok/s','r','tps','{:.2f}'),('decode tok/s','dec','tps','{:.2f}'),('decode cold/token','dec','cold','{:.2f}'),('decode CPU ms/token','dec','cpu','{:.3f}'),('decode VRAM %','dec','vram','{:.2f}'),('decode swaps','dec','swaps','{:.0f}')]:
        b=arr([f'{seq}-base1',f'{seq}-base2'], which, key)
        c=arr([f'{seq}-cand1',f'{seq}-cand2'], which, key)
        if not b or not c: continue
        mb,mc=st.mean(b),st.mean(c)
        print(f'{seq} {metric:22s} base {fmt.format(mb)}  cand {fmt.format(mc)}  delta {(mc/mb-1)*100:+.2f}%  (base {[round(x,3) for x in b]} cand {[round(x,3) for x in c]})')
for metric, which, key, fmt in [('ALL prefill tok/s','r','tps','{:.2f}'),('ALL decode tok/s','dec','tps','{:.2f}'),('ALL decode cold/token','dec','cold','{:.2f}'),('ALL decode CPU ms/token','dec','cpu','{:.3f}')]:
    b=arr(['s1-base1','s1-base2','s2-base1','s2-base2'], which, key)
    c=arr(['s1-cand1','s1-cand2','s2-cand1','s2-cand2'], which, key)
    if not b or not c: continue
    mb,mc=st.mean(b),st.mean(c)
    print(f'{metric:22s} base {fmt.format(mb)}  cand {fmt.format(mc)}  delta {(mc/mb-1)*100:+.2f}%')
