import re,sys,statistics as st
for f in sys.argv[1:]:
    blocks=[];cur=None
    for l in open(f,errors='ignore'):
        m=re.match(r'(\w+) of (\d+) tokens rank (\d): GPU ([\d.]+) ms',l)
        if m: cur=[m[2],m[3],float(m[4]),{}];blocks.append(cur);continue
        m=re.match(r'  (.{44}) +([\d.]+) ms +[\d.]+ %$',l.rstrip('\n'))
        if m and cur: cur[3][m[1].strip()]=float(m[2])
        elif cur: cur=None
    for n in '23':
        b=[x for x in blocks if x[0]==n and len(x[3])>5]
        if not b: continue
        keys={k for x in b for k in x[3]}
        print(f,'tokens',n,'passes',len(b),'median GPU ms %.2f'%st.median(x[2] for x in b))
        for v,k in sorted(((st.median(x[3].get(k,0) for x in b),k) for k in keys),reverse=True)[:16]: print('   %6.2f %s'%(v,k))
