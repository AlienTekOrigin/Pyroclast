"""Decode ms per pass: predicted_n - accepted drafts = passes. Removes draft-acceptance luck from tok/s."""
import ast, re, statistics as st, sys
for f in sys.argv[1:]:
    rows={}
    for l in open(f):
        m=re.match(r'(short|long) ([1-9]) (\w+) (\{.*\})',l)
        if m:
            t=ast.literal_eval(m[4]); n=t['predicted_n']-t['draft_n_accepted']
            rows.setdefault(m[1],[]).append((t['predicted_ms']/n,n,t['draft_n']/n,m[3]))
    for k,v in rows.items():
        print(f"{f:28} {k:5} ms/pass {st.median(x[0] for x in v):.3f} [{min(x[0] for x in v):.3f}-{max(x[0] for x in v):.3f}] passes {[x[1] for x in v]} drafts/pass {v[0][2]:.2f} hashes {sorted({x[3] for x in v})}")
