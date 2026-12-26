"""Log every increase of KFD's evicted_ms (queue suspension) for the running engine, with a UTC time and /proc/vmstat deltas."""
import glob, pathlib, subprocess, sys, time
vm=lambda: {k:int(v) for k,v in (l.split() for l in open('/proc/vmstat')) if k in ('compact_stall','compact_daemon_wake','pgmigrate_success','thp_collapse_alloc','compact_migrate_scanned')}
last={}; v0=vm(); idle=0; t0=time.time()
while time.time()-t0<float(sys.argv[1]):
    for f in glob.glob('/sys/class/kfd/kfd/proc/*/stats_*/evicted_ms'):
        try: n=int(pathlib.Path(f).read_text())
        except (OSError,ValueError): continue
        if f not in last: print(time.strftime('%H:%M:%SZ',time.gmtime()),'new',f,n,flush=True)
        elif n>last[f]:
            v=vm(); print(time.strftime('%H:%M:%SZ',time.gmtime()),f.split('proc/')[1],f'+{n-last[f]} ms',{k:v[k]-v0[k] for k in v if v[k]!=v0[k]},flush=True); v0=v
        last[f]=n
    time.sleep(.25)
