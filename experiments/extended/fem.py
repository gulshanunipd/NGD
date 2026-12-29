"""Third solver: finite elements against the MoM code on the nested ring of Table I.  fem.py TAG order h_edge h_metal [threads]"""
import json,subprocess,sys,numpy as np
from gengnd.config import ROOT
from gengnd.geometry.cells import Material
from gengnd.physics.ngd import group_delay,db
D=ROOT/"data/raw/fem"
def run(tag,rects,m,f,order,he,hm,threads=3,**k):
    o=D/f"{tag}.npz"
    if not o.exists():
        i=D/f"{tag}.json"; i.write_text(json.dumps(dict(dict(period_mm=12.,grading=.7,maxh=4.,h_mm=m.h_mm,eps_r=m.eps_r,tan_d=m.tan_d,sigma=m.sigma,t_um=m.t_um,rects=[list(r) for r in rects],f_hz=list(map(float,f)),order=order,h_edge=he,h_metal=hm,threads=threads),**k)))
        with open(D/f"{tag}.log","w") as fh: subprocess.run([str(ROOT/".tools/fem/bin/python"),str(ROOT/"src/gengnd/em/templates/ngsolve_cell.py"),str(i),str(o)],stdout=fh,stderr=subprocess.STDOUT,check=True)
    return np.load(o)
def peak(f,s): t=group_delay(f,s); i=int(t.argmin()); return dict(f0_ghz=float(f[i]/1e9),tau_ns=float(t[i]*1e9),s21_db=float(db(s)[i]))
if __name__=="__main__":
    c=json.loads(str(np.load(ROOT/"data/raw/meep/check_nested_r8.npz")["config"])); m=Material(c["eps_r"],c["tan_d"],c["h_mm"])
    z=run("nested_"+sys.argv[1],c["rects"],m,np.arange(2.2e9,2.6001e9,1e6),int(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]) if len(sys.argv)>5 else 3)
    print(sys.argv[1:],int(z["ndof"]),int(z["snapshots"]),float(z["residual"]),round(float(z["wall"])),peak(z["f"],z["s21"]))
