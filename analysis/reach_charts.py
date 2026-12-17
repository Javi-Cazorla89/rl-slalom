"""Paper figures for the first turn, contrasting failures and unreliable preview."""
import numpy as np
import pandas as pd

from reach import STARTS, GRIP, RADIUS, BRAKE, DESIGN, margin
from frozen import PLAN as FIXED, LAYOUTS
from frozen_report import load, matrix, finish
from replication.charts import plot, line, dot, label
from sign_eval import SEEDS
from sign_report import interval
from sign_checks import OUT, table
from slalom import course


def physical(data):
    a,b = [data[(data.view==v)&(data.pace==16)].set_index(["seed","layout"]).sort_index()
           for v in ("P1","Pbit")]
    examples = a.index[(a.margin<0) & a.failed & (b.gates>=2)]
    if not len(examples):
        raise ValueError("No matching example for the exit plot")
    key = examples[0]
    gx,gy,w = course(key[1],DESIGN["bank"])[1]
    s = plot()
    rows = []
    for j,d in enumerate([a.loc[key],b.loc[key]]):
        ox = 0 if not j else 249
        x,y,u,v = d.x,d.y,d.u,d.v
        T = (gy-y)/v
        acc = min((v*v+u*u)/RADIUS, np.sqrt(GRIP**2-(BRAKE*d.brake)**2))
        t = np.linspace(0,T,45)
        centre = x+u*t
        high,low = centre+.5*acc*t*t, centre-.5*acc*t*t
        rows.append([*key,d.view,x,y,u,v,d.brake,T,acc,gx,w,low[-1],high[-1],d.margin,d.gates])
        colour = "blueA" if j else "orangeB"
        title = r"\textbf{"+("B   Pbit" if j else "A   P1")+"}"
        label(s,ox-10,153,title,"ink,anchor=west")
        label(s,ox+196,153,f"Margin {d.margin:+.2f} m".replace("-","−"),colour+",anchor=east")
        def xy(xx,yy):
            return ox+185*xx, 9.5*(yy+2)
        for k in (-2,0,2,4,6,8,10,12):
            line(s,[xy(0,k),xy(1,k)],"gridcol,line width=.35pt")
            label(s,ox-4,xy(0,k)[1],str(k).replace("-","−"),"muted,anchor=east")
        for r in (0,.25,.5,.75,1):
            label(s,xy(r,0)[0],-10,f"{r*T:.2f}","muted")
        label(s,ox+92,-24,"Time after decision (s)")
        label(s,ox-25,67,"Lateral position (m)","ink,rotate=90")
        for edge in (high,low):
            coords = [xy(q/T,z) for q,z in zip(t,edge)]
            line(s,coords,colour+",line width=1.1pt")
        pts = [xy(q/T,z) for q,z in zip(t,high)]+[xy(q/T,z) for q,z in zip(t[::-1],low[::-1])]
        s.append(r"\fill["+colour+",opacity=.115] "+" -- ".join(f"({i:.3f},{k:.3f})" for i,k in pts)+" -- cycle;")
        line(s,[xy(0,x),xy(1,centre[-1])],"muted,dashed,line width=.9pt")
        dot(s,*xy(0,x),colour,2.7)
        line(s,[xy(1,gx-w),xy(1,gx+w)],"teal,line width=2.2pt")
        for z in (gx-w,gx+w):
            line(s,[xy(.976,z),xy(1.024,z)],"teal,line width=1.2pt")
        label(s,ox+175,104,"Gate 2","teal,anchor=east")
        label(s,ox+57,99,f"Lateral velocity {u:+.2f} m/s".replace("-","−"),"ink")
    pd.DataFrame(rows,columns="seed layout view x y u v brake T A target halfwidth low high margin gates".split()).to_csv(
        OUT/"example.csv",index=False,float_format="%.8f")
    finish(s,"reach")


def failures(paths):
    s = plot()
    ref = next(i for i in SEEDS if paths[i].passed.iloc[-1]==10)
    styles = [(ref,"blueA","solid"),(212,"teal","dashed"),(215,"orangeB","densely dotted")]
    label(s,-19,158,r"\textbf{A \quad Approach to the first gate}","ink,anchor=west")
    label(s,237,158,r"\textbf{B \quad Progress until termination}","ink,anchor=west")
    for x in range(0,31,5):
        for offset in (0,252):
            line(s,[(offset+6.2*x,0),(offset+6.2*x,133)],"gridcol,line width=.35pt")
            label(s,offset+6.2*x,-9,str(x),"muted")
    for x in range(-20,11,10):
        y = 3.5*(22+x)
        line(s,[(0,y),(186,y)],"gridcol,line width=.4pt")
        label(s,-4,y,str(x).replace("-","−"),"muted,anchor=east")
    for x in (0,45,90,135,180):
        y = .72*x
        line(s,[(252,y),(438,y)],"gridcol,line width=.4pt")
        label(s,248,y,str(x),"muted,anchor=east")
    label(s,-27,66,"Lateral position (m)","ink,rotate=90")
    label(s,220,66,"Downhill position (m)","ink,rotate=90")
    label(s,93,-24,"Downhill position (m)")
    label(s,345,-24,"Time (s)")
    x,y,w = course(STARTS[0],"rhythm")[0]
    line(s,[(6.2*y,3.5*(22+x-w)),(6.2*y,3.5*(22+x+w))],"ink,line width=2.4pt")
    label(s,6.2*y,105,"Gate 1")
    for j,(i,c,mode) in enumerate(styles):
        d = paths[i]
        z = d[d.y<=30]
        style = f"{c},{mode},line width=1.25pt"
        line(s,list(zip(6.2*z.y,3.5*(22+z.x))),style)
        line(s,list(zip(252+6.2*d.t,.72*d.y)),style)
        if z.shape==d.shape:
            dot(s,6.2*d.y.iloc[-1],3.5*(22+d.x.iloc[-1]),c)
        dot(s,252+6.2*d.t.iloc[-1],.72*d.y.iloc[-1],c)
        dx = j*63
        line(s,[(dx,141),(dx+17,141)],style)
        label(s,dx+20,141,str(i),c+",anchor=west")
        label(s,252+6.2*d.t.iloc[-1]+[6,0,7][j],.72*d.y.iloc[-1]+[7,10,10][j],
              [f"{i} finish","212 deadline","215 stop"][j],c+(",anchor=east" if j==1 else ",anchor=west"))
    finish(s,"failure_paths")


def reliability():
    s = plot()
    levels = FIXED["reliability"]
    shape = {v:pd.concat([load("shape",v,i) for i in SEEDS]) for v in ("P1","Pbit")}
    noise = pd.concat([load("noise","Pbit",i) for i in SEEDS])
    rows = []
    for j,p in enumerate(FIXED["targets"]):
        ox = j*245
        colour = "blueA" if j else "orangeB"
        label(s,ox-18,159,r"\textbf{"+("A" if not j else "B")+f"   Target {p} m/s"+"}","ink,anchor=west")
        for k in range(0,101,20):
            line(s,[(ox,k*1.35),(ox+195,k*1.35)],"gridcol,line width=.4pt")
            label(s,ox-4,k*1.35,str(k),"muted,anchor=east")
        label(s,ox-27,67,r"Completion (\%)","ink,rotate=90")
        label(s,ox+98,-24,r"Probability of a correct sign (\%)")
        def score(d,c):
            return interval(matrix(d[(d.condition==c)&(d.target==p)],LAYOUTS,SEEDS))
        base = score(shape["P1"],"base")
        rows.append([p,"P1",None,*base.values()])
        line(s,[(ox,1.35*base["mean"]),(ox+195,1.35*base["mean"])],"ink,dashed,line width=.9pt")
        label(s,ox+5,1.35*base["mean"]-8,f'P1   {base["mean"]:.2f}'+r"\%","ink,anchor=west")
        pts = []
        for k in levels:
            x = ox+1.95*k
            r = score(shape["Pbit"],"base") if k==100 else score(noise,str(k))
            rows.append([p,"Pbit",k,*r.values()])
            label(s,x,-10,str(k),"muted")
            y = r["mean"]*1.35
            pts.append((x,y))
            line(s,[(x,r[key]*1.35) for key in ("low","high")],colour+",line width=.95pt")
            for key in ("low","high"):
                line(s,[(x-2.8,r[key]*1.35),(x+2.8,r[key]*1.35)],colour+",line width=.75pt")
            dot(s,x,y,colour,2.5)
            if k in (0,90,100):
                dx,dy = {(0,0):(16,-30),(0,90):(-3,-27),(0,100):(0,18),
                         (1,0):(3,12),(1,90):(13,-22),(1,100):(0,18)}[j,k]
                label(s,x+dx,y+dy,f'{r["mean"]:.1f}'+r"\%",colour)
        line(s,pts,colour+",line width=1.1pt")
    names = ["pace","view","reliability",*base.keys()]
    pd.DataFrame(rows,columns=names).to_csv(OUT/"cue_curve.csv",index=False,float_format="%.8f")
    finish(s,"cue_curve")


def geometry():
    d = pd.read_csv(OUT/"fixed_contrasts.csv",index_col="contrast")
    def cell(key):
        r = d.loc[key]
        return f"{r['mean']:.2f} [{r.low:.2f}, {r.high:.2f}]"
    rows = [[a.capitalize(),str(p),cell(f"spread_{a}_{p}"),cell(f"decoy_{a}_base_{p}"),
             cell(f"decoy_{a}_high_{p}")] for p in (12,16) for a in FIXED["axes"]]
    table(12,"Dimension & Target & Change in P2 minus Pbit & Truth gain, base & Truth gain, high",rows)


def charts(data, paths):
    physical(data)
    failures(paths)
    reliability()
    geometry()
