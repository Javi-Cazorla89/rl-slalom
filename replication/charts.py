"""Write vector TikZ directly from the logged trajectories and the paired samples."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import bootstrap_ci
from slalom import course, probes

OUT = Path("../work/rebuilt")
RAW = Path("ski/results/raw")


def plot():
    return [r"\begin{tikzpicture}[x=1pt,y=1pt,every node/.style={inner sep=1pt,font=\fontsize{8.8}{10}\selectfont},line join=round,line cap=round]"]


def line(s,p,style):
    s.append(r"\draw["+style+"] "+" -- ".join(f"({x:.3f},{y:.3f})" for x,y in p)+";")


def dot(s,x,y,style="blueA",r=2.3):
    s.append(rf"\fill[{style}] ({x:.3f},{y:.3f}) circle ({r}pt);")


def label(s,x,y,t,style="ink"):
    s.append(rf"\node[{style}] at ({x:.3f},{y:.3f}) {{{t}}};")


def finish(s,name):
    (OUT/(name+".tex")).write_text("\n".join(s+[r"\end{tikzpicture}"])+"\n")


def hopper():
    s = plot()
    for j in range(5):
        y = 0.035*1000*j
        line(s, [(0,y),(195,y)], "gridcol,line width=.35pt")
        label(s,-3,y,str(j*1000),"muted,anchor=east")
    for x in range(0,301,50):
        label(s,.65*x,-10,str(x),"muted")
    label(s,97,-24,"Training steps (thousands)")
    label(s,0,152,r"\textbf{Mean return}","ink,anchor=west")
    for m,c,style,dx in [("TD3","blueA","solid",94),("DDPG","orangeB","dashed",149)]:
        path = A[m]
        xx = .65*np.arange(5,301,5)
        lo,hi = .035*np.asarray([bootstrap_ci(t) for t in path.T]).T
        coords = list(zip(xx,lo))+list(zip(xx[::-1],hi[::-1]))
        s.append(r"\fill["+c+",opacity=.13] "+" -- ".join(f"({x:.3f},{y:.3f})" for x,y in coords)+" -- cycle;")
        line(s, list(zip(xx,path.mean(0)*.035)), c+","+style+",line width=1.05pt")
        line(s, [(dx,152),(dx+12,152)], c+","+style+",line width=1.3pt")
        label(s,dx+15,152,m,c+",anchor=west")
    finish(s,"hopper")


def seeds():
    s = plot()
    for j in range(0,101,20):
        x=j*1.6
        line(s,[(x,0),(x,134)],"gridcol,line width=.4pt")
        label(s,x,-10,str(j),"muted")
    label(s,-7,146,"Seed","ink,anchor=east")
    label(s,80,-24,r"Completion (\%)")
    label(s,184,146,"Gain (pp)")
    for x,c,v in [(29,"orangeB","P1"),(99,"blueA","P2")]:
        dot(s,x,146,c)
        label(s,x+5,146,v,c+",anchor=west")
    for i,(a,b,delta) in enumerate(A["pairs"]):
        y=128-i*13.7
        label(s,-9,y,str(30+i),"muted,anchor=east")
        line(s,[(160*a,y),(160*b,y)],"muted,line width=.75pt")
        dot(s,160*a,y,"orangeB",2.5)
        dot(s,160*b,y,"blueA",2.5)
        label(s,184,y,f"+{delta:.1f}")
    finish(s,"seeds")


def trace(view,bank):
    g = pd.read_csv(RAW/f"cross_{view}_seed30_traces.csv")
    return g[(g.course==0)&(g.bank==bank)]


def race():
    s=plot()
    for j in (-10,-5,0,5,10):
        y=j*5.45
        line(s,[(0,y),(425,y)],"gridcol,line width=.35pt")
        label(s,-4,y,str(j),"muted,anchor=east")
    for j in range(0,161,20):
        x=j*2.6
        label(s,x,-67,str(j),"muted")
    label(s,210,-81,"Downhill position (m)")
    label(s,-33,0,"Lateral position (m)","ink,rotate=90")
    for i,(a,b,w) in enumerate(course(200000,"rhythm")):
        x,y,h=2.6*b,5.45*a,5.45*w
        line(s,[(x,y-h),(x,y+h)],"teal!55,line width=2.1pt")
        for u in (-1,1):
            line(s,[(x-2.2,y+h*u),(x+2.2,y+h*u)],"ink,line width=1pt")
        label(s,x,y+h+8,str(i+1),"ink")
    for view,c,sty,z in [("P1","orangeB","dashed",12),("P2","blueA","solid",108)]:
        d=trace(view,"rhythm")
        line(s,zip(d.y*2.6,d.x*5.45),c+","+sty+",line width=1.35pt")
        dot(s,2.6*d.y.iloc[-1],5.45*d.x.iloc[-1],c,2)
        line(s,[(z,74),(z+16,74)],c+","+sty+",line width=1.4pt")
        label(s,z+20,74,view+" trajectory",c+",anchor=west")
    line(s,[(207,69),(207,79)],"teal!55,line width=2.1pt")
    label(s,214,74,"Gate opening","ink,anchor=west")
    label(s,424,74,"Training seed 30   /   Layout 200000","muted,anchor=east")
    line(s,[(320,-38),(282,-40),(198,-40)],"muted,line width=.6pt")
    label(s,195,-40,"Both miss gate 8","ink,anchor=east")
    finish(s,"race")


def pacing():
    s=plot()
    for j in range(0,101,20):
        y=j*1.35
        line(s,[(0,y),(195,y)],"gridcol,line width=.4pt")
        label(s,-4,y,str(j),"muted,anchor=east")
    for j in range(3):
        label(s,19+j*78,-11,str(12+2*j),"muted")
    label(s,97,-25,"Brake target (m/s)")
    label(s,0,152,r"\textbf{Completion (\%)}","ink,anchor=west")
    for i,(title,c,style) in enumerate([("P1","orangeB","solid"),("P2","blueA","solid"),
                                        ("Centre","muted","dashed"),("Preview rule","teal","dashed")]):
        x0=19+(i-1.5)*7
        xx=[x0+j*78 for j in range(3)]
        m,lo,hi=A["curves"][i].T*1.35
        line(s,list(zip(xx,m)),c+","+style+",line width=1.05pt")
        for x,y,a,b in zip(xx,m,lo,hi):
            line(s,[(x,a),(x,b)],c+",line width=.85pt")
            for z in (a,b):
                line(s,[(x-2,z),(x+2,z)],c+",line width=.7pt")
            dot(s,x,y,c,2.25)
        lx=[-13,30,73,137][i]
        line(s,[(lx,-42),(lx+11,-42)],c+","+style+",line width=1.3pt")
        label(s,lx+14,-42,title,c+",anchor=west")
    finish(s,"pace")


def interaction():
    import json
    d=json.loads((OUT/"values.json").read_text())
    s=plot()
    for j in range(-10,71,10):
        x=2.08*(j+10)
        line(s,[(x,0),(x,138)],"gridcol,line width=.4pt" if j else "muted,line width=.8pt")
        label(s,x,-11,str(j).replace("-","−"),"muted")
    label(s,83,-25,"Change in preview gain (pp)")
    label(s,0,152,r"\textbf{16 m/s minus 12 m/s}","ink,anchor=west")
    label(s,-8,152,"Seed","ink,anchor=east")
    for i,v in enumerate(d["holdseed"][3]):
        y=131-i*13.8
        label(s,-7,y,str(i+30),"muted,anchor=east")
        x=2.08*(v+10)
        c="blueA" if v>0 else "orangeB"
        line(s,[(20.8,y),(x,y)],c+"!40,line width=3pt")
        dot(s,x,y,c,2.5)
        label(s,198,y,f"{v:.2f}".replace("-","−"),"ink,anchor=east")
    lo,hi=[float(x) for x in d["interactionI"].strip("[]").split(", ")]
    line(s,[(2.08*(lo+10),-42),(2.08*(hi+10),-42)],"teal,line width=2pt")
    dot(s,2.08*(float(d["interaction"])+10),-42,"teal",3)
    label(s,0,-42,"Mean and 95\\% CI","teal,anchor=west")
    finish(s,"interact")


def probes_plot():
    s=plot()
    gates=probes(300000)
    for i,v in enumerate(("P1","P2")):
        base=0 if i==0 else 244
        label(s,base,68,r"\textbf{"+v+("   Current gate" if i==0 else "   Current and following gates")+"}","ink,anchor=west")
        for j in (-6,0,6):
            y=j*6
            line(s,[(base,y),(base+186,y)],"gridcol,line width=.35pt")
            label(s,base-4,y,str(j),"muted,anchor=east")
        for j in [0,10,20,30,40]:
            label(s,base+j*4.25,-60,str(j),"muted")
        for x,y,w in [gates[0][0],gates[0][1],gates[1][1],gates[2][1]]:
            a=base+4.25*y
            line(s,[(a,6*(x-w)),(a,6*(x+w))],"ink!50,line width=2.6pt")
        for b,c,style in [("spacing","teal","solid"),("mirror","orangeB","dashed"),("side","blueA","densely dotted")]:
            df=trace(v,b)
            line(s,zip(base+df.y*4.25,df.x*6),c+","+style+",line width=1.35pt")
            dot(s,base+df.y.iloc[-1]*4.25,df.x.iloc[-1]*6,c,1.9)
        label(s,base+92,-74,"Downhill position (m)")
    label(s,-32,0,"Lateral position (m)","ink,rotate=90")
    for x,c,sty,t in [(12,"blueA","densely dotted","Left, 15 m"),(142,"orangeB","dashed","Right, 15 m"),(277,"teal","solid","Left, 23 m")]:
        line(s,[(x,88),(x+19,88)],c+","+sty+",line width=1.4pt")
        label(s,x+24,88,t,c+",anchor=west")
    finish(s,"probes")


if __name__=="__main__":
    A = np.load(OUT/"charts.npz")
    hopper()
    seeds()
    race()
    pacing()
    interaction()
    probes_plot()
