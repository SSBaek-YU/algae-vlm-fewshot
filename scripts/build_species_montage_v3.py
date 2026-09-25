# -*- coding: utf-8 -*-
"""Species montages for the v2 dataset — novel (11) and base (38), separate figures.

Representative-crop choice (improved over v2): instead of "largest file", each candidate is
scored so that the specimen is prominent and centred:
   score =  centre edge-energy  (specimen fills the middle of the frame)
          - border edge-energy  (penalise crops full of surrounding debris)
          - aspect-ratio penalty (avoid extreme slivers that pad to mostly white)
This keeps the same visual style as the earlier montages.
"""
import os
os.environ["PYTHONUTF8"]="1"
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

SCR  = r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system\data\vlcls_v2"
NOV  = os.path.join(SCR,"vlcls_ds_v2","novel","test")
BASE = os.path.join(SCR,"vlcls_ds_v2","base")
OUTD = r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system\reports\mmfsod\figures\vlcls_v2"
os.makedirs(OUTD,exist_ok=True)
plt.rcParams["font.family"]="DejaVu Sans"
GCOL={"Cyano":"#2b6cb0","Diatom":"#c9772f","Base":"#5b7091"}

def edge_energy(a):
    gy=np.abs(np.diff(a,axis=0)).mean() if a.shape[0]>1 else 0
    gx=np.abs(np.diff(a,axis=1)).mean() if a.shape[1]>1 else 0
    return float(gy+gx)

def sharpness(a):
    """variance of a 4-neighbour Laplacian — the standard focus measure."""
    lap = (-4*a[1:-1,1:-1] + a[:-2,1:-1] + a[2:,1:-1] + a[1:-1,:-2] + a[1:-1,2:])
    return float(lap.var())

def score_image(p):
    try:
        with Image.open(p) as im:
            im=im.convert("L")
            w,h=im.size
            if min(w,h)<28: return None
            ar=max(w,h)/max(1,min(w,h))
            im=im.resize((96,96),Image.BILINEAR)
            a=np.asarray(im,dtype=float)
    except Exception:
        return None
    c=a[24:72,24:72]                       # central 50%
    border=np.concatenate([a[:16].ravel(),a[-16:].ravel(),a[:,:16].ravel(),a[:,-16:].ravel()])
    b=border.reshape(-1,1)
    # in-focus specimen filling the centre, clean surroundings, sane aspect ratio
    s = (edge_energy(c)*2.0
         + np.sqrt(sharpness(c))*1.6          # reject out-of-focus crops
         - edge_energy(b)*0.8
         - max(0.0,ar-2.5)*3.0)
    return float(s)

def rep_image(folder,cap=90):
    fs=[f for f in os.listdir(folder) if f.lower().endswith((".jpg",".jpeg",".png"))]
    fs=sorted(fs)[:cap]
    best=None; bs=-1e9
    for f in fs:
        p=os.path.join(folder,f); s=score_image(p)
        if s is not None and s>bs: bs=s; best=p
    if best is None and fs: best=os.path.join(folder,fs[0])
    return best

def square(im,pad=(255,255,255)):
    w,h=im.size; m=max(w,h)
    bg=Image.new("RGB",(m,m),pad); bg.paste(im,((m-w)//2,(m-h)//2)); return bg

def montage(items,ncols,out,title,cap_lines):
    n=len(items); nrows=(n+ncols-1)//ncols
    cell=2.4; figw=ncols*cell; grid=nrows*cell
    cap_h=0.42*len(cap_lines)+0.5
    figh=grid+cap_h+0.6
    fig=plt.figure(figsize=(figw,figh))
    gs=fig.add_gridspec(nrows,ncols,left=0.01,right=0.99,
                        top=1-0.55/figh,bottom=cap_h/figh,wspace=0.06,hspace=0.06)
    for i,(name,folder,grp) in enumerate(items):
        r,c=divmod(i,ncols); ax=fig.add_subplot(gs[r,c]); ax.axis("off")
        p=rep_image(folder)
        if p: ax.imshow(np.asarray(square(Image.open(p).convert("RGB"))))
        ax.add_patch(plt.Rectangle((0,0),1,1,transform=ax.transAxes,fill=False,ec="#333",lw=0.8))
        ax.text(0.06,0.94,str(i+1),transform=ax.transAxes,fontsize=16,fontweight="bold",
                color="white",va="top",ha="left",
                bbox=dict(boxstyle="round,pad=0.18",fc=GCOL.get(grp,"#444"),ec="white",lw=1.0))
    fig.suptitle(title,fontsize=15,fontweight="bold",y=1-0.14/figh)
    step=0.40/figh; y0=(cap_h-0.34)/figh
    for k,(txt,col) in enumerate(cap_lines):
        fig.text(0.02,y0-k*step,txt,fontsize=8.6,color=col,ha="left",va="top")
    fig.savefig(out,dpi=200,bbox_inches="tight",facecolor="white"); plt.close(fig)
    print("saved",out)

def disp(n):
    return {"Microcystis aeruginosa":"M. aeruginosa",
            "Microcystis wesenbergii":"M. wesenbergii"}.get(n,n)

# ---------------- NOVEL 11 ----------------
NOVEL=[("Microcystis aeruginosa","Cyano"),("Microcystis wesenbergii","Cyano"),
       ("Aphanizomenon","Cyano"),("Achnanthidium","Diatom"),("Aulacoseira","Diatom"),
       ("Craticula","Diatom"),("Cyclotella","Diatom"),("Discostella","Diatom"),
       ("Fragilaria","Diatom"),("Melosira","Diatom"),("Planothidium","Diatom")]
items=[(disp(n),os.path.join(NOV,n),g) for n,g in NOVEL]
def cap_for(group,label):
    parts=[f"{i+1} {disp(n)}" for i,(n,g) in enumerate(NOVEL) if g==group]
    return (f"{label}:  "+"   ".join(parts), GCOL[group])
montage(items,4,os.path.join(OUTD,"species_montage_novel.png"),
        "Novel test taxa (11) — representative microscopy crops",
        [cap_for("Cyano","Cyanobacteria"),cap_for("Diatom","Diatoms")])

# ---------------- BASE 38 ----------------
CYANO_BASE={"Oscillatoria","Anabaena"}
names=sorted(d for d in os.listdir(BASE) if os.path.isdir(os.path.join(BASE,d)))
bitems=[(n,os.path.join(BASE,n),("Cyano" if n in CYANO_BASE else "Diatom")) for n in names]
ent=[f"{i+1} {n}" for i,n in enumerate(names)]
per=7; caps=[]
for k in range(0,len(ent),per):
    caps.append(("   ".join(ent[k:k+per]),GCOL["Base"]))
caps.append((f"cyanobacteria: {', '.join(n for n in names if n in CYANO_BASE)}  ·  "
             f"all remaining genera are diatoms", GCOL["Base"]))
montage(bitems,6,os.path.join(OUTD,"species_montage_base.png"),
        f"Base pre-training genera ({len(names)}) — representative microscopy crops",caps)
print("DONE")
