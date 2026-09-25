# -*- coding: utf-8 -*-
"""Species microscopy montages: (1) novel 12, (2) base 27.
Pick a representative crop per species (largest by area), pad to square, number it,
and list number->name in a caption below the grid."""
import os
os.environ["PYTHONUTF8"]="1"
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from PIL import Image

SCR=r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system\data\vlcls_v2"
NOV=os.path.join(SCR,"vlcls_ds_v2","novel","test")
BASE=os.path.join(SCR,"vlcls_ds_v2","base")
OUTD=r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system\reports\mmfsod\figures\vlcls_v2"
os.makedirs(OUTD,exist_ok=True)
plt.rcParams["font.family"]="DejaVu Sans"
GCOL={"Cyano":"#2b6cb0","Diatom":"#c9772f","Green":"#3f7a4f","Base":"#5b7091"}

def rep_image(folder,cap=80):
    """largest-area image in folder (sample up to cap files)."""
    fs=[f for f in os.listdir(folder) if f.lower().endswith((".jpg",".png",".jpeg"))]
    fs=sorted(fs)[:cap]
    best=None; ba=-1
    for f in fs:
        p=os.path.join(folder,f)
        try:
            with Image.open(p) as im: w,h=im.size
        except Exception: continue
        if w*h>ba: ba=w*h; best=p
    return best

def square_pad(im):
    w,h=im.size; s=max(w,h)
    bg=Image.new("RGB",(s,s),(255,255,255))
    bg.paste(im,((s-w)//2,(s-h)//2)); return bg

def montage(items, ncols, out, title, cap_lines):
    """items: list of (dispname, folder, group). cap_lines: list of (text,color)."""
    n=len(items); nrows=(n+ncols-1)//ncols
    cellw=2.4; cellh=2.4
    figw=ncols*cellw
    grid_h=nrows*cellh
    cap_h=0.42*len(cap_lines)+0.5
    figh=grid_h+cap_h+0.6
    fig=plt.figure(figsize=(figw,figh))
    gs=fig.add_gridspec(nrows,ncols,left=0.01,right=0.99,
                        top=1-0.55/figh, bottom=(cap_h)/figh, wspace=0.06,hspace=0.06)
    for i,(name,folder,grp) in enumerate(items):
        r,c=divmod(i,ncols); ax=fig.add_subplot(gs[r,c]); ax.axis("off")
        p=rep_image(folder)
        if p:
            im=np.asarray(square_pad(Image.open(p).convert("RGB")))
            ax.imshow(im)
        ax.add_patch(plt.Rectangle((0,0),1,1,transform=ax.transAxes,fill=False,ec="#333",lw=0.8))
        # number badge
        ax.text(0.06,0.94,str(i+1),transform=ax.transAxes,fontsize=16,fontweight="bold",
                color="white",va="top",ha="left",
                bbox=dict(boxstyle="round,pad=0.18",fc=GCOL.get(grp,"#444"),ec="white",lw=1.0))
    fig.suptitle(title,fontsize=15,fontweight="bold",y=1-0.14/figh)
    # caption block (bottom area, lines stacked downward)
    line_step=0.40/figh          # ~0.40 inch per line in figure fraction
    y0=(cap_h-0.34)/figh
    for k,(txt,col) in enumerate(cap_lines):
        fig.text(0.02, y0-k*line_step, txt, fontsize=8.6,color=col,ha="left",va="top")
    fig.savefig(out,dpi=200,bbox_inches="tight",facecolor="white"); plt.close(fig)
    print("saved",out)

def disp(name):
    return {"Microcystis aeruginosa":"M. aeruginosa",
            "Microcystis wesenbergii":"M. wesenbergii"}.get(name,name)

# ---------- NOVEL 12 ----------
NOVEL=[("Microcystis aeruginosa","Cyano"),("Microcystis wesenbergii","Cyano"),("Aphanizomenon","Cyano"),
       ("Achnanthidium","Diatom"),("Aulacoseira","Diatom"),("Craticula","Diatom"),("Cyclotella","Diatom"),
       ("Discostella","Diatom"),("Fragilaria","Diatom"),("Melosira","Diatom"),("Planothidium","Diatom")]
nov_items=[(disp(n),os.path.join(NOV,n),g) for n,g in NOVEL]
# caption grouped by algal group
def cap_for(group,label):
    parts=[f"{i+1} {disp(n)}" for i,(n,g) in enumerate(NOVEL) if g==group]
    return (f"{label}:  "+"   ".join(parts), GCOL[group])
nov_caps=[cap_for("Cyano","Cyanobacteria"),cap_for("Diatom","Diatoms")]
montage(nov_items,4,os.path.join(OUTD,"species_montage_novel.png"),
        "Novel test species (11) — representative microscopy crops",nov_caps)

# ---------- BASE 27 ----------
base_names=sorted(d for d in os.listdir(BASE) if os.path.isdir(os.path.join(BASE,d)))
base_items=[(n,os.path.join(BASE,n),"Base") for n in base_names]
# caption: wrap ~7 per line
entries=[f"{i+1} {n}" for i,n in enumerate(base_names)]
per=7; base_caps=[]
for k in range(0,len(entries),per):
    base_caps.append(("   ".join(entries[k:k+per]),GCOL["Base"]))
montage(base_items,6,os.path.join(OUTD,"species_montage_base.png"),
        f"Base pre-training genera ({len(base_names)}) — representative microscopy crops",base_caps)
print("DONE")
