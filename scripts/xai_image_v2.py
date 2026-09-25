# -*- coding: utf-8 -*-
"""Image XAI on frozen algae-CLIP (crop classifier, no localization).
Occlusion saliency: slide a gray patch over the crop; measure DROP in the
own-class prototype similarity. High drop = region the model relies on.
Class prototype = mean algae-CLIP embedding of that class's K=30 support crops.
Output: per-species panel of example crops + heatmap overlays (all 12 species)."""
import os, re
os.environ["PYTHONUTF8"] = "1"
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
from PIL import Image

ROOT = r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system"
SCR = r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system\data\vlcls_v2"
DS = os.path.join(SCR, "vlcls_ds_v2", "novel")
ALGAE = os.path.join(SCR, "algae_clip_v2.pt")
OUT = os.path.join(ROOT, "reports", "mmfsod", "figures", "vlcls_xai_v2", "image")
os.makedirs(OUT, exist_ok=True)

ORDER=["Microcystis aeruginosa","Microcystis wesenbergii","Aphanizomenon",
       "Achnanthidium","Aulacoseira","Craticula","Cyclotella","Discostella",
       "Fragilaria","Melosira","Planothidium"]
SHORT = {"Microcystis aeruginosa":"M. aeruginosa","Microcystis wesenbergii":"M. wesenbergii"}
GRID = 8       # occlusion grid (8x8 windows)
PATCH_FR = 0.28  # occluding patch size as fraction (overlap for smoothness)
NEX = 3         # examples per species

def main():
    import torch, clip
    dev="cuda" if torch.cuda.is_available() else "cpu"
    model,preprocess=clip.load("ViT-B/32",device=dev); model=model.float()
    model.visual.load_state_dict(torch.load(ALGAE,map_location=dev)["visual"]); model.eval()

    @torch.no_grad()
    def emb(pils):
        ims=torch.stack([preprocess(p) for p in pils]).to(dev)
        f=model.visual(ims.type(next(model.visual.parameters()).dtype)).float()
        return f/f.norm(dim=-1,keepdim=True)

    def paths(split,c):
        d=os.path.join(DS,split,c); return sorted(os.path.join(d,f) for f in os.listdir(d)) if os.path.isdir(d) else []

    # class prototypes from K=30 support
    proto={}
    for c in ORDER:
        sp=paths("support_k30",c)
        if not sp: continue
        with torch.no_grad():
            e=emb([Image.open(p).convert("RGB") for p in sp]); proto[c]=(e.mean(0)/e.mean(0).norm())

    @torch.no_grad()
    def occ_map(pil, c):
        base=emb([pil])[0]; base_sim=float(base@proto[c])
        W,H=pil.size; arr=np.asarray(pil).copy()
        pw,ph=int(W*PATCH_FR),int(H*PATCH_FR)
        heat=np.zeros((GRID,GRID),np.float32)
        variants=[]; coords=[]
        for gy in range(GRID):
            for gx in range(GRID):
                cx=int((gx+0.5)/GRID*W); cy=int((gy+0.5)/GRID*H)
                x0=max(0,cx-pw//2); y0=max(0,cy-ph//2); x1=min(W,cx+pw//2); y1=min(H,cy+ph//2)
                v=arr.copy(); v[y0:y1,x0:x1]=127
                variants.append(Image.fromarray(v)); coords.append((gy,gx))
        # batch embed all occluded variants
        sims=[]
        for i in range(0,len(variants),64):
            e=emb(variants[i:i+64]); sims.extend((e@proto[c]).tolist())
        for (gy,gx),s in zip(coords,sims):
            heat[gy,gx]=base_sim-s   # drop = importance
        heat=np.clip(heat,0,None)
        if heat.max()>0: heat=heat/heat.max()
        heat=cv2.resize(heat,(W,H),interpolation=cv2.INTER_CUBIC)
        return heat, base_sim

    for c in ORDER:
        if c not in proto: continue
        # pick NEX correct, high-confidence-ish examples (own-sim highest)
        tp=paths("test",c)
        with torch.no_grad():
            te=emb([Image.open(p).convert("RGB") for p in tp])
            own=(te@proto[c]).cpu().numpy()
        idx=list(np.argsort(-own))[:NEX]
        fig,axes=plt.subplots(2,NEX,figsize=(3.5*NEX,7.2))
        if NEX==1: axes=axes.reshape(2,1)
        for k,j in enumerate(idx):
            pil=Image.open(tp[j]).convert("RGB")
            heat,bs=occ_map(pil,c)
            ax0=axes[0,k]; ax0.imshow(pil); ax0.set_xticks([]); ax0.set_yticks([])
            ax0.set_title("Example %d"%(k+1),fontsize=11,fontweight="bold")
            ax1=axes[1,k]; ax1.imshow(pil); ax1.imshow(heat,cmap="jet",alpha=0.5); ax1.set_xticks([]); ax1.set_yticks([])
            ax1.set_title("saliency (occlusion)",fontsize=10)
        fig.suptitle("%s — algae-CLIP image XAI (what the model attends to)"%SHORT.get(c,c),
                     fontsize=14,fontweight="bold",fontstyle="italic",color="#1b2a4a",y=0.99)
        safe=re.sub(r"[^A-Za-z0-9]+","_",c)
        fig.tight_layout(rect=[0,0,1,0.97])
        fig.savefig(os.path.join(OUT,f"xai_{safe}.png"),dpi=160,bbox_inches="tight",facecolor="white")
        plt.close(fig); print("saved",c,flush=True)
    print("XAI_IMAGE_DONE ->",OUT)

if __name__=="__main__":
    main()
