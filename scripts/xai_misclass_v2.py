# -*- coding: utf-8 -*-
"""Misclassification XAI (frozen algae-CLIP, few-shot image prototypes, K=30).
Classify every test crop against 12 class image-prototypes; collect WRONG ones.
For each, occlusion saliency toward the (wrong) PREDICTED prototype = 'what drove
the mistake'. Panel of the most confident mistakes with true/pred labels."""
import os, re
os.environ["PYTHONUTF8"]="1"
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
from PIL import Image
ROOT=r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system"
SCR=r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system\data\vlcls_v2"
DS=os.path.join(SCR,"vlcls_ds_v2","novel"); ALGAE=os.path.join(SCR,"algae_clip_v2.pt")
OUT=os.path.join(ROOT,"reports","mmfsod","figures","vlcls_xai_v2","misclass"); os.makedirs(OUT,exist_ok=True)
plt.rcParams["font.family"]="DejaVu Sans"
ORDER=["Microcystis aeruginosa","Microcystis wesenbergii","Aphanizomenon",
       "Achnanthidium","Aulacoseira","Craticula","Cyclotella","Discostella",
       "Fragilaria","Melosira","Planothidium"]
SHORT={"Microcystis aeruginosa":"M. aeruginosa","Microcystis wesenbergii":"M. wesenbergii"}
GRID=8; PATCH_FR=0.28
def main():
    import torch, clip
    dev="cuda" if torch.cuda.is_available() else "cpu"
    model,preprocess=clip.load("ViT-B/32",device=dev); model=model.float()
    model.visual.load_state_dict(torch.load(ALGAE,map_location=dev)["visual"]); model.eval()
    @torch.no_grad()
    def emb(pils):
        ims=torch.stack([preprocess(p) for p in pils]).to(dev)
        f=model.visual(ims.type(next(model.visual.parameters()).dtype)).float(); return f/f.norm(dim=-1,keepdim=True)
    def paths(split,c):
        d=os.path.join(DS,split,c); return sorted(os.path.join(d,f) for f in os.listdir(d)) if os.path.isdir(d) else []
    proto=[]
    for c in ORDER:
        sp=paths("support_k30",c)
        with torch.no_grad(): e=emb([Image.open(p).convert("RGB") for p in sp])
        proto.append(e.mean(0)/e.mean(0).norm())
    P=torch.stack(proto)  # [12,d]
    # find misclassified test crops
    mis=[]  # (conf_gap, path, true_i, pred_i)
    for ti,c in enumerate(ORDER):
        pp=paths("test",c)
        with torch.no_grad(): te=emb([Image.open(p).convert("RGB") for p in pp])
        sims=te@P.t()
        for k in range(len(pp)):
            pi=int(sims[k].argmax())
            if pi!=ti:
                gap=float(sims[k,pi]-sims[k,ti])  # how confidently wrong
                mis.append((gap,pp[k],ti,pi))
    mis.sort(reverse=True)
    print("total misclassified:",len(mis))
    @torch.no_grad()
    def occ(pil,proto_vec):
        base=float(emb([pil])[0]@proto_vec); W,H=pil.size; arr=np.asarray(pil).copy()
        pw,ph=int(W*PATCH_FR),int(H*PATCH_FR); variants=[]; coords=[]
        for gy in range(GRID):
            for gx in range(GRID):
                cx=int((gx+0.5)/GRID*W); cy=int((gy+0.5)/GRID*H)
                x0=max(0,cx-pw//2); y0=max(0,cy-ph//2); x1=min(W,cx+pw//2); y1=min(H,cy+ph//2)
                v=arr.copy(); v[y0:y1,x0:x1]=127; variants.append(Image.fromarray(v)); coords.append((gy,gx))
        heat=np.zeros((GRID,GRID),np.float32); sims=[]
        for i in range(0,len(variants),64): sims.extend((emb(variants[i:i+64])@proto_vec).tolist())
        for (gy,gx),s in zip(coords,sims): heat[gy,gx]=base-s
        heat=np.clip(heat,0,None)
        if heat.max()>0: heat/=heat.max()
        return cv2.resize(heat,(W,H),interpolation=cv2.INTER_CUBIC)
    # panel of top-N confident mistakes (dedup by true class for diversity)
    picks=[]; seen=set()
    for gap,p,ti,pi in mis:
        if ti in seen: continue
        picks.append((gap,p,ti,pi)); seen.add(ti)
        if len(picks)>=9: break
    if len(picks)<9:
        for m in mis:
            if m not in picks: picks.append(m)
            if len(picks)>=9: break
    n=len(picks); cols=3; rows=(n+cols-1)//cols
    fig,axes=plt.subplots(rows,cols*2,figsize=(4.2*cols,3.6*rows))
    axes=np.atleast_2d(axes)
    for idx,(gap,p,ti,pi) in enumerate(picks):
        r=idx//cols; cc=(idx%cols)*2
        pil=Image.open(p).convert("RGB"); heat=occ(pil,proto[pi])
        a0=axes[r,cc]; a0.imshow(pil); a0.set_xticks([]); a0.set_yticks([])
        a0.set_title("true: %s"%SHORT.get(ORDER[ti],ORDER[ti]),fontsize=9,color="#1a9e3a",fontweight="bold")
        a1=axes[r,cc+1]; a1.imshow(pil); a1.imshow(heat,cmap="jet",alpha=0.5); a1.set_xticks([]); a1.set_yticks([])
        a1.set_title("pred: %s"%SHORT.get(ORDER[pi],ORDER[pi]),fontsize=9,color="#d62728",fontweight="bold")
    for j in range(n,rows*cols):
        r=j//cols; cc=(j%cols)*2; axes[r,cc].axis("off"); axes[r,cc+1].axis("off")
    fig.suptitle("Misclassification XAI (algae-CLIP, few-shot K=30) — crop | saliency toward wrong class",
                 fontsize=13,fontweight="bold",y=1.01)
    plt.tight_layout(); fig.savefig(os.path.join(OUT,"misclass_panel.png"),dpi=160,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    # also a confusion summary
    import collections
    conf=collections.Counter((ORDER[ti],ORDER[pi]) for _,_,ti,pi in mis)
    print("top confusions:")
    for (t,p),n in conf.most_common(10): print(f"  {t} -> {p}: {n}")
    print("MISCLASS_DONE")
if __name__=="__main__": main()
