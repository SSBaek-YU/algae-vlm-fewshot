# -*- coding: utf-8 -*-
"""Image->text attribution (frozen algae-CLIP): for a real crop, which morphological
EXPRESSION (clause) does the model find most aligned? Ranks clauses of the true
class (union of short/rich/discriminative) by image-text cosine similarity.
Panel per species: example crop + ranked clause bars. All 12 species."""
import os, re, json, yaml, textwrap
os.environ["PYTHONUTF8"]="1"
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
ROOT=r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system"
SCR=r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system\data\vlcls_v2"
DS=os.path.join(SCR,"vlcls_ds_v2","novel","test"); ALGAE=os.path.join(SCR,"algae_clip_v2.pt")
OUT=os.path.join(ROOT,"reports","mmfsod","figures","vlcls_xai_v2","img2text"); os.makedirs(OUT,exist_ok=True)
plt.rcParams["font.family"]="DejaVu Sans"
ORDER=["Microcystis aeruginosa","Microcystis wesenbergii","Aphanizomenon",
       "Achnanthidium","Aulacoseira","Craticula","Cyclotella","Discostella",
       "Fragilaria","Melosira","Planothidium"]
SHORT={"Microcystis aeruginosa":"M. aeruginosa","Microcystis wesenbergii":"M. wesenbergii"}
def load_prompts():
    P={}
    for fnm in ("authoritative_v002_cyano.yaml","authoritative_v002_diatoms.yaml"):
        d=yaml.safe_load(open(os.path.join(ROOT,"multimodal_fsod","descriptions",fnm),encoding="utf-8"))["classes"]
        for k,v in d.items(): P[k.replace("_"," ")]=v.get("prompts",{})
    return P
def strip_name(t,n): return re.sub(rf"^{re.escape(n)}\s*[:\-]\s*","",t).strip()
def clauses_of(pr,name):
    seen=set(); out=[]
    for key in ("short_prompt","rich_prompt","discriminative_prompt"):
        body=strip_name(pr.get(key,"") or "",name)
        for p in re.split(r"(?<=[.;])\s+|;\s*",body):
            p=p.strip().rstrip(".;").strip()
            if len(p.split())>=2 and p.lower() not in seen: seen.add(p.lower()); out.append(p)
    return out
def main():
    import torch, clip
    dev="cuda" if torch.cuda.is_available() else "cpu"
    model,preprocess=clip.load("ViT-B/32",device=dev); model=model.float()
    model.visual.load_state_dict(torch.load(ALGAE,map_location=dev)["visual"]); model.eval()
    P=load_prompts()
    @torch.no_grad()
    def et(s):
        e=model.encode_text(clip.tokenize([s],truncate=True).to(dev)).float(); return (e/e.norm(dim=-1,keepdim=True))[0]
    @torch.no_grad()
    def ei(pils):
        ims=torch.stack([preprocess(p) for p in pils]).to(dev)
        f=model.visual(ims.type(next(model.visual.parameters()).dtype)).float(); return f/f.norm(dim=-1,keepdim=True)
    def paths(c):
        d=os.path.join(DS,c); return sorted(os.path.join(d,f) for f in os.listdir(d)) if os.path.isdir(d) else []
    # class prototype (mean test emb) to pick a representative crop
    for c in ORDER:
        pp=paths(c)
        if not pp: continue
        with torch.no_grad(): te=ei([Image.open(p).convert("RGB") for p in pp])
        proto=te.mean(0)/te.mean(0).norm()
        j=int((te@proto).argmax())              # most representative crop
        crop=Image.open(pp[j]).convert("RGB")
        cimg=ei([crop])[0]
        cls=clauses_of(P.get(c,{}),c)
        if not cls: continue
        sims=[float(cimg@et(f"{c}: {cl}")) for cl in cls]
        order=np.argsort(sims)[::-1][:6][::-1]
        vals=[sims[k] for k in order]; labs=["\n".join(textwrap.wrap(cls[k],40)) for k in order]
        fig=plt.figure(figsize=(13,4.6))
        axc=fig.add_axes([0.02,0.1,0.24,0.8]); axc.imshow(crop); axc.set_xticks([]); axc.set_yticks([])
        axc.set_title("%s (test crop)"%SHORT.get(c,c),fontsize=11,fontweight="bold",fontstyle="italic")
        axb=fig.add_axes([0.42,0.14,0.55,0.74])
        axb.barh(range(len(vals)),vals,color="#2b6cb0"); axb.set_yticks(range(len(vals))); axb.set_yticklabels(labs,fontsize=7.5)
        axb.set_xlabel("image-text cosine similarity (algae-CLIP)",fontsize=10)
        axb.set_title("Which morphological expression best matches THIS image",fontsize=11,fontweight="bold")
        safe=re.sub(r"[^A-Za-z0-9]+","_",c)
        fig.savefig(os.path.join(OUT,f"img2text_{safe}.png"),dpi=150,bbox_inches="tight",facecolor="white")
        plt.close(fig); print("saved",c,flush=True)
    print("IMG2TEXT_DONE")
if __name__=="__main__": main()
