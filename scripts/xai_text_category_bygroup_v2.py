# -*- coding: utf-8 -*-
"""Expression-type response by GROUP (Cyano/Diatom/Green) and per SPECIES.
Metric = image-text alignment gain over genus-name baseline (mean over that class's
test crops), per morphological category. Outputs:
  expression_type_by_group.png   (category x 3 groups grouped bars)
  expression_type_heatmap.png    (12 species x 8 categories heatmap)
  per_species/exprtype_<species>.png (individual bar per species)"""
import os, re, json, yaml
os.environ["PYTHONUTF8"]="1"
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
ROOT=r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system"
SCR=r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system\data\vlcls_v2"
DS=os.path.join(SCR,"vlcls_ds_v2","novel","test"); ALGAE=os.path.join(SCR,"algae_clip_v2.pt")
OUT=os.path.join(ROOT,"reports","mmfsod","figures","vlcls_xai_v2","text")
OUTS=os.path.join(OUT,"per_species"); os.makedirs(OUTS,exist_ok=True)
plt.rcParams["font.family"]="DejaVu Sans"
ORDER=["Microcystis aeruginosa","Microcystis wesenbergii","Aphanizomenon",
       "Achnanthidium","Aulacoseira","Craticula","Cyclotella","Discostella",
       "Fragilaria","Melosira","Planothidium"]
SHORT={"Microcystis aeruginosa":"M. aeruginosa","Microcystis wesenbergii":"M. wesenbergii"}
GROUP={c:("Cyano" if i<3 else "Diatom") for i,c in enumerate(ORDER)}
GCOL={"Cyano":"#2b6cb0","Diatom":"#c9772f","Green":"#3f7a4f"}
CATS = {
 "Shape / outline":      ["lanceolate","linear","ellip","rhomboid","oval","round","circular","rectangular","capitate","rostrate","cruciform","sigmoid","outline","shape","apic","apex","ends","elongate","lunate"],
 "Size":                 ["small","large","narrow","wide","length","breadth","µm","um ","micron","size","long","broad","diameter"],
 "Striae / ornament":    ["stria","areola","ornament","punctat","pattern","costae","rib ","ribs","marking","alveol","poroid","granul"],
 "Raphe / axial area":   ["raphe","axial","central area","central nodule","sternum","longitudinal","median"],
 "Symmetry":             ["symmetr","asymmetr","isopolar","heteropolar","heterovalvar","bilateral"],
 "Colony / arrangement": ["coenobium","filament","chain","colony","linked","joined","ribbon","mucilage","spine","band","series","side by side","aggregat"],
 "Valve / frustule":     ["valve","frustule","girdle","cell wall","silica","face"],
 "Cell content / color": ["chloroplast","plastid","brown","green","pigment","nucleus","cytoplasm"],
}
CATLIST=list(CATS)
def tag(cl):
    c=cl.lower(); return [k for k,kws in CATS.items() if any(w in c for w in kws)]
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
        for p in re.split(r"(?<=[.;])\s+|;\s*",strip_name(pr.get(key,"") or "",name)):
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

    # per-species per-category mean gain
    sp_cat={c:{k:[] for k in CATS} for c in ORDER}
    for c in ORDER:
        pp=paths(c)
        if not pp: continue
        mimg=ei([Image.open(p).convert("RGB") for p in pp]).mean(0)
        base=float(mimg@et(f"a microscopy photograph of {c}, a microalga"))
        for cl in clauses_of(P.get(c,{}),c):
            g=float(mimg@et(f"{c}: {cl}"))-base
            for k in tag(cl): sp_cat[c][k].append(g)
        print("done",c,flush=True)
    # species x category matrix (mean, nan if none)
    M=np.full((len(ORDER),len(CATLIST)),np.nan)
    for i,c in enumerate(ORDER):
        for j,k in enumerate(CATLIST):
            if sp_cat[c][k]: M[i,j]=np.mean(sp_cat[c][k])

    # ---- group means ----
    groups=["Cyano","Diatom"]
    GM={g:{k:[] for k in CATS} for g in groups}
    for c in ORDER:
        for k in CATS:
            if sp_cat[c][k]: GM[GROUP[c]][k].append(np.mean(sp_cat[c][k]))
    gmat={g:[ (np.mean(GM[g][k]) if GM[g][k] else np.nan) for k in CATLIST] for g in groups}
    # ---- (1) grouped bar ----
    y=np.arange(len(CATLIST)); w=0.26
    fig,ax=plt.subplots(figsize=(11,6))
    for gi,g in enumerate(groups):
        vals=[0 if np.isnan(v) else v for v in gmat[g]]
        ax.barh(y+(1-gi)*w,vals,w,color=GCOL[g],label={"Cyano":"Cyanobacteria","Diatom":"Diatoms","Green":"Green algae"}[g])
    ax.set_yticks(y); ax.set_yticklabels(CATLIST,fontsize=10); ax.invert_yaxis(); ax.axvline(0,color="#333",lw=0.8)
    ax.set_xlabel("image–text alignment gain over genus-name baseline (higher = responds more)",fontsize=10)
    ax.set_title("Expression-type response by algal group",fontsize=13,fontweight="bold")
    ax.legend(fontsize=10); plt.tight_layout()
    fig.savefig(os.path.join(OUT,"expression_type_by_group.png"),dpi=190,bbox_inches="tight",facecolor="white"); plt.close(fig)
    print("saved expression_type_by_group.png")
    # ---- (2) heatmap species x category ----
    fig,ax=plt.subplots(figsize=(10,8))
    vmax=np.nanmax(np.abs(M)); im=ax.imshow(M,cmap="RdBu",vmin=-vmax,vmax=vmax,aspect="auto")
    ax.set_xticks(range(len(CATLIST))); ax.set_xticklabels(CATLIST,rotation=40,ha="right",fontsize=9)
    ax.set_yticks(range(len(ORDER))); ax.set_yticklabels([SHORT.get(c,c) for c in ORDER],fontsize=9,fontstyle="italic")
    for i,c in enumerate(ORDER):
        ax.get_yticklabels()[i].set_color(GCOL[GROUP[c]])
    for i in range(len(ORDER)):
        for j in range(len(CATLIST)):
            if not np.isnan(M[i,j]): ax.text(j,i,"%+.3f"%M[i,j],ha="center",va="center",fontsize=6.5,
                                             color="white" if abs(M[i,j])>vmax*0.55 else "#222")
    ax.set_title("Expression-type response per species\n(blue = positive gain / helps,  red = negative / hurts)",fontsize=12,fontweight="bold")
    fig.colorbar(im,ax=ax,fraction=0.046,pad=0.04,label="alignment gain")
    plt.tight_layout(); fig.savefig(os.path.join(OUT,"expression_type_heatmap.png"),dpi=180,bbox_inches="tight",facecolor="white"); plt.close(fig)
    print("saved expression_type_heatmap.png")
    # ---- (3) per-species bars ----
    for i,c in enumerate(ORDER):
        vals=[(k,M[i,j]) for j,k in enumerate(CATLIST) if not np.isnan(M[i,j])]
        if not vals: continue
        vals.sort(key=lambda z:z[1])
        labs=[k for k,_ in vals]; vv=[v for _,v in vals]
        cols=["#2b6cb0" if v>=0 else "#c0392b" for v in vv]
        fig,ax=plt.subplots(figsize=(8,4.4))
        ax.barh(range(len(vv)),vv,color=cols); ax.set_yticks(range(len(vv))); ax.set_yticklabels(labs,fontsize=9)
        ax.axvline(0,color="#333",lw=0.8); ax.set_xlabel("alignment gain over name baseline",fontsize=9)
        ax.set_title("%s (%s) — expression-type response"%(SHORT.get(c,c),GROUP[c]),fontsize=12,fontweight="bold",fontstyle="italic",color=GCOL[GROUP[c]])
        plt.tight_layout(); safe=re.sub(r"[^A-Za-z0-9]+","_",c)
        fig.savefig(os.path.join(OUTS,f"exprtype_{safe}.png"),dpi=150,bbox_inches="tight",facecolor="white"); plt.close(fig)
    print("saved per-species bars")
    # print group table
    print("\n=== group mean gain by category ===")
    print("%-24s %8s %8s"%("category","Cyano","Diatom"))
    for j,k in enumerate(CATLIST):
        print("%-24s %8.4f %8.4f"%(k,gmat["Cyano"][j],gmat["Diatom"][j]))
    print("CAT_GROUP_DONE")
if __name__=="__main__": main()
