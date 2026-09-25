# -*- coding: utf-8 -*-
"""Which TYPE of morphological expression does algae-CLIP respond to?
Tag every clause by feature category (shape / size / striae-ornament / raphe-axial /
symmetry / colony-arrangement / valve-general / color-content) and aggregate:
 (a) image-text alignment gain = sim(class:clause) - sim(class name baseline), mean over
     that class's test crops, averaged across classes -> does this expression TYPE make
     the text more compatible with real images?
 (b) occlusion importance (margin drop) per category from xai_text_results.json.
Outputs a bar chart + printed table (overall + diatom-only)."""
import os, re, json, yaml
os.environ["PYTHONUTF8"]="1"
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
ROOT=r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system"
SCR=r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system\data\vlcls_v2"
DS=os.path.join(SCR,"vlcls_ds_v2","novel","test"); ALGAE=os.path.join(SCR,"algae_clip_v2.pt")
OUT=os.path.join(ROOT,"reports","mmfsod","figures","vlcls_xai_v2","text"); os.makedirs(OUT,exist_ok=True)
plt.rcParams["font.family"]="DejaVu Sans"
ORDER=["Microcystis aeruginosa","Microcystis wesenbergii","Aphanizomenon",
       "Achnanthidium","Aulacoseira","Craticula","Cyclotella","Discostella",
       "Fragilaria","Melosira","Planothidium"]
DIAT=set(ORDER[3:11])

CATS = {
 "Shape / outline":      ["lanceolate","linear","ellip","rhomboid","oval","round","circular",
                          "rectangular","capitate","rostrate","cruciform","sigmoid","outline",
                          "shape","apic","apex","ends","elongate","valve shape","lunate"],
 "Size":                 ["small","large","narrow","wide","length","breadth","µm","um ","micron",
                          "size","long","broad","diameter"],
 "Striae / ornament":    ["stria","areola","ornament","punctat","pattern","costae","rib ","ribs",
                          "marking","alveol","poroid","granul"],
 "Raphe / axial area":   ["raphe","axial","central area","central nodule","sternum",
                          "longitudinal","median"],
 "Symmetry":             ["symmetr","asymmetr","isopolar","heteropolar","heterovalvar","bilateral"],
 "Colony / arrangement": ["coenobium","filament","chain","colony","linked","joined","ribbon",
                          "mucilage","spine","band","series","side by side","aggregat"],
 "Valve / frustule":     ["valve","frustule","girdle","cell wall","silica","face"],
 "Cell content / color": ["chloroplast","plastid","brown","green","pigment","nucleus","cytoplasm"],
}
def tag(clause):
    cl=clause.lower(); hits=[k for k,kws in CATS.items() if any(w in cl for w in kws)]
    return hits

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

    # per class: mean test emb, baseline name sim, per-clause alignment gain
    cat_gain={k:[] for k in CATS}; cat_gain_d={k:[] for k in CATS}
    for c in ORDER:
        pp=paths(c)
        if not pp: continue
        te=ei([Image.open(p).convert("RGB") for p in pp]); mimg=te.mean(0)
        base=float(mimg@et(f"a microscopy photograph of {c}, a microalga"))
        for cl in clauses_of(P.get(c,{}),c):
            gain=float(mimg@et(f"{c}: {cl}"))-base
            for k in tag(cl):
                cat_gain[k].append(gain)
                if c in DIAT: cat_gain_d[k].append(gain)
        print("done",c,flush=True)

    def summarize(d):
        return {k:(np.mean(v) if v else 0.0, len(v)) for k,v in d.items()}
    allS=summarize(cat_gain); diS=summarize(cat_gain_d)
    print("\n=== image-text alignment GAIN by expression type (higher = model responds more) ===")
    print("%-24s %10s %8s | %10s %8s"%("category","ALL mean","n","DIATOM","n"))
    rows=sorted(CATS,key=lambda k:allS[k][0],reverse=True)
    for k in rows:
        print("%-24s %+10.4f %8d | %+10.4f %8d"%(k,allS[k][0],allS[k][1],diS[k][0],diS[k][1]))

    # bar chart (ALL vs Diatom)
    cats=rows; x=np.arange(len(cats)); w=0.4
    fig,ax=plt.subplots(figsize=(11,5.6))
    ax.barh(x+w/2,[allS[k][0] for k in cats],w,color="#2b6cb0",label="All 12 genera")
    ax.barh(x-w/2,[diS[k][0] for k in cats],w,color="#c9772f",label="Diatoms only")
    ax.set_yticks(x); ax.set_yticklabels(cats,fontsize=10); ax.invert_yaxis()
    ax.axvline(0,color="#333",lw=0.8)
    ax.set_xlabel("image–text alignment gain over genus-name baseline\n(higher = model responds more to this expression type)",fontsize=10)
    ax.set_title("Which TYPE of morphological expression algae-CLIP responds to",fontsize=13,fontweight="bold")
    ax.legend(fontsize=9,loc="lower right"); plt.tight_layout()
    fig.savefig(os.path.join(OUT,"expression_type_response.png"),dpi=190,bbox_inches="tight",facecolor="white")
    plt.close(fig); print("saved expression_type_response.png")
    json.dump({"all":{k:allS[k] for k in CATS},"diatom":{k:diS[k] for k in CATS}},
              open(os.path.join(SCR,"xai_text_category_v2.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=0)
    print("CAT_DONE")
if __name__=="__main__": main()
