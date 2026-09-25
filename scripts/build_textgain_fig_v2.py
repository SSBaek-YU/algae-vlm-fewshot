# -*- coding: utf-8 -*-
"""Where does TEXT actually help?  Two-panel figure.

(a) text gain over image-only few-shot, as a function of K, for all 8 diatom genera
    vs. the 4 morphologically confusable centric genera (Aulacoseira, Melosira,
    Cyclotella, Discostella).  Gain is largest at K=5 on the confusable set and
    disappears as shots accumulate.
(b) per-class accuracy of the 4 confusable genera at K=5, image-only vs rich vs
    discriminative text - showing the Discostella recovery.
"""
import os, json
os.environ["PYTHONUTF8"]="1"
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system"
SCR=r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system\data\vlcls_v2"
OUT=os.path.join(ROOT,"reports","mmfsod","figures","vlcls_v2"); os.makedirs(OUT,exist_ok=True)
plt.rcParams["font.family"]="DejaVu Sans"

R=json.load(open(os.path.join(SCR,"vlcls_results_v2.json"),encoding="utf-8"))
DIA=["Achnanthidium","Aulacoseira","Craticula","Cyclotella","Fragilaria","Melosira","Planothidium","Discostella"]
CONF=["Aulacoseira","Melosira","Cyclotella","Discostella"]
KS=[5,15,30,50]
COL={"simple_fs":"#e08a1e","rich_fs":"#c0392b","disc_fs":"#6b3fa0"}
LAB={"simple_fs":"Text simple","rich_fs":"Text rich","disc_fs":"Text discriminative"}

def mean(key,mem):
    p=R[key]; v=[p[c] for c in mem if p.get(c) is not None]
    return float(np.mean(v)) if v else np.nan

fig,axes=plt.subplots(1,2,figsize=(13.4,4.9))

# ---------- (a) gain vs K ----------
ax=axes[0]
for mem,ls,mk,name in [(DIA,"--","o","All 8 diatom genera"),(CONF,"-","s","4 confusable centric genera")]:
    for scen in ("simple_fs","rich_fs","disc_fs"):
        g=[mean(f"finetune|{scen}|k{K}",mem)-mean(f"finetune|few_shot|k{K}",mem) for K in KS]
        ax.plot(KS,g,ls,marker=mk,ms=6,lw=2 if ls=="-" else 1.5,color=COL[scen],
                alpha=1.0 if ls=="-" else 0.55,
                label=f"{LAB[scen]} — {name}")
ax.axhline(0,color="#333",lw=1)
ax.set_xticks(KS); ax.set_xlabel("shots per class (K)")
ax.set_ylabel("accuracy gain over image-only few-shot")
ax.set_title("(a)  Text helps most when shots are few\nand genera are confusable",
             fontsize=12,fontweight="bold",color="#1b2a4a")
ax.grid(alpha=.3)
ax.legend(fontsize=7.2,loc="upper right",ncol=1,framealpha=.95)

# ---------- (b) per-class at K=5 ----------
ax=axes[1]
x=np.arange(len(CONF)); w=0.26
series=[("few_shot","#2b6cb0","Image-only few-shot"),("rich_fs",COL["rich_fs"],"Text rich + few-shot"),
        ("disc_fs",COL["disc_fs"],"Text discriminative + few-shot")]
for i,(scen,col,lab) in enumerate(series):
    vals=[R[f"finetune|{scen}|k5"][c] for c in CONF]
    b=ax.bar(x+(i-1)*w,vals,w,color=col,label=lab)
    for xi,v in zip(x+(i-1)*w,vals):
        ax.text(xi,v+0.015,f"{v:.2f}",ha="center",fontsize=7.4,color="#333")
ax.set_xticks(x); ax.set_xticklabels(CONF,fontsize=9.5,fontstyle="italic")
ax.set_ylim(0,1.05); ax.set_ylabel("Classification accuracy (K = 5)")
ax.set_title("(b)  K = 5: discriminative text recovers\nthe collapsed genus",
             fontsize=12,fontweight="bold",color="#1b2a4a")
ax.grid(alpha=.3,axis="y"); ax.legend(fontsize=8,loc="lower right")

fig.suptitle("Contribution of morphological text to few-shot identification (algae-CLIP, fine-tune)",
             fontsize=13.5,fontweight="bold",y=1.04,color="#1b2a4a")
plt.tight_layout()
fig.savefig(os.path.join(OUT,"text_gain_confusable.png"),dpi=200,bbox_inches="tight",facecolor="white")
plt.close(fig)
print("saved text_gain_confusable.png")

# numeric summary for the caption
print("\n=== gain over image-only (finetune) ===")
for mem,name in [(DIA,"diatom8"),(CONF,"confus4")]:
    for scen in ("simple_fs","rich_fs","disc_fs"):
        g=[mean(f"finetune|{scen}|k{K}",mem)-mean(f"finetune|few_shot|k{K}",mem) for K in KS]
        print(f"  {name:8s} {scen:10s} "+"  ".join(f"k{K}:{v:+.3f}" for K,v in zip(KS,g)))
print("\n=== K=5 confusable per class ===")
for scen,_,lab in series:
    print(f"  {lab:32s} "+"  ".join(f"{c[:11]}={R[f'finetune|{scen}|k5'][c]:.3f}" for c in CONF))
