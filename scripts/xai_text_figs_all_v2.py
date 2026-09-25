# -*- coding: utf-8 -*-
"""Clause-importance grids for ALL prompt types (short, rich, discriminative)."""
import os, json, textwrap
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system"
SCR=r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system\data\vlcls_v2"
R=json.load(open(os.path.join(SCR,"xai_text_results_v2.json"),encoding="utf-8"))
OUT=os.path.join(ROOT,"reports","mmfsod","figures","vlcls_xai_v2","text"); os.makedirs(OUT,exist_ok=True)
plt.rcParams["font.family"]="DejaVu Sans"
ORDER=["Microcystis aeruginosa","Microcystis wesenbergii","Aphanizomenon",
       "Achnanthidium","Aulacoseira","Craticula","Cyclotella","Discostella",
       "Fragilaria","Melosira","Planothidium"]
SHORT={"Microcystis aeruginosa":"M. aeruginosa","Microcystis wesenbergii":"M. wesenbergii"}
for mode in ("short","rich","discriminative"):
    CI=R["clause_importance"].get(mode,{})
    fig,axes=plt.subplots(4,3,figsize=(17,15))
    for ax,c in zip(axes.ravel(),ORDER):
        d=CI.get(c)
        if not d or not d["clauses"]:
            ax.axis("off"); ax.set_title(SHORT.get(c,c),fontsize=10,fontstyle="italic"); continue
        cl=d["clauses"][:5][::-1]; vals=[x["drop"] for x in cl]
        labs=["\n".join(textwrap.wrap(x["clause"],38)) for x in cl]
        cols=["#c0392b" if v>0 else "#7f8c9b" for v in vals]
        ax.barh(range(len(vals)),vals,color=cols)
        ax.set_yticks(range(len(vals))); ax.set_yticklabels(labs,fontsize=6.6)
        ax.axvline(0,color="#333",lw=0.7); ax.tick_params(axis="x",labelsize=7)
        ax.set_title(SHORT.get(c,c),fontsize=10.5,fontweight="bold",fontstyle="italic")
    fig.suptitle(f"Text XAI — clause importance (margin drop when removed, {mode} prompt)\n"
                 "positive = model relies on this expression;  near-zero = little effect",
                 fontsize=14,fontweight="bold",y=1.005)
    plt.tight_layout(rect=[0,0,1,0.98])
    fig.savefig(os.path.join(OUT,f"clause_importance_{mode}.png"),dpi=150,bbox_inches="tight",facecolor="white")
    plt.close(fig); print("saved clause_importance_%s.png"%mode)
print("DONE")
