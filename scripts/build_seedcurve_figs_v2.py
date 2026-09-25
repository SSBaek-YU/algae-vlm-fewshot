# -*- coding: utf-8 -*-
"""Figures from the 5-draw (multi-seed) evaluation.

(1) shotcurve_seedband.png  - accuracy vs K per algal group, mean over 5 support draws with
                              +/-1 SD bands, plus the seed-independent zero-shot baseline.
(2) text_gain_paired.png    - PAIRED text gain over image-only few-shot.  Paired is the
                              correct comparison: both conditions see the same K images, so
                              the draw-to-draw variation cancels.  Error bars are the 95% CI
                              of the per-draw difference, so an interval clearing zero is the
                              whole read -- no asterisk convention to explain.

Replaces text_gain_confusable.png, which was built from a single draw and reported a
+0.070 discriminative gain that does not survive repeated draws.
"""
import os, json, statistics as st
os.environ["PYTHONUTF8"]="1"
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system"
SCR =os.path.join(ROOT,"data","vlcls_v2")
OUT =os.path.join(ROOT,"reports","mmfsod","figures","vlcls_v2")
os.makedirs(OUT,exist_ok=True)
plt.rcParams["font.family"]="DejaVu Sans"

R=json.load(open(os.path.join(SCR,"vlcls_seedcurve_v2.json"),encoding="utf-8"))
CY=["Microcystis aeruginosa","Microcystis wesenbergii","Aphanizomenon"]
D =["Achnanthidium","Aulacoseira","Craticula","Cyclotella","Fragilaria","Melosira",
    "Planothidium","Discostella"]
SEEDS=[0,21,42,63,84]; KS=[1,2,3,5,15,30,50]
COL={"few_shot":"#2b6cb0","simple_fs":"#e08a1e","rich_fs":"#c0392b","disc_fs":"#6b3fa0"}
LAB={"few_shot":"Image-only few-shot","simple_fs":"+ short text","rich_fs":"+ rich text",
     "disc_fs":"+ discriminative text"}
GROUPS=[("Cyanobacteria (3)",CY,"#2b6cb0"),("Diatoms (8)",D,"#c9772f"),
        ("All taxa (11)",CY+D,"#1b2a4a")]
# the two algal groups behave differently and are what the figures are about; the pooled
# "All taxa" panel is their weighted average and adds no information, so it is plotted no
# longer -- it stays in the console tables below, which the manuscript text quotes from
PLOT_GROUPS=GROUPS[:2]

def gm(key,mem):
    p=R.get(key)
    if not p: return None
    v=[p[c] for c in mem if p.get(c) is not None]
    return sum(v)/len(v) if v else None
def per_seed(scen,K,mem): return [gm(f"finetune|{scen}|k{K}|s{s}",mem) for s in SEEDS]
def band(scen,K,mem):
    v=[x for x in per_seed(scen,K,mem) if x is not None]
    return st.mean(v), (st.stdev(v) if len(v)>1 else 0.0)
def paired(scen,K,mem):
    d=[gm(f"finetune|{scen}|k{K}|s{s}",mem)-gm(f"finetune|few_shot|k{K}|s{s}",mem) for s in SEEDS]
    m=st.mean(d); sd=st.stdev(d); return m, sd, sd/len(d)**0.5

# ─────────────── (1) shot curve with SD bands ───────────────
# drawn at final print size (~18 x 8 cm, full text width): a figure drawn oversize and
# scaled down in the manuscript would land at 4-5 pt
fig,axes=plt.subplots(1,2,figsize=(6.0,3.0),sharey=True)
for ax,(gname,mem,gcol) in zip(axes,PLOT_GROUPS):
    for scen in ("few_shot","simple_fs","rich_fs","disc_fs"):
        m=[band(scen,K,mem)[0] for K in KS]; s=[band(scen,K,mem)[1] for K in KS]
        ax.plot(KS,m,marker="o",ms=3.4,lw=1.5,color=COL[scen],label=LAB[scen],zorder=3)
        ax.fill_between(KS,np.array(m)-np.array(s),np.array(m)+np.array(s),
                        color=COL[scen],alpha=.13,lw=0,zorder=1)
    zs=gm("freeze|text_only|k0|s0",mem)
    ax.axhline(zs,color="#7f8c9b",lw=1.4,ls="--",zorder=2)
    # annotated on the left; the legend sits bottom-right and used to cover this
    ax.text(KS[0],zs+0.025,f"zero-shot (text only) {zs:.3f}",ha="left",va="bottom",
            fontsize=6.4,color="#5b6b7d")
    ax.set_title(gname,fontsize=9,fontweight="bold",color=gcol)
    ax.set_xlabel("support images per taxon (K)",fontsize=7.5)
    ax.set_xscale("log"); ax.set_xticks(KS); ax.set_xticklabels([str(k) for k in KS])
    ax.minorticks_off()
    ax.tick_params(labelsize=7); ax.set_ylim(0,1); ax.grid(alpha=.3)
axes[0].set_ylabel("Top-1 accuracy (mean of 5 draws)",fontsize=7.5)
# legend below the panels: inside the axes it collided with the zero-shot annotation
_h,_l=axes[0].get_legend_handles_labels()
fig.legend(_h,_l,fontsize=7,ncol=4,loc="lower center",bbox_to_anchor=(0.5,-0.10),
           frameon=False,handlelength=1.6,columnspacing=1.8)
fig.suptitle("algae-CLIP few-shot accuracy — mean ± 1 SD over 5 independent support draws",
             fontsize=9.5,fontweight="bold",y=1.02,color="#1b2a4a")
plt.tight_layout()
for _e in ("png","pdf"):
    fig.savefig(os.path.join(OUT,"shotcurve_seedband."+_e),dpi=400,bbox_inches="tight",facecolor="white")
plt.close(fig); print("saved shotcurve_seedband.png")

# ─────────────── (2) paired text gain ───────────────
fig,axes=plt.subplots(1,2,figsize=(6.0,3.0),sharey=True)
x=np.arange(len(KS)); w=0.27
for ax,(gname,mem,gcol) in zip(axes,PLOT_GROUPS):
    for i,scen in enumerate(("simple_fs","rich_fs","disc_fs")):
        # error bars are the 95% CI of the paired difference (t(4) x SE).  The earlier
        # "star when |mean| > 2 SE" marker is gone: with n = 5 that threshold is p ~ 0.12,
        # which reads as significance but is not, and it needs a sentence to explain.
        # An interval that clears zero says the same thing in the standard way.
        ms,cis=[],[]
        for K in KS:
            m,sd,se=paired(scen,K,mem); ms.append(m); cis.append(2.776*se)
        pos=x+(i-1)*w
        ax.bar(pos,ms,w,yerr=cis,capsize=1.6,color=COL[scen],alpha=.9,
               error_kw=dict(lw=.7,ecolor="#444"),label=LAB[scen])
    ax.axhline(0,color="#333",lw=.9)
    ax.set_xticks(x); ax.set_xticklabels([str(K) for K in KS])
    ax.set_xlabel("support images per taxon (K)",fontsize=7.5); ax.tick_params(labelsize=7)
    ax.set_title(gname,fontsize=9,fontweight="bold",color=gcol); ax.grid(alpha=.3,axis="y")
axes[0].set_ylabel("accuracy gain over image-only\n(paired, same support draw)",fontsize=7.5)
axes[-1].legend(fontsize=6.4,loc="upper right",framealpha=.95,handlelength=1.4,borderpad=.35)
fig.suptitle("Does morphological text help once images are available?",
             fontsize=9.5,fontweight="bold",y=1.06,color="#1b2a4a")
fig.text(0.5,0.955,"paired difference from the image-only condition on the same support draw; "
         "error bars = 95% CI over 5 draws",
         ha="center",va="bottom",fontsize=7,color="#5b6b7d")
plt.tight_layout()
for _e in ("png","pdf"):
    fig.savefig(os.path.join(OUT,"text_gain_paired."+_e),dpi=400,bbox_inches="tight",facecolor="white")
plt.close(fig); print("saved text_gain_paired.png")

# retire the single-draw figure so it cannot be used by mistake
old=os.path.join(OUT,"text_gain_confusable.png")
if os.path.exists(old):
    os.replace(old, os.path.join(OUT,"_RETIRED_text_gain_confusable_singledraw.png"))
    print("retired text_gain_confusable.png (single draw, superseded)")

# ─────────────── console table for the manuscript ───────────────
print("\n=== Table: accuracy, mean ± SD over 5 draws ===")
for gname,mem,_ in GROUPS:
    print(f"\n-- {gname} --   zero-shot {gm('freeze|text_only|k0|s0',mem):.3f}")
    print(f"{'condition':22s}"+"".join(f"{'K='+str(K):>16s}" for K in KS))
    for scen in ("few_shot","simple_fs","rich_fs","disc_fs"):
        row="".join(f"{band(scen,K,mem)[0]:10.3f}±{band(scen,K,mem)[1]:.3f}" for K in KS)
        print(f"{LAB[scen]:22s}{row}")
print("\n=== Paired gain vs image-only (mean and 95% CI over 5 draws) ===")
for gname,mem,_ in GROUPS:
    print(f"\n-- {gname} --")
    for K in KS:
        cells=[]
        for scen in ("simple_fs","rich_fs","disc_fs"):
            m,sd,se=paired(scen,K,mem)
            lo,hi=m-2.776*se, m+2.776*se
            flag="" if lo<0<hi else "  <- CI clears 0"
            cells.append(f"{LAB[scen][2:]:>20s} {m:+.3f} [{lo:+.3f},{hi:+.3f}]{flag}")
        print(f"  K={K:<3d}"+" |".join(cells))
print("\nSEEDFIGS_DONE")
