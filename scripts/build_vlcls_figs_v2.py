# -*- coding: utf-8 -*-
"""VL-classifier (algae-CLIP) figures in the established format:
 (1) radar: per-species classification accuracy, 4 scenarios + overlay (K=30)
 (2) shot-curve: group-mean accuracy vs K (5/15/30/50), 4 scenarios
 (3) identification grids: microscope crops, 4 scenario rows x 3 examples,
     green=correct / red=wrong + pred+prob, per species (main/supplementary).
Scenario mapping: text_only=zero-shot(freeze); few_shot/simple_fs/rich_fs=finetune(K=30).
Reads all-K accuracies from vlcls_results.json for the shot-curve."""
import os, json, re, copy, random
os.environ["PYTHONUTF8"] = "1"
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system"
SCR = r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system\data\vlcls_v2"
DS = os.path.join(SCR, "vlcls_ds_v2", "novel")
ALGAE = os.path.join(SCR, "algae_clip_v2.pt")
RESJSON = os.path.join(SCR, "vlcls_results_v2.json")
OUT = os.path.join(ROOT, "reports", "mmfsod", "figures", "vlcls_v2")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.family"] = "DejaVu Sans"
GREEN, RED, GRAY = "#1a9e3a", "#d62728", "#8a8a8a"
CYC, DTC, GRC = "#2b6cb0", "#c9772f", "#3f7a4f"

ORDER = ["Microcystis aeruginosa","Microcystis wesenbergii","Aphanizomenon",
         "Achnanthidium","Aulacoseira","Craticula","Cyclotella","Discostella",
         "Fragilaria","Melosira","Planothidium"]
SHORT = {"Microcystis aeruginosa":"M. aeruginosa","Microcystis wesenbergii":"M. wesenbergii"}
COLc = {c: (CYC if i < 3 else DTC) for i, c in enumerate(ORDER)}
SCEN = [("Text only\n(zero-shot)","text_only"), ("Few-shot only","few_shot"),
        ("Text simple\n+ few-shot","simple_fs"), ("Text rich\n+ few-shot","rich_fs"),
        ("Text discrim.\n+ few-shot","disc_fs")]
SCEN_LAB = {"text_only":"Text only (zero-shot)","few_shot":"Few-shot only",
            "simple_fs":"Text simple + few-shot","rich_fs":"Text rich + few-shot",
            "disc_fs":"Text discriminative + few-shot"}
SCEN_COL = {"text_only":"#7f8c9b","few_shot":"#2b6cb0","simple_fs":"#e08a1e","rich_fs":"#c0392b","disc_fs":"#6b3fa0"}
Kfig = 30

def load_texts():
    import yaml
    txt = {}
    for fn in ("authoritative_v002_cyano.yaml","authoritative_v002_diatoms.yaml"):
        d = yaml.safe_load(open(os.path.join(ROOT,"multimodal_fsod","descriptions",
                            fn),encoding="utf-8"))["classes"]
        for k,v in d.items():
            pr = v.get("prompts",{}); txt[k.replace("_"," ")] = {"short":pr.get("short_prompt",""),"rich":pr.get("rich_prompt",""),"disc":pr.get("discriminative_prompt","")}
    return txt

def main():
    import torch, clip
    from torch import nn
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=dev); model = model.float()
    model.visual.load_state_dict(torch.load(ALGAE, map_location=dev)["visual"]); model.eval()
    TXT = load_texts()
    classes = ORDER

    @torch.no_grad()
    def emb_text(s):
        e = model.encode_text(clip.tokenize([s], truncate=True).to(dev)).float(); return (e/e.norm(dim=-1,keepdim=True))[0]
    @torch.no_grad()
    def emb_imgs(paths, visual=None):
        vis = visual or model.visual; out=[]
        for i in range(0,len(paths),64):
            ims = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in paths[i:i+64]]).to(dev)
            f = vis(ims.type(next(vis.parameters()).dtype)).float(); out.append(f/f.norm(dim=-1,keepdim=True))
        return torch.cat(out) if out else torch.zeros(0,512,device=dev)
    def paths_of(sp,c):
        d=os.path.join(sp,c); return sorted(os.path.join(d,f) for f in os.listdir(d)) if os.path.isdir(d) else []

    T_short={c:emb_text(TXT.get(c,{}).get("short",c) or c) for c in classes}
    T_rich ={c:emb_text(TXT.get(c,{}).get("rich",c) or c) for c in classes}
    T_disc ={c:emb_text(TXT.get(c,{}).get("disc",c) or c) for c in classes}
    def norm(v): return v/v.norm()

    test_paths={c:paths_of(os.path.join(DS,"test"),c) for c in classes}
    test_emb ={c:emb_imgs(test_paths[c]) for c in classes}
    sup_paths={c:paths_of(os.path.join(DS,f"support_k{Kfig}"),c) for c in classes}
    img_proto={c:(norm(emb_imgs(sup_paths[c]).mean(0)) if sup_paths[c] else T_rich[c]) for c in classes}

    def preds_from_W(embs, Wm):  # -> pred idx, prob
        logits = 30.0*(embs @ Wm.t()); p = logits.softmax(1); idx = p.argmax(1)
        return idx.cpu().numpy(), p.max(1).values.detach().cpu().numpy()

    # text_only via freeze prototype (rich text)
    W_txt = torch.stack([T_rich[c] for c in classes])
    # finetune the 3 shot scenarios; collect per-crop test preds
    scen_pred = {}   # scen -> {class -> list[(path,predname,prob)]}
    scen_W_init = {"few_shot":{c:img_proto[c] for c in classes},
                   "simple_fs":{c:norm(0.5*T_short[c]+0.5*img_proto[c]) for c in classes},
                   "rich_fs":{c:norm(0.5*T_rich[c]+0.5*img_proto[c]) for c in classes},
                   "disc_fs":{c:norm(0.5*T_disc[c]+0.5*img_proto[c]) for c in classes}}
    # text_only preds (freeze)
    scen_pred["text_only"]={}
    for ci,c in enumerate(classes):
        idx,pr = preds_from_W(test_emb[c], W_txt)
        scen_pred["text_only"][c]=[(test_paths[c][j], classes[idx[j]], float(pr[j])) for j in range(len(idx))]
    for scen in ("few_shot","simple_fs","rich_fs","disc_fs"):
        vis=copy.deepcopy(model.visual).to(dev).float(); vis.train()
        Wt=nn.Parameter(torch.stack([scen_W_init[scen][c].detach().clone() for c in classes]).to(dev))
        opt=torch.optim.AdamW(list(vis.parameters())+[Wt],lr=1e-5,weight_decay=1e-4)
        items=[(p,ci) for ci,c in enumerate(classes) for p in sup_paths[c]]; random.Random(0).shuffle(items)
        for ep in range(40):
            for i in range(0,len(items),32):
                b=items[i:i+32]
                ims=torch.stack([preprocess(Image.open(p).convert("RGB")) for p,_ in b]).to(dev)
                ys=torch.tensor([y for _,y in b],device=dev)
                f=vis(ims.type(next(vis.parameters()).dtype)).float(); f=f/f.norm(dim=-1,keepdim=True)
                Wn=Wt/Wt.norm(dim=-1,keepdim=True)
                loss=nn.functional.cross_entropy(30.0*f@Wn.t(),ys)
                opt.zero_grad(); loss.backward(); opt.step()
        vis.eval(); Wn=(Wt.detach()/Wt.detach().norm(dim=-1,keepdim=True))
        scen_pred[scen]={}
        for ci,c in enumerate(classes):
            te=emb_imgs(test_paths[c],visual=vis); idx,pr=preds_from_W(te,Wn)
            scen_pred[scen][c]=[(test_paths[c][j], classes[idx[j]], float(pr[j])) for j in range(len(idx))]
        print("finetuned+predicted:",scen,flush=True)

    # ---- per-species accuracy for the radar ----
    # Read from vlcls_results_v2.json so the radar reports EXACTLY the same numbers as the
    # evaluation (single source of truth).  The scen_pred above is kept only to pick the
    # example crops for the identification grids, which needs per-crop predictions.
    RES=json.load(open(RESJSON,encoding="utf-8"))
    def acc_json(scen,c):
        key = f"freeze|text_only|k{Kfig}" if scen=="text_only" else f"finetune|{scen}|k{Kfig}"
        v = RES.get(key,{}).get(c)
        return 0.0 if v is None else float(v)
    DATA={s:[acc_json(s,c) for c in classes] for _,s in SCEN}
    # sanity: flag any large mismatch between the figure's own run and the reported eval
    def acc_local(scen,c):
        lst=scen_pred[scen][c]
        return float(np.mean([1.0 if pn==c else 0.0 for _,pn,_ in lst])) if lst else 0.0
    for _,s in SCEN:
        for c in classes:
            d=abs(acc_local(s,c)-acc_json(s,c))
            if d>0.05: print(f"  note: {s}/{c} figure-run {acc_local(s,c):.3f} vs eval {acc_json(s,c):.3f}",flush=True)

    # ---------- (1) RADAR ----------
    N=len(classes); ang=np.linspace(0,2*np.pi,N,endpoint=False); angc=np.concatenate([ang,ang[:1]])
    def style(ax):
        ax.set_theta_offset(np.pi/2); ax.set_theta_direction(-1); ax.set_ylim(0,1)
        ax.set_rgrids([.2,.4,.6,.8,1.],labels=[".2",".4",".6",".8","1"],angle=90,fontsize=7.5,color="#666")
        ax.set_xticks(ang); ax.set_xticklabels([]); ax.grid(color="#c8ccd2",lw=.8); ax.spines["polar"].set_color("#c8ccd2")
        for a,c in zip(ang,classes):
            ha="center"
            if 0.05<a<np.pi-0.05: ha="left"
            elif np.pi+0.05<a<2*np.pi-0.05: ha="right"
            ax.text(a,1.16,SHORT.get(c,c),ha=ha,va="center",fontsize=8,fontstyle="italic",color=COLc[c])
    for lab,s in SCEN:
        v=np.array(DATA[s]); vc=np.concatenate([v,v[:1]]); col=SCEN_COL[s]
        fig=plt.figure(figsize=(6.6,6.6)); ax=fig.add_subplot(111,polar=True)
        fig.subplots_adjust(left=.1,right=.9,top=.88,bottom=.1); style(ax)
        ax.plot(angc,vc,color=col,lw=2); ax.fill(angc,vc,color=col,alpha=.3)
        fig.text(.035,.965,"Classification accuracy (algae-CLIP)",ha="left",va="top",fontsize=12.5,fontweight="bold",color="#1b2a4a")
        fig.text(.965,.035,"%s  (%d-shot)"%(SCEN_LAB[s],Kfig),ha="right",va="bottom",fontsize=11,fontweight="bold",color=col)
        fig.savefig(os.path.join(OUT,f"radar_{s}_k{Kfig}.png"),dpi=190,bbox_inches="tight",facecolor="white"); plt.close(fig)
    fig=plt.figure(figsize=(8.6,9.1)); ax=fig.add_subplot(111,polar=True)
    fig.subplots_adjust(left=.10,right=.90,top=.86,bottom=.17); style(ax)
    for lab,s in SCEN:
        v=np.array(DATA[s]); vc=np.concatenate([v,v[:1]]); col=SCEN_COL[s]
        # only the zero-shot baseline gets a fill; the five-shot curves overlap heavily and
        # stacked translucent fills muddy the plot
        ax.plot(angc,vc,color=col,lw=2.0,label=SCEN_LAB[s],zorder=3 if s!="text_only" else 2)
        if s=="text_only": ax.fill(angc,vc,color=col,alpha=.13,zorder=1)
    fig.text(.035,.975,"algae-CLIP classification accuracy across scenarios (%d-shot)"%Kfig,
             ha="left",va="top",fontsize=12.5,fontweight="bold",color="#1b2a4a")
    # legend below the plot so it never covers a taxon label
    ax.legend(loc="upper center",bbox_to_anchor=(0.5,-0.06),ncol=2,fontsize=9,frameon=False)
    fig.savefig(os.path.join(OUT,f"radar_ALL_k{Kfig}.png"),dpi=190,bbox_inches="tight",facecolor="white"); plt.close(fig)
    print("radars done")

    # ---------- (2) SHOT-CURVE (from JSON, finetune; text_only flat) ----------
    R=json.load(open(RESJSON,encoding="utf-8"))
    groups=[("Cyanobacteria",CYC,classes[:3]),("Diatoms",DTC,classes[3:])]
    KS=[5,15,30,50]
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),sharey=True)
    for ax,(gname,gcol,members) in zip(axes,groups):
        for _,s in SCEN:
            if s=="text_only":
                key=f"freeze|text_only|k{KS[0]}"; val=np.mean([R[key][c] for c in members if R[key].get(c) is not None])
                ys=[val]*len(KS)
            else:
                ys=[np.mean([R[f"finetune|{s}|k{K}"][c] for c in members if R[f"finetune|{s}|k{K}"].get(c) is not None]) for K in KS]
            ax.plot(KS,ys,marker="o",lw=2,color=SCEN_COL[s],label=SCEN_LAB[s])
        ax.set_title(gname,fontsize=12,fontweight="bold",color=gcol); ax.set_xlabel("shots per class (K)"); ax.set_xticks(KS); ax.set_ylim(0,1); ax.grid(alpha=.3)
    axes[0].set_ylabel("Classification accuracy (group mean)")
    axes[1].legend(fontsize=8.5,loc="lower right")
    fig.suptitle("algae-CLIP shot curve (finetune; text-only = zero-shot)",fontsize=14,fontweight="bold",y=1.02)
    plt.tight_layout(); fig.savefig(os.path.join(OUT,"shotcurve_by_group.png"),dpi=200,bbox_inches="tight",facecolor="white"); plt.close(fig)
    print("shotcurve done")

    # ---------- (3) GRIDS ----------
    for sub in ("main","supplementary"): os.makedirs(os.path.join(OUT,"grids",sub),exist_ok=True)
    for c in classes:
        # pick 3 examples by (#scenarios correct)
        npaths=len(scen_pred["few_shot"][c])
        score=[]
        for j in range(npaths):
            gc=sum(1 for _,s in SCEN if scen_pred[s][c][j][1]==c)
            cf=scen_pred["rich_fs"][c][j][2]
            score.append(((gc,cf),j))
        score.sort(key=lambda z:z[0],reverse=True)
        exs=[j for _,j in score[:3]]
        greencount=sum(1 for _,s in SCEN for j in exs if scen_pred[s][c][j][1]==c)
        ncol=len(exs); nrow=len(SCEN)
        fig=plt.figure(figsize=(3.6*ncol+0.9,3.35*nrow+0.7))
        L,Rr,T,Bm=0.135,0.995,0.895,0.02; gx,gy=0.012,0.045
        cw=(Rr-L-(ncol-1)*gx)/ncol; rh=(T-Bm-(nrow-1)*gy)/nrow; ih=rh-0.052
        for k in range(ncol):
            x=L+k*(cw+gx); fig.text(x+cw/2,T+0.038,"Example %d"%(k+1),ha="center",va="center",fontsize=12,fontweight="bold",color="#444")
        for ri,(labr,s) in enumerate(SCEN):
            y=T-ri*(rh+gy)-rh/2; fig.text(0.055,y,labr,ha="center",va="center",fontsize=12,fontweight="bold",color="#1b2a4a")
            for k,j in enumerate(exs):
                x=L+k*(cw+gx); ytop=T-ri*(rh+gy); ax=fig.add_axes([x,ytop-0.008-ih,cw,ih])
                path,pn,pb=scen_pred[s][c][j]
                ax.imshow(np.asarray(Image.open(path).convert("RGB")),aspect="auto"); ax.set_xticks([]); ax.set_yticks([])
                cc=GREEN if pn==c else RED
                ps=SHORT.get(pn,pn)
                for sp in ax.spines.values(): sp.set_edgecolor(cc); sp.set_linewidth(4.2)
                ax.set_title("pred: %s  p=%.2f"%(ps,pb),color=cc,fontsize=11,fontweight="bold",pad=4)
        fig.text((L+Rr)/2,T+0.083,"%s — algae-CLIP %d-shot identification"%(SHORT.get(c,c),Kfig),ha="center",va="center",fontsize=15,fontweight="bold",fontstyle="italic",color="#1b2a4a")
        sub="main" if greencount>=7 else "supplementary"
        safe=re.sub(r"[^A-Za-z0-9]+","_",c)
        fig.savefig(os.path.join(OUT,"grids",sub,f"scn_{safe}_k{Kfig}.png"),dpi=170,bbox_inches="tight",facecolor="white"); plt.close(fig)
    print("grids done -> ",OUT)
    print("VLCLS_FIGS_DONE")

if __name__=="__main__":
    main()
