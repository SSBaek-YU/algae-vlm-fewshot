# -*- coding: utf-8 -*-
"""Multi-seed few-shot evaluation (algae-CLIP v2) — reports mean +/- std instead of one draw.

For every (seed, K) the K support crops are drawn afresh from support_pool/ (whose slides are
disjoint from test), so the spread measures the thing that actually matters in a few-shot
paper: how much the answer depends on WHICH few images you happened to get.

  seeds     0 / 21 / 42 / 63 / 84
  K         5 / 15 / 30 / 50
  scenarios text_only (zero-shot, no shots -> seed-independent)
            few_shot / simple_fs / rich_fs / disc_fs  x {freeze, finetune}

Runs are bit-reproducible (deterministic cuDNN + fixed torch seed), so re-running gives the
same numbers and figures can never disagree with the table.
"""
import os, json, yaml, statistics
os.environ["PYTHONUTF8"]="1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")

ROOT = r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system"
SCR  = os.path.join(ROOT,"data","vlcls_v2")
DS   = os.path.join(SCR,"vlcls_ds_v2","novel")
POOL = os.path.join(DS,"support_pool")
ALGAE= os.path.join(SCR,"algae_clip_v2.pt")
OUT  = os.path.join(SCR,"vlcls_seedcurve_v2.json")

SEEDS=(0,21,42,63,84)
# K values to run; override with e.g.  SEEDCURVE_KS=1,2,3
KS=tuple(int(x) for x in os.environ.get("SEEDCURVE_KS","5,15,30,50").split(","))
CYANO=["Microcystis aeruginosa","Microcystis wesenbergii","Aphanizomenon"]
DIATOM=["Achnanthidium","Aulacoseira","Craticula","Cyclotella",
        "Fragilaria","Melosira","Planothidium","Discostella"]
EP=40

def _det(seed=0):
    import random as _r, numpy as _np, torch as _t
    _r.seed(seed); _np.random.seed(seed); _t.manual_seed(seed); _t.cuda.manual_seed_all(seed)
    _t.backends.cudnn.deterministic=True; _t.backends.cudnn.benchmark=False
    try: _t.use_deterministic_algorithms(True,warn_only=True)
    except Exception: pass

def load_texts():
    txt={}
    for fn in ("authoritative_v002_cyano.yaml","authoritative_v002_diatoms.yaml"):
        d=yaml.safe_load(open(os.path.join(ROOT,"multimodal_fsod","descriptions",fn),
                              encoding="utf-8"))["classes"]
        for k,v in d.items():
            pr=v.get("prompts",{}); n=k.replace("_"," ")
            txt[n]={"short":pr.get("short_prompt",n),"rich":pr.get("rich_prompt",n),
                    "disc":pr.get("discriminative_prompt",n)}
    return txt

def main():
    _det(0)
    import torch, clip, copy, random
    from torch import nn
    from PIL import Image
    dev="cuda" if torch.cuda.is_available() else "cpu"
    model,preprocess=clip.load("ViT-B/32",device=dev); model=model.float()
    model.visual.load_state_dict(torch.load(ALGAE,map_location=dev)["visual"]); model.eval()
    TXT=load_texts()
    classes=sorted(d for d in os.listdir(os.path.join(DS,"test"))
                   if os.path.isdir(os.path.join(DS,"test",d)))
    print("classes:",len(classes),flush=True)

    @torch.no_grad()
    def emb_text(s):
        e=model.encode_text(clip.tokenize([s],truncate=True).to(dev)).float()
        return (e/e.norm(dim=-1,keepdim=True))[0]

    def emb_prompt(c, full):
        """Embedding of a prompt of taxon c. A prompt longer than the context of the text encoder is divided at sentence
        boundaries into parts of at most 75 tokens, each part is encoded with the taxon name, and the embeddings are averaged."""
        import re as _re
        ntok = lambda s: len(clip.clip._tokenizer.encode(s))
        if ntok(full) <= 75: return emb_text(full)
        body = _re.sub(r"^" + _re.escape(c) + r"\s*[:,]\s*", "", full)
        parts, cur = [], ""
        for snt in [x.strip() for x in _re.split(r"(?<=[.;])\s+", body) if x.strip()]:
            cand = (cur + " " + snt).strip()
            if cur and ntok(f"{c}: {cand}") > 75: parts.append(f"{c}: {cur}"); cur = snt
            else: cur = cand
        if cur: parts.append(f"{c}: {cur}")
        e = sum(emb_text(x) for x in parts)
        return e / e.norm()
    @torch.no_grad()
    def emb_imgs(paths,visual=None):
        vis=visual or model.visual; out=[]
        for i in range(0,len(paths),64):
            ims=torch.stack([preprocess(Image.open(p).convert("RGB")) for p in paths[i:i+64]]).to(dev)
            f=vis(ims.type(next(vis.parameters()).dtype)).float()
            out.append(f/f.norm(dim=-1,keepdim=True))
        return torch.cat(out) if out else torch.zeros(0,512,device=dev)
    def files(d,c):
        p=os.path.join(d,c)
        return sorted(os.path.join(p,f) for f in os.listdir(p)) if os.path.isdir(p) else []
    def norm(v): return v/v.norm()

    T_short={c:emb_text(TXT[c]["short"]) for c in classes}
    T_rich ={c:emb_prompt(c,TXT[c]["rich"])  for c in classes}
    T_disc ={c:emb_text(TXT[c]["disc"])  for c in classes}
    test_paths={c:files(os.path.join(DS,"test"),c) for c in classes}
    test_emb  ={c:emb_imgs(test_paths[c]) for c in classes}
    pool_paths={c:files(POOL,c) for c in classes}
    print("pool sizes:",{c:len(pool_paths[c]) for c in classes},flush=True)

    def acc_from_W(embs_by_c,W):
        Wm=torch.stack([W[c] for c in classes]); per={}
        for ci,c in enumerate(classes):
            e=embs_by_c[c]
            per[c]=None if len(e)==0 else (e@Wm.t()).argmax(1).eq(ci).float().mean().item()
        return per

    # merge into any existing results so extra K values can be appended incrementally
    results=json.load(open(OUT,encoding="utf-8")) if os.path.exists(OUT) else {}
    if results: print(f"merging into existing {len(results)} entries",flush=True)
    # zero-shot: no shots involved -> identical for every seed, computed once
    results["freeze|text_only|k0|s0"]=acc_from_W(test_emb,{c:T_rich[c] for c in classes})

    for seed in SEEDS:
        for K in KS:
            rng=random.Random(10_000*seed+K)
            sup={}
            for c in classes:
                pp=list(pool_paths[c]); rng.shuffle(pp); sup[c]=pp[:min(K,len(pp))]
            proto={c:(norm(emb_imgs(sup[c]).mean(0)) if sup[c] else T_rich[c]) for c in classes}
            init={"few_shot":{c:proto[c] for c in classes},
                  "simple_fs":{c:norm(0.5*T_short[c]+0.5*proto[c]) for c in classes},
                  "rich_fs":  {c:norm(0.5*T_rich[c] +0.5*proto[c]) for c in classes},
                  "disc_fs":  {c:norm(0.5*T_disc[c] +0.5*proto[c]) for c in classes}}
            for scen,W in init.items():
                results[f"freeze|{scen}|k{K}|s{seed}"]=acc_from_W(test_emb,W)
            for scen in ("few_shot","simple_fs","rich_fs","disc_fs"):
                _det(seed)                      # same seed -> reproducible finetune
                vis=copy.deepcopy(model.visual).to(dev).float(); vis.train()
                Wt=nn.Parameter(torch.stack([init[scen][c].detach().clone() for c in classes]).to(dev))
                opt=torch.optim.AdamW(list(vis.parameters())+[Wt],lr=1e-5,weight_decay=1e-4)
                items=[(p,ci) for ci,c in enumerate(classes) for p in sup[c]]
                random.Random(seed).shuffle(items)
                for _ in range(EP):
                    for i in range(0,len(items),32):
                        b=items[i:i+32]
                        ims=torch.stack([preprocess(Image.open(p).convert("RGB")) for p,_ in b]).to(dev)
                        ys=torch.tensor([y for _,y in b],device=dev)
                        f=vis(ims.type(next(vis.parameters()).dtype)).float(); f=f/f.norm(dim=-1,keepdim=True)
                        Wn=Wt/Wt.norm(dim=-1,keepdim=True)
                        loss=nn.functional.cross_entropy(30.0*f@Wn.t(),ys)
                        opt.zero_grad(); loss.backward(); opt.step()
                vis.eval()
                te={c:emb_imgs(test_paths[c],visual=vis) for c in classes}
                Wn=Wt.detach()/Wt.detach().norm(dim=-1,keepdim=True)
                results[f"finetune|{scen}|k{K}|s{seed}"]=acc_from_W(te,{c:Wn[ci] for ci,c in enumerate(classes)})
            json.dump(results,open(OUT,"w",encoding="utf-8"),ensure_ascii=False,indent=0)
            print(f"  seed={seed} K={K} done",flush=True)

    # ---------------- summary ----------------
    def gm(key,mem):
        per=results.get(key)
        if not per: return None
        v=[per[c] for c in mem if per.get(c) is not None]
        return sum(v)/len(v) if v else None
    def band(mode,scen,K,mem):
        vs=[gm(f"{mode}|{scen}|k{K}|s{s}",mem) for s in SEEDS]
        vs=[v for v in vs if v is not None]
        if not vs: return None
        return (statistics.mean(vs), statistics.pstdev(vs) if len(vs)>1 else 0.0)
    print("\n===== mean +/- std over %d support draws =====" % len(SEEDS))
    for label,mem in (("all11",CYANO+DIATOM),("diatom8",DIATOM),("cyano3",CYANO)):
        print(f"\n-- {label} --")
        print(f"{'scenario':12s}"+"".join(f"{'K='+str(K):>18s}" for K in KS))
        for scen in ("few_shot","simple_fs","rich_fs","disc_fs"):
            row=""
            for K in KS:
                b=band("finetune",scen,K,mem)
                row+=f"{b[0]:11.3f}±{b[1]:.3f}" if b else f"{'--':>18s}"
            print(f"{scen:12s}{row}")
        zs=gm("freeze|text_only|k0|s0",mem)
        print(f"{'zero-shot':12s}{zs:11.3f} (no shots, seed-independent)")
    print("\nSEEDCURVE_DONE ->",OUT)

if __name__=="__main__": main()
