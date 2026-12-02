# -*- coding: utf-8 -*-
"""Text XAI on frozen algae-CLIP (crop classifier, no localization).
Two layers:
 (1) prompt-type response: text-only classification accuracy per group for
     name / short / rich / discriminative  -> which phrasing the model responds to.
 (2) clause-level occlusion: within each prompt, remove one clause at a time and
     measure drop in discrimination margin (own-class sim minus best-other sim)
     over that class's test crops -> which expressions the model responds to.
Frozen: visual=algae-CLIP, text=original CLIP text encoder (joint space)."""
import os, json, re, yaml
os.environ["PYTHONUTF8"] = "1"
ROOT = r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system"
SCR = r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system\data\vlcls_v2"
DS = os.path.join(SCR, "vlcls_ds_v2", "novel", "test")
ALGAE = os.path.join(SCR, "algae_clip_v2.pt")
OUTJSON = os.path.join(SCR, "xai_text_results_v2.json")

ORDER=["Microcystis aeruginosa","Microcystis wesenbergii","Aphanizomenon",
       "Achnanthidium","Aulacoseira","Craticula","Cyclotella","Discostella",
       "Fragilaria","Melosira","Planothidium"]
GROUP = {c:("Cyano" if i<3 else "Diatom") for i,c in enumerate(ORDER)}

def load_prompts():
    P = {}
    for fnm in ("authoritative_v002_cyano.yaml","authoritative_v002_diatoms.yaml"):
        d=yaml.safe_load(open(os.path.join(ROOT,"multimodal_fsod","descriptions",fnm),encoding="utf-8"))["classes"]
        for k,v in d.items():
            name=k.replace("_"," "); pr=v.get("prompts",{})
            P[name]={"name":f"a microscopy photograph of {name}, a microalga",
                     "short":pr.get("short_prompt","") or name,
                     "rich":pr.get("rich_prompt","") or name,
                     "discriminative":pr.get("discriminative_prompt","") or name}
    return P

def strip_name(txt, name):
    return re.sub(rf"^{re.escape(name)}\s*[:\-]\s*", "", txt).strip()

def clauses(txt):
    # split into clauses by sentence/semicolon; keep non-trivial ones
    parts = re.split(r"(?<=[.;])\s+|;\s*", txt)
    out=[]
    for p in parts:
        p=p.strip().rstrip(".;").strip()
        if len(p.split())>=2: out.append(p)
    return out

def main():
    import torch, clip
    from PIL import Image
    dev="cuda" if torch.cuda.is_available() else "cpu"
    model,preprocess=clip.load("ViT-B/32",device=dev); model=model.float()
    model.visual.load_state_dict(torch.load(ALGAE,map_location=dev)["visual"]); model.eval()
    P=load_prompts()

    @torch.no_grad()
    def emb_text(s):
        e=model.encode_text(clip.tokenize([s],truncate=True).to(dev)).float(); return (e/e.norm(dim=-1,keepdim=True))[0]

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
    def emb_imgs(paths):
        out=[]
        for i in range(0,len(paths),64):
            ims=torch.stack([preprocess(Image.open(p).convert("RGB")) for p in paths[i:i+64]]).to(dev)
            f=model.visual(ims.type(next(model.visual.parameters()).dtype)).float(); out.append(f/f.norm(dim=-1,keepdim=True))
        return torch.cat(out) if out else torch.zeros(0,512,device=dev)

    # test embeddings per class (frozen algae-CLIP visual)
    test_emb={c:emb_imgs([os.path.join(DS,c,f) for f in os.listdir(os.path.join(DS,c))]) for c in ORDER}
    print("test embedded")

    # ---------- (1) prompt-type response: text-only accuracy ----------
    results={"prompt_type_accuracy":{},"clause_importance":{}}
    for mode in ("name","short","rich","discriminative"):
        Wt=torch.stack([emb_prompt(c,P[c][mode]) for c in ORDER])  # [C,d]
        # per-class accuracy: argmax sim over classes
        per={}
        for ci,c in enumerate(ORDER):
            e=test_emb[c]
            if len(e)==0: per[c]=None; continue
            pred=(e@Wt.t()).argmax(1); per[c]=(pred==ci).float().mean().item()
        results["prompt_type_accuracy"][mode]=per
    # group means
    print("\n=== (1) prompt-type text-only accuracy (group mean) ===")
    print("%-16s %8s %8s"%("prompt","Cyano","Diatom"))
    for mode in ("name","short","rich","discriminative"):
        per=results["prompt_type_accuracy"][mode]
        gm={g:[] for g in ("Cyano","Diatom")}
        for c in ORDER:
            if per[c] is not None: gm[GROUP[c]].append(per[c])
        print("%-16s %8.2f %8.2f"%(mode,
              sum(gm["Cyano"])/max(1,len(gm["Cyano"])),sum(gm["Diatom"])/max(1,len(gm["Diatom"]))))

    # ---------- (2) clause-level occlusion importance ----------
    # baseline full-text embeddings for all classes per mode
    for mode in ("short","rich","discriminative"):
        Wfull=torch.stack([emb_prompt(c,P[c][mode]) for c in ORDER])
        results["clause_importance"][mode]={}
        for ci,c in enumerate(ORDER):
            e=test_emb[c]
            if len(e)==0: continue
            body=strip_name(P[c][mode],c); cls=clauses(body)
            if not cls: continue
            sim_all=e@Wfull.t()  # [n,C]
            own=sim_all[:,ci]; others=sim_all.clone(); others[:,ci]=-9
            best_other=others.max(1).values
            margin_full=(own-best_other).mean().item()
            imp=[]
            for k in range(len(cls)):
                red=[cl for j,cl in enumerate(cls) if j!=k]
                new_text=f"{c}: "+". ".join(red)+"." if red else c
                t_ab=emb_prompt(c,new_text)
                own_ab=e@t_ab
                margin_ab=(own_ab-best_other).mean().item()
                imp.append({"clause":cls[k],"drop":round(margin_full-margin_ab,4)})
            imp.sort(key=lambda z:z["drop"],reverse=True)
            results["clause_importance"][mode][c]={"margin_full":round(margin_full,4),"clauses":imp}
        print("clause importance done:",mode,flush=True)

    json.dump(results,open(OUTJSON,"w",encoding="utf-8"),ensure_ascii=False,indent=0)
    # print top clause per diatom for rich
    print("\n=== (2) top responsive clause per DIATOM (rich) ===")
    for c in ORDER:
        if GROUP[c]!="Diatom": continue
        ci=results["clause_importance"]["rich"].get(c)
        if not ci or not ci["clauses"]: continue
        top=ci["clauses"][0]
        print(f"  {c:15s} drop={top['drop']:+.3f}  << {top['clause'][:70]}")
    print("XAI_TEXT_DONE ->",OUTJSON)

if __name__=="__main__":
    main()
