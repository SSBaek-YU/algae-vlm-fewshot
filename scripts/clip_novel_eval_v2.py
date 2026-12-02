# -*- coding: utf-8 -*-
"""v2: Few-shot classification on NOVEL 11 with algae-CLIP-v2.
Identical methodology to v1 (4 scenarios x {freeze, finetune} x K in {5,15,30,50}).
Data: UNIST cyano (3) + UDE DIATOMS 2024 (8).  Text: cyano v001 yaml + diatom v002 yaml."""
import os, json, yaml
os.environ["PYTHONUTF8"] = "1"
ROOT = r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system"
SCR = r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system\data\vlcls_v2"
DS = os.path.join(SCR, "vlcls_ds_v2", "novel")
ALGAE = os.path.join(SCR, "algae_clip_v2.pt")
OUT = os.path.join(SCR, "vlcls_results_v2.json")

CYANO = ["Microcystis aeruginosa", "Microcystis wesenbergii", "Aphanizomenon"]
DIATOM = ["Achnanthidium", "Aulacoseira", "Craticula", "Cyclotella",
          "Fragilaria", "Melosira", "Planothidium", "Discostella"]

def load_texts():
    txt = {}
    d = yaml.safe_load(open(os.path.join(ROOT, "multimodal_fsod", "descriptions",
                       "authoritative_v002_cyano.yaml"), encoding="utf-8"))["classes"]
    for k, v in d.items():
        pr = v.get("prompts", {}); name = k.replace("_", " ")
        txt[name] = {"short": pr.get("short_prompt", name), "rich": pr.get("rich_prompt", name),
                     "disc": pr.get("discriminative_prompt", name)}
    d = yaml.safe_load(open(os.path.join(ROOT, "multimodal_fsod", "descriptions",
                       "authoritative_v002_diatoms.yaml"), encoding="utf-8"))["classes"]
    for k, v in d.items():
        pr = v.get("prompts", {}); name = k.replace("_", " ")
        txt[name] = {"short": pr.get("short_prompt", name), "rich": pr.get("rich_prompt", name),
                     "disc": pr.get("discriminative_prompt", name)}
    return txt

def main():
    import torch, clip
    from torch import nn
    from PIL import Image
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=dev); model = model.float()
    ck = torch.load(ALGAE, map_location=dev)
    model.visual.load_state_dict(ck["visual"]); model.eval()
    TXT = load_texts()

    classes = sorted(d for d in os.listdir(os.path.join(DS, "test"))
                     if os.path.isdir(os.path.join(DS, "test", d)))
    print("novel classes:", len(classes), classes, flush=True)
    missing = [c for c in classes if c not in TXT]
    if missing: print("!! no prompts for:", missing, flush=True)

    @torch.no_grad()
    def emb_text(s):
        t = clip.tokenize([s], truncate=True).to(dev)
        e = model.encode_text(t).float(); return (e / e.norm(dim=-1, keepdim=True))[0]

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
    def emb_imgs(paths, visual=None):
        vis = visual or model.visual
        out = []
        for i in range(0, len(paths), 64):
            ims = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in paths[i:i+64]]).to(dev)
            f = vis(ims.type(next(vis.parameters()).dtype)).float()
            out.append((f / f.norm(dim=-1, keepdim=True)))
        return torch.cat(out) if out else torch.zeros(0, 512, device=dev)

    def paths_of(split_dir, cls):
        d = os.path.join(split_dir, cls)
        return [os.path.join(d, f) for f in os.listdir(d)] if os.path.isdir(d) else []

    T_name = {c: emb_text(f"a microscopy photograph of {c}, a microalga") for c in classes}
    T_short = {c: emb_text(TXT.get(c, {}).get("short", c)) for c in classes}
    T_rich = {c: emb_prompt(c, TXT.get(c, {}).get("rich", c)) for c in classes}
    T_disc = {c: emb_text(TXT.get(c, {}).get("disc", c)) for c in classes}
    test_emb = {c: emb_imgs(paths_of(os.path.join(DS, "test"), c)) for c in classes}
    print("test embedded.", flush=True)

    def acc_from_W(embs_by_c, W):
        Wm = torch.stack([W[c] for c in classes])
        per = {}
        for ci, c in enumerate(classes):
            e = embs_by_c[c]
            if len(e) == 0: per[c] = None; continue
            pred = (e @ Wm.t()).argmax(1)
            per[c] = (pred == ci).float().mean().item()
        return per

    def norm(v): return v / v.norm()

    results = {}
    for K in (5, 15, 30, 50):
        supdir = os.path.join(DS, f"support_k{K}")
        sup_paths = {c: paths_of(supdir, c) for c in classes}
        img_proto = {c: (norm(emb_imgs(sup_paths[c]).mean(0)) if sup_paths[c] else T_name[c]) for c in classes}
        scen_W = {
            "text_only": {c: T_rich[c] for c in classes},
            "few_shot":  {c: img_proto[c] for c in classes},
            "simple_fs": {c: norm(0.5*T_short[c] + 0.5*img_proto[c]) for c in classes},
            "rich_fs":   {c: norm(0.5*T_rich[c] + 0.5*img_proto[c]) for c in classes},
            "disc_fs":   {c: norm(0.5*T_disc[c] + 0.5*img_proto[c]) for c in classes},
        }
        for scen, W in scen_W.items():
            results[f"freeze|{scen}|k{K}"] = acc_from_W(test_emb, W)
        for scen, _init in [("few_shot", "img"), ("simple_fs", "short"), ("rich_fs", "rich"),
                            ("disc_fs", "disc")]:
            import copy
            vis = copy.deepcopy(model.visual).to(dev).float(); vis.train()
            Wt = torch.stack([scen_W[scen][c].detach().clone() for c in classes]).to(dev)
            Wt = nn.Parameter(Wt)
            params = list(vis.parameters()) + [Wt]
            opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=1e-4)
            items = []
            for ci, c in enumerate(classes):
                for p in sup_paths[c]: items.append((p, ci))
            import random; random.Random(0).shuffle(items)
            EP = 40
            for ep in range(EP):
                for i in range(0, len(items), 32):
                    batch = items[i:i+32]
                    ims = torch.stack([preprocess(Image.open(p).convert("RGB")) for p, _ in batch]).to(dev)
                    ys = torch.tensor([y for _, y in batch], device=dev)
                    f = vis(ims.type(next(vis.parameters()).dtype)).float()
                    f = f / f.norm(dim=-1, keepdim=True)
                    Wn = Wt / Wt.norm(dim=-1, keepdim=True)
                    logits = 30.0 * f @ Wn.t()
                    loss = nn.functional.cross_entropy(logits, ys)
                    opt.zero_grad(); loss.backward(); opt.step()
            vis.eval()
            te = {c: emb_imgs(paths_of(os.path.join(DS, "test"), c), visual=vis) for c in classes}
            Wn = Wt.detach() / Wt.detach().norm(dim=-1, keepdim=True)
            Wd = {c: Wn[ci] for ci, c in enumerate(classes)}
            results[f"finetune|{scen}|k{K}"] = acc_from_W(te, Wd)
        print(f"K={K} done.", flush=True)

    json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print("\n===== algae-CLIP v2 (diatom mean / cyano mean / all) =====")
    for key in sorted(results):
        per = results[key]
        dv = [per[c] for c in DIATOM if per.get(c) is not None]
        cv = [per[c] for c in CYANO if per.get(c) is not None]
        av = [v for v in per.values() if v is not None]
        f = lambda xs: (sum(xs)/len(xs)) if xs else float("nan")
        print(f"  {key:26s} diat={f(dv):.3f} cyano={f(cv):.3f} all={f(av):.3f}"
              + ("   !! missing classes" if len(av) < len(classes) else ""))
    print("VLCLS_V2_EVAL_DONE ->", OUT)

if __name__ == "__main__":
    main()
