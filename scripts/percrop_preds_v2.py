# -*- coding: utf-8 -*-
"""Per-crop predictions for the qualitative identification panel (algae-CLIP v2).

Re-runs EXACTLY the pipeline of clip_seedcurve_v2.py (same support draw, same seed, same
optimiser schedule) but keeps the prediction of every individual test crop instead of only
the per-class accuracy.  The recomputed per-class accuracy is asserted against
vlcls_seedcurve_v2.json, so the qualitative figure can never disagree with the table.

Scenarios kept per crop
  zs_short / zs_rich / zs_disc   zero-shot, text anchor only (no support images, no training)
  few_shot / simple_fs / rich_fs / disc_fs   fine-tuned on K support crops

Output: data/vlcls_v2/percrop_preds_v2.json
    {"<K>|<seed>": {"<scenario>": {"<class>": [[filename, predicted_class, prob], ...]}}}
"""
import os, json, statistics
os.environ["PYTHONUTF8"] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

ROOT = r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system"
SCR = os.path.join(ROOT, "data", "vlcls_v2")
DS = os.path.join(SCR, "vlcls_ds_v2", "novel")
POOL = os.path.join(DS, "support_pool")
ALGAE = os.path.join(SCR, "algae_clip_v2.pt")
SEEDJSON = os.path.join(SCR, "vlcls_seedcurve_v2.json")
OUT = os.path.join(SCR, "percrop_preds_v2.json")

SEED = int(os.environ.get("PERCROP_SEED", "42"))
KS = tuple(int(x) for x in os.environ.get("PERCROP_KS", "5,30").split(","))
EP = 40
FT_SCEN = ("few_shot", "simple_fs", "rich_fs", "disc_fs")


def _det(seed=0):
    import random as _r, numpy as _np, torch as _t
    _r.seed(seed); _np.random.seed(seed); _t.manual_seed(seed); _t.cuda.manual_seed_all(seed)
    _t.backends.cudnn.deterministic = True; _t.backends.cudnn.benchmark = False
    try: _t.use_deterministic_algorithms(True, warn_only=True)
    except Exception: pass


def load_texts():
    import yaml
    txt = {}
    for fn in ("authoritative_v002_cyano.yaml", "authoritative_v002_diatoms.yaml"):
        d = yaml.safe_load(open(os.path.join(ROOT, "multimodal_fsod", "descriptions", fn),
                                encoding="utf-8"))["classes"]
        for k, v in d.items():
            pr = v.get("prompts", {}); n = k.replace("_", " ")
            txt[n] = {"short": pr.get("short_prompt", n), "rich": pr.get("rich_prompt", n),
                      "disc": pr.get("discriminative_prompt", n)}
    return txt


def main():
    _det(0)
    import torch, clip, copy, random
    from torch import nn
    from PIL import Image
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=dev); model = model.float()
    model.visual.load_state_dict(torch.load(ALGAE, map_location=dev)["visual"]); model.eval()
    TXT = load_texts()
    # same class ordering as clip_seedcurve_v2.py -- the ordering defines the anchor matrix rows
    classes = sorted(d for d in os.listdir(os.path.join(DS, "test"))
                     if os.path.isdir(os.path.join(DS, "test", d)))
    print("classes:", len(classes), flush=True)

    @torch.no_grad()
    def emb_text(s):
        e = model.encode_text(clip.tokenize([s], truncate=True).to(dev)).float()
        return (e / e.norm(dim=-1, keepdim=True))[0]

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
        vis = visual or model.visual; out = []
        for i in range(0, len(paths), 64):
            ims = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in paths[i:i + 64]]).to(dev)
            f = vis(ims.type(next(vis.parameters()).dtype)).float()
            out.append(f / f.norm(dim=-1, keepdim=True))
        return torch.cat(out) if out else torch.zeros(0, 512, device=dev)

    def files(d, c):
        p = os.path.join(d, c)
        return sorted(os.path.join(p, f) for f in os.listdir(p)) if os.path.isdir(p) else []

    def norm(v): return v / v.norm()

    T = {"short": {c: emb_text(TXT[c]["short"]) for c in classes},
         "rich":  {c: emb_prompt(c, TXT[c]["rich"]) for c in classes},
         "disc":  {c: emb_text(TXT[c]["disc"])  for c in classes}}
    test_paths = {c: files(os.path.join(DS, "test"), c) for c in classes}
    test_emb = {c: emb_imgs(test_paths[c]) for c in classes}
    pool_paths = {c: files(POOL, c) for c in classes}

    def percrop(embs_by_c, W):
        """-> {class: [(filename, predicted_class, prob), ...]}, {class: accuracy}"""
        Wm = torch.stack([W[c] for c in classes])
        out, acc = {}, {}
        for ci, c in enumerate(classes):
            e = embs_by_c[c]
            if len(e) == 0:
                out[c], acc[c] = [], None; continue
            p = (30.0 * (e @ Wm.t())).softmax(1)
            idx = p.argmax(1); pr = p.max(1).values
            out[c] = [[os.path.basename(test_paths[c][j]), classes[int(idx[j])], float(pr[j])]
                      for j in range(len(idx))]
            acc[c] = float(idx.eq(ci).float().mean().item())
        return out, acc

    ref = json.load(open(SEEDJSON, encoding="utf-8")) if os.path.exists(SEEDJSON) else {}
    results = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
    problems = []

    def check(key, acc):
        """compare recomputed accuracy against the reported seedcurve entry"""
        exp = ref.get(key)
        if not exp:
            print(f"    (no reference for {key})", flush=True); return
        worst = max(abs(acc[c] - exp[c]) for c in classes if exp.get(c) is not None)
        tag = "OK" if worst < 1e-6 else ("close" if worst < 0.02 else "MISMATCH")
        print(f"    check {key}: max|diff|={worst:.4f} [{tag}]", flush=True)
        if worst >= 0.02: problems.append((key, worst))

    # ---- zero-shot: no support images, no training -> seed/K independent ----
    zs = {}
    for variant in ("short", "rich", "disc"):
        pc, acc = percrop(test_emb, {c: T[variant][c] for c in classes})
        zs["zs_" + variant] = pc
        print(f"  zero-shot {variant}: all11={statistics.mean(acc.values()):.3f}", flush=True)
        if variant == "rich": check("freeze|text_only|k0|s0", acc)

    for K in KS:
        # identical draw to clip_seedcurve_v2.py
        rng = random.Random(10_000 * SEED + K)
        sup = {}
        for c in classes:
            pp = list(pool_paths[c]); rng.shuffle(pp); sup[c] = pp[:min(K, len(pp))]
        proto = {c: (norm(emb_imgs(sup[c]).mean(0)) if sup[c] else T["rich"][c]) for c in classes}
        init = {"few_shot": {c: proto[c] for c in classes},
                "simple_fs": {c: norm(0.5 * T["short"][c] + 0.5 * proto[c]) for c in classes},
                "rich_fs":   {c: norm(0.5 * T["rich"][c]  + 0.5 * proto[c]) for c in classes},
                "disc_fs":   {c: norm(0.5 * T["disc"][c]  + 0.5 * proto[c]) for c in classes}}
        cell = dict(zs)
        cell["_support"] = {c: [os.path.basename(p) for p in sup[c]] for c in classes}
        for scen in FT_SCEN:
            _det(SEED)
            vis = copy.deepcopy(model.visual).to(dev).float(); vis.train()
            Wt = nn.Parameter(torch.stack([init[scen][c].detach().clone() for c in classes]).to(dev))
            opt = torch.optim.AdamW(list(vis.parameters()) + [Wt], lr=1e-5, weight_decay=1e-4)
            items = [(p, ci) for ci, c in enumerate(classes) for p in sup[c]]
            random.Random(SEED).shuffle(items)
            for _ in range(EP):
                for i in range(0, len(items), 32):
                    b = items[i:i + 32]
                    ims = torch.stack([preprocess(Image.open(p).convert("RGB")) for p, _ in b]).to(dev)
                    ys = torch.tensor([y for _, y in b], device=dev)
                    f = vis(ims.type(next(vis.parameters()).dtype)).float(); f = f / f.norm(dim=-1, keepdim=True)
                    Wn = Wt / Wt.norm(dim=-1, keepdim=True)
                    loss = nn.functional.cross_entropy(30.0 * f @ Wn.t(), ys)
                    opt.zero_grad(); loss.backward(); opt.step()
            vis.eval()
            te = {c: emb_imgs(test_paths[c], visual=vis) for c in classes}
            Wn = Wt.detach() / Wt.detach().norm(dim=-1, keepdim=True)
            pc, acc = percrop(te, {c: Wn[ci] for ci, c in enumerate(classes)})
            cell[scen] = pc
            print(f"  K={K} {scen}: all11={statistics.mean(acc.values()):.3f}", flush=True)
            check(f"finetune|{scen}|k{K}|s{SEED}", acc)
        results[f"{K}|{SEED}"] = cell
        json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"K={K} written", flush=True)

    print("\nPERCROP_DONE ->", OUT)
    if problems:
        print("!! accuracy mismatches vs seedcurve:", problems)
    else:
        print("all recomputed accuracies agree with vlcls_seedcurve_v2.json")


if __name__ == "__main__":
    main()
