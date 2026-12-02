# -*- coding: utf-8 -*-
"""Few-shot evaluation of the revised manuscript.

Same protocol as clip_seedcurve_v2.py (same split, same support draws, same seeds, deterministic),
with the following additions:

  * per-image predictions are saved for EVERY run (confusion matrices, per-taxon CIs, bootstrap)
  * ENCODER=algae|rawclip      base-trained encoder (default) or the original CLIP ViT-B/32
                               (no base training) -> isolates the contribution of base training
  * ALPHAS=0,0.25,0.5,0.75,1   text weight sweep for the rich fusion anchor (freeze regime always;
                               fine-tune only for the alphas listed in FT_ALPHAS)
  * TRAIN_SEEDS=1,2,3,4,5      training-seed replicates: support draw fixed to SUPPORT_SEED (default 0),
                               only the torch seed of fine-tuning varies (few_shot and rich_fs)

Nothing is written into the original result files. Outputs go to data/vlcls_v2/rev1/:
  seedcurve_rev1_<encoder>[_trainseeds].json   per-class accuracy, same key scheme as v2
                                               ("finetune|rich_fs|k5|s42"; alpha runs add "|a0.25",
                                               train-seed runs add "|t3")
  preds_rev1_<encoder>[_trainseeds].jsonl.gz   one line per run: key, then [filename, true, pred, sim]
Env: SEEDCURVE_KS (default 1,2,3,5,15,30,50), SEEDS (default 0,21,42,63,84), SCENS (default all four),
     MODES (default freeze,finetune), SMOKE=1 (K=5, seed 42 only, for a bit-exact check against v2).
"""
import os, json, gzip, yaml, statistics, time
os.environ["PYTHONUTF8"] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

ROOT = r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system"
SCR = os.path.join(ROOT, "data", "vlcls_v2")
DS = os.environ.get("DS_NOVEL", os.path.join(SCR, "vlcls_ds_v2", "novel"))     # E5-B: another novel set
POOL = os.path.join(DS, "support_pool")
ALGAE = os.environ.get("ALGAE_PT", os.path.join(SCR, "algae_clip_v2.pt"))       # E5-B: re-trained base encoder
OUTDIR = os.path.join(SCR, "rev1")
os.makedirs(OUTDIR, exist_ok=True)

ENCODER = os.environ.get("ENCODER", "algae")            # algae | rawclip
SMOKE = os.environ.get("SMOKE") == "1"
SEEDS = (42,) if SMOKE else tuple(int(x) for x in os.environ.get("SEEDS", "0,21,42,63,84").split(","))
KS = (5,) if SMOKE else tuple(int(x) for x in os.environ.get("SEEDCURVE_KS", "1,2,3,5,15,30,50").split(","))
SCENS = tuple(os.environ.get("SCENS", "few_shot,simple_fs,rich_fs,disc_fs").split(","))
MODES = tuple(os.environ.get("MODES", "freeze,finetune").split(","))
ALPHAS = tuple(float(x) for x in os.environ.get("ALPHAS", "0.5").split(","))
FT_ALPHAS = tuple(float(x) for x in os.environ.get("FT_ALPHAS", "").split(",") if x)
TRAIN_SEEDS = tuple(int(x) for x in os.environ.get("TRAIN_SEEDS", "").split(",") if x)
FIXTEXT = os.environ.get("FIXTEXT") == "1"          # fine-tune with the text component of the anchor frozen (rich)
SCOREFUSION = os.environ.get("SCOREFUSION") == "1"  # freeze: score-level / probability-level fusion instead of anchor fusion
POOL_CAP = int(os.environ.get("POOL_CAP", "0"))     # E5-C: cap every support pool to this size (fixed seed-0 subset)
TAG_SUFFIX = os.environ.get("TAG_SUFFIX", "")
SUPPORT_SEED = int(os.environ.get("SUPPORT_SEED", "0"))
EP = 40
TAG = ENCODER + ("_trainseeds" if TRAIN_SEEDS else "") + ("_fixtext" if FIXTEXT else "") + ("_scorefusion" if SCOREFUSION else "") + (f"_poolcap{POOL_CAP}" if POOL_CAP else "") + TAG_SUFFIX
OUT = os.path.join(OUTDIR, f"seedcurve_rev1_{TAG}.json")
PRED = os.path.join(OUTDIR, f"preds_rev1_{TAG}.jsonl.gz")

CYANO = ["Microcystis aeruginosa", "Microcystis wesenbergii", "Aphanizomenon"]
DIATOM = ["Achnanthidium", "Aulacoseira", "Craticula", "Cyclotella", "Fragilaria", "Melosira", "Planothidium", "Discostella"]


def _det(seed=0):
    import random as _r, numpy as _np, torch as _t
    _r.seed(seed); _np.random.seed(seed); _t.manual_seed(seed); _t.cuda.manual_seed_all(seed)
    _t.backends.cudnn.deterministic = True; _t.backends.cudnn.benchmark = False
    try: _t.use_deterministic_algorithms(True, warn_only=True)
    except Exception: pass


def load_texts():
    txt = {}
    for fn in ("authoritative_v002_cyano.yaml", "authoritative_v002_diatoms.yaml"):
        d = yaml.safe_load(open(os.path.join(ROOT, "multimodal_fsod", "descriptions", fn), encoding="utf-8"))["classes"]
        for k, v in d.items():
            pr = v.get("prompts", {}); n = k.replace("_", " ")
            txt[n] = {"short": pr.get("short_prompt", n), "rich": pr.get("rich_prompt", n), "disc": pr.get("discriminative_prompt", n)}
    return txt


def main():
    t0 = time.time()
    _det(0)
    import torch, clip, copy, random
    from torch import nn
    from PIL import Image
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=dev); model = model.float()
    if ENCODER == "algae":
        model.visual.load_state_dict(torch.load(ALGAE, map_location=dev)["visual"])
    elif ENCODER != "rawclip":
        raise SystemExit("ENCODER must be algae or rawclip")
    model.eval()
    TXT = load_texts()
    E1_YAML = os.environ.get("E1_YAML")
    if E1_YAML:   # optional: prompts read from another YAML file
        e1 = yaml.safe_load(open(E1_YAML, encoding="utf-8"))["classes"]
        for c, v in e1.items():
            if c in TXT: TXT[c]["disc"] = v["disc_apriori"]; TXT[c]["richlong"] = v["rich_long"]; TXT[c]["contrast"] = v["contrast_clause"]; TXT[c]["nondiag"] = v["nondiag_clause"]
        print(f"[rev1] E1 prompts loaded from {E1_YAML}", flush=True)
    E1_SPLIT = os.environ.get("E1_SPLIT") == "1"   # E1 supplementary: encode "<name>: <clause>" and the rich prompt separately and average (nothing truncated)
    classes = sorted(d for d in os.listdir(os.path.join(DS, "test")) if os.path.isdir(os.path.join(DS, "test", d)))
    missing = [c for c in classes if c not in TXT]
    if missing:   # E5-B genera: use the base_adapt short captions (diatoms.org paraphrases) where present, else the name
        cap = {}
        try:
            cap = {k.replace("_", " "): v.get("short_caption", "") for k, v in yaml.safe_load(open(os.path.join(ROOT, "multimodal_fsod", "descriptions", "base_adapt_descriptions.yaml"), encoding="utf-8")).get("classes", {}).items()}
        except Exception as e: print("caption fallback failed:", e)
        e5b_path = os.path.join(ROOT, "multimodal_fsod", "descriptions", "rev1_e5b_prompts.yaml")
        e5b = yaml.safe_load(open(e5b_path, encoding="utf-8")).get("classes", {}) if os.path.exists(e5b_path) else {}
        for c in missing:
            if c in e5b:   # E5-B genera: descriptions written for the revision (diatoms.org paraphrases)
                TXT[c] = {"short": e5b[c]["short_prompt"], "rich": e5b[c]["rich_prompt"], "disc": e5b[c]["rich_prompt"]}; continue
            body = cap.get(c) or ""
            TXT[c] = {"short": f"{c}: {body}" if body else c, "rich": f"{c}: {body}" if body else c, "disc": f"{c}: {body}" if body else c}
        print("classes without authoritative prompts (fallback captions):", {c: len(TXT[c]["rich"]) for c in missing}, flush=True)
    print(f"[rev1] encoder={ENCODER} classes={len(classes)} KS={KS} SEEDS={SEEDS} SCENS={SCENS} MODES={MODES} "
          f"ALPHAS={ALPHAS} FT_ALPHAS={FT_ALPHAS} TRAIN_SEEDS={TRAIN_SEEDS} SMOKE={SMOKE}", flush=True)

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
         "rich": {c: emb_prompt(c, TXT[c]["rich"]) for c in classes},
         "disc": {c: emb_text(TXT[c]["disc"]) for c in classes}}
    if all("richlong" in TXT[c] for c in classes): T["richlong"] = {c: emb_text(TXT[c]["richlong"]) for c in classes}
    if E1_YAML and E1_SPLIT:
        import re as _re
        def rich_chunks(c):
            """the rich prompt as a list of '<name>: <sentences>' chunks of <= 75 tokens (one chunk = the original prompt when it fits)"""
            full = TXT[c]["rich"]
            if len(clip.clip._tokenizer.encode(full)) <= 75: return [full]
            body = _re.sub(r"^" + _re.escape(c) + r"\s*[:,]\s*", "", full)
            sents = [x.strip() for x in _re.split(r"(?<=[.;])\s+", body) if x.strip()]
            chunks, cur = [], ""
            for snt in sents:
                cand = (cur + " " + snt).strip()
                if cur and len(clip.clip._tokenizer.encode(f"{c}: {cand}")) > 75: chunks.append(f"{c}: {cur}"); cur = snt
                else: cur = cand
            if cur: chunks.append(f"{c}: {cur}")
            return chunks
        def emb_rich_full(c):
            ch = rich_chunks(c); return norm(sum(emb_text(x) for x in ch))
        RF = {c: emb_rich_full(c) for c in classes}
        T["disc"] = {c: norm(emb_text(f"{c}: {TXT[c]['contrast']}") + RF[c]) for c in classes}
        T["richlong"] = {c: norm(emb_text(f"{c}: {TXT[c]['nondiag']}") + RF[c]) for c in classes}
        for c in classes:
            ch = rich_chunks(c)
            if len(ch) > 1: print(f"[rev1] E1_SPLIT: rich of {c} encoded as {len(ch)} chunks of {[len(clip.clip._tokenizer.encode(x)) for x in ch]} tokens", flush=True)
        print("[rev1] E1_SPLIT: disc/richlong = mean of separately encoded clause and (chunk-averaged) rich prompt; nothing truncated", flush=True)
    test_paths = {c: files(os.path.join(DS, "test"), c) for c in classes}
    test_emb = {c: emb_imgs(test_paths[c]) for c in classes}
    pool_paths = {c: files(POOL, c) for c in classes}
    if POOL_CAP:   # E5-C: one fixed subset per taxon (seed 0 of the pool order), so that all taxa have the same pool size
        for c in classes:
            pp = list(pool_paths[c]); random.Random(777).shuffle(pp); pool_paths[c] = sorted(pp[:POOL_CAP])
    print("pool sizes:", {c: len(pool_paths[c]) for c in classes}, flush=True)

    results = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
    if results: print(f"merging into existing {len(results)} entries", flush=True)
    pred_f = gzip.open(PRED, "at", encoding="utf-8")

    def evaluate(key, embs_by_c, W):
        """per-class accuracy + per-image predictions (filename, true, pred, max similarity)."""
        Wm = torch.stack([W[c] for c in classes]); per = {}; rows = []
        for ci, c in enumerate(classes):
            e = embs_by_c[c]
            if len(e) == 0: per[c] = None; continue
            sims = e @ Wm.t(); mx, am = sims.max(1)
            per[c] = am.eq(ci).float().mean().item()
            for p, a, m in zip(test_paths[c], am.tolist(), mx.tolist()):
                rows.append([os.path.basename(p), c, classes[a], round(m, 5)])
        results[key] = per
        pred_f.write(json.dumps({"key": key, "preds": rows}, ensure_ascii=False) + "\n"); pred_f.flush()
        return per

    def text_for(scen):
        return {"simple_fs": "short", "rich_fs": "rich", "disc_fs": "disc", "richlong_fs": "richlong"}[scen]

    def finetune(init_W, sup, tseed, fixed_T=None):
        """fixed_T: dict of text embeddings kept frozen; the anchor is then norm(0.5*T + 0.5*P) with only P (init = prototype) trainable."""
        _det(tseed)
        vis = copy.deepcopy(model.visual).to(dev).float(); vis.train()
        Wt = nn.Parameter(torch.stack([init_W[c].detach().clone() for c in classes]).to(dev))
        Tf = torch.stack([fixed_T[c].detach().clone() for c in classes]).to(dev) if fixed_T is not None else None
        def anchors():
            A = Wt if Tf is None else 0.5 * Tf + 0.5 * (Wt / Wt.norm(dim=-1, keepdim=True))
            return A / A.norm(dim=-1, keepdim=True)
        opt = torch.optim.AdamW(list(vis.parameters()) + [Wt], lr=1e-5, weight_decay=1e-4)
        items = [(p, ci) for ci, c in enumerate(classes) for p in sup[c]]
        random.Random(tseed).shuffle(items)
        for _ in range(EP):
            for i in range(0, len(items), 32):
                b = items[i:i + 32]
                ims = torch.stack([preprocess(Image.open(p).convert("RGB")) for p, _ in b]).to(dev)
                ys = torch.tensor([y for _, y in b], device=dev)
                f = vis(ims.type(next(vis.parameters()).dtype)).float(); f = f / f.norm(dim=-1, keepdim=True)
                Wn = anchors()
                loss = nn.functional.cross_entropy(30.0 * f @ Wn.t(), ys)
                opt.zero_grad(); loss.backward(); opt.step()
        vis.eval()
        te = {c: emb_imgs(test_paths[c], visual=vis) for c in classes}
        Wn = anchors().detach()
        W0 = torch.stack([init_W[c] for c in classes]).to(dev); W0 = W0 / W0.norm(dim=-1, keepdim=True)
        drift = (1 - (Wn * W0).sum(-1)).mean().item()
        print(f"    anchor drift (1 - cos initial vs final, mean over taxa): {drift:.2e}", flush=True)
        return te, {c: Wn[ci] for ci, c in enumerate(classes)}

    # zero-shot (text only) — seed independent
    if "freeze" in MODES and not TRAIN_SEEDS:
        for name in [n for n in ("short", "rich", "disc", "richlong") if n in T]:
            evaluate(f"freeze|text_only_{name}|k0|s0", test_emb, {c: T[name][c] for c in classes})
        results["freeze|text_only|k0|s0"] = results["freeze|text_only_rich|k0|s0"]

    def draw_support(seed, K):
        rng = random.Random(10_000 * seed + K); sup = {}
        for c in classes:
            pp = list(pool_paths[c]); rng.shuffle(pp); sup[c] = pp[:min(K, len(pp))]
        return sup

    def eval_scores(key, logits_by_c):
        """evaluate from precomputed per-class logit matrices (score-level fusion)."""
        per = {}; rows = []
        for ci, c in enumerate(classes):
            lg = logits_by_c[c]; mx, am = lg.max(1); per[c] = am.eq(ci).float().mean().item()
            for p, a, m in zip(test_paths[c], am.tolist(), mx.tolist()):
                rows.append([os.path.basename(p), c, classes[a], round(m, 5)])
        results[key] = per
        pred_f.write(json.dumps({"key": key, "preds": rows}, ensure_ascii=False) + "\n"); pred_f.flush()

    if FIXTEXT or SCOREFUSION:
        for seed in SEEDS:
            for K in KS:
                sup = draw_support(seed, K)
                proto = {c: norm(emb_imgs(sup[c]).mean(0)) for c in classes}
                if SCOREFUSION:   # freeze only: average of cosine scores / of softmax probabilities, rich text vs prototype
                    Tm = torch.stack([T["rich"][c] for c in classes]); Pm = torch.stack([proto[c] for c in classes])
                    eval_scores(f"freeze|rich_scorefusion|k{K}|s{seed}", {c: 0.5 * (test_emb[c] @ Tm.t()) + 0.5 * (test_emb[c] @ Pm.t()) for c in classes})
                    eval_scores(f"freeze|rich_probfusion|k{K}|s{seed}", {c: 0.5 * (30.0 * test_emb[c] @ Tm.t()).softmax(1) + 0.5 * (30.0 * test_emb[c] @ Pm.t()).softmax(1) for c in classes})
                if FIXTEXT:       # fine-tune with the rich text component frozen; paired image-only run is the existing finetune|few_shot
                    te, W = finetune(proto, sup, seed, fixed_T=T["rich"])
                    evaluate(f"finetune|rich_fs_fixtext|k{K}|s{seed}", te, W)
                json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
                print(f"  seed={seed} K={K} done  ({(time.time()-t0)/60:.1f} min)", flush=True)
    elif TRAIN_SEEDS:
        # ---- training-seed replicates: support fixed, torch seed varies ----
        for K in KS:
            sup = draw_support(SUPPORT_SEED, K)
            proto = {c: (norm(emb_imgs(sup[c]).mean(0)) if sup[c] else T["rich"][c]) for c in classes}
            for scen in SCENS:
                if scen not in ("few_shot", "rich_fs"): continue
                init = proto if scen == "few_shot" else {c: norm(0.5 * T["rich"][c] + 0.5 * proto[c]) for c in classes}
                for ts in TRAIN_SEEDS:
                    te, W = finetune(init, sup, ts)
                    evaluate(f"finetune|{scen}|k{K}|s{SUPPORT_SEED}|t{ts}", te, W)
                    json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
                    print(f"  [trainseed] K={K} {scen} t={ts} done  ({(time.time()-t0)/60:.1f} min)", flush=True)
    else:
        for seed in SEEDS:
            for K in KS:
                sup = draw_support(seed, K)
                proto = {c: (norm(emb_imgs(sup[c]).mean(0)) if sup[c] else T["rich"][c]) for c in classes}
                init = {"few_shot": proto}
                for scen in [sc for sc in SCENS if sc != "few_shot"]:
                    init[scen] = {c: norm(0.5 * T[text_for(scen)][c] + 0.5 * proto[c]) for c in classes}
                if "freeze" in MODES:
                    for scen in SCENS:
                        evaluate(f"freeze|{scen}|k{K}|s{seed}", test_emb, init[scen])
                    for a in ALPHAS:                      # alpha sweep, rich text, freeze
                        if a == 0.5: continue
                        Wa = {c: norm(a * T["rich"][c] + (1 - a) * proto[c]) for c in classes}
                        evaluate(f"freeze|rich_fs|k{K}|s{seed}|a{a:g}", test_emb, Wa)
                if "finetune" in MODES:
                    for scen in SCENS:
                        te, W = finetune(init[scen], sup, seed)
                        evaluate(f"finetune|{scen}|k{K}|s{seed}", te, W)
                    for a in FT_ALPHAS:
                        if a == 0.5: continue
                        Wa = {c: norm(a * T["rich"][c] + (1 - a) * proto[c]) for c in classes}
                        te, W = finetune(Wa, sup, seed)
                        evaluate(f"finetune|rich_fs|k{K}|s{seed}|a{a:g}", te, W)
                json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
                print(f"  seed={seed} K={K} done  ({(time.time()-t0)/60:.1f} min)", flush=True)
    pred_f.close()

    # ---- summary ----
    def gm(key, mem):
        per = results.get(key)
        if not per: return None
        v = [per[c] for c in mem if per.get(c) is not None]
        return sum(v) / len(v) if v else None
    print(f"\n===== {TAG}: mean +/- std over support draws (fine-tune, all 11) =====")
    for scen in SCENS:
        row = ""
        for K in KS:
            vs = [gm(f"finetune|{scen}|k{K}|s{s}", CYANO + DIATOM) for s in SEEDS]; vs = [v for v in vs if v is not None]
            row += f"{statistics.mean(vs):11.3f}±{statistics.pstdev(vs) if len(vs)>1 else 0:.3f}" if vs else f"{'--':>18s}"
        print(f"{scen:12s}{row}")
    print(f"REV1_DONE -> {OUT}  ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
