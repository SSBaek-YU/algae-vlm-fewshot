# -*- coding: utf-8 -*-
"""Baselines of the revised manuscript: controls on the SAME split, support draws,
seeds and K as clip_seedcurve_v2/rev1.

BASELINE=
  imagenet_proto  ImageNet-pretrained ResNet-50 features, class centroid (cosine) classifier, no training
                  -> conventional image-only few-shot baseline outside the CLIP framework
  imagenet_ft     same, then fine-tune the whole network + cosine classifier with our hyper-parameters
                  (AdamW 1e-5, wd 1e-4, batch 32, 40 epochs)
  tipadapter      Tip-Adapter (Zhang et al. 2022, training-free): name-prompt zero-shot logits + cache model
                  built from the support embeddings (beta=5.5, alpha=1.0 as in the paper); ENCODER=algae|rawclip
  linprobe        logistic-regression probe on frozen base-trained CLIP features (no text, no anchor)
  randinit_ft     our fine-tune procedure but anchors initialised at random instead of the image prototype
                  -> contribution of the centroid initialisation

Outputs: data/vlcls_v2/rev1/baselines_rev1_<BASELINE>[_<ENCODER>].json (per-class accuracy, key scheme
"<mode>|<baseline>|k{K}|s{seed}") and preds_rev1_<...>.jsonl.gz (per-image predictions).
Env: SEEDCURVE_KS, SEEDS, SMOKE=1 (K=5, seed 42).
"""
import os, json, gzip, yaml, statistics, time, random
os.environ["PYTHONUTF8"] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

ROOT = r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system"
SCR = os.path.join(ROOT, "data", "vlcls_v2")
DS = os.path.join(SCR, "vlcls_ds_v2", "novel")
POOL = os.path.join(DS, "support_pool")
ALGAE = os.path.join(SCR, "algae_clip_v2.pt")
OUTDIR = os.path.join(SCR, "rev1"); os.makedirs(OUTDIR, exist_ok=True)

BASELINE = os.environ.get("BASELINE", "tipadapter")
ENCODER = os.environ.get("ENCODER", "algae")
SMOKE = os.environ.get("SMOKE") == "1"
SEEDS = (42,) if SMOKE else tuple(int(x) for x in os.environ.get("SEEDS", "0,21,42,63,84").split(","))
KS = (5,) if SMOKE else tuple(int(x) for x in os.environ.get("SEEDCURVE_KS", "1,2,3,5,15,30,50").split(","))
EP = 40
FREEZE_BN = os.environ.get("FREEZE_BN") == "1"
TAG = BASELINE + (f"_{ENCODER}" if BASELINE in ("tipadapter", "linprobe", "randinit_ft", "proto_ft") else "") + ("_bnfrozen" if FREEZE_BN else "")
OUT = os.path.join(OUTDIR, f"baselines_rev1_{TAG}.json")
PRED = os.path.join(OUTDIR, f"preds_rev1_{TAG}.jsonl.gz")
CYANO = ["Microcystis aeruginosa", "Microcystis wesenbergii", "Aphanizomenon"]
DIATOM = ["Achnanthidium", "Aulacoseira", "Craticula", "Cyclotella", "Fragilaria", "Melosira", "Planothidium", "Discostella"]


def _det(seed=0):
    import numpy as _np, torch as _t
    random.seed(seed); _np.random.seed(seed); _t.manual_seed(seed); _t.cuda.manual_seed_all(seed)
    _t.backends.cudnn.deterministic = True; _t.backends.cudnn.benchmark = False
    try: _t.use_deterministic_algorithms(True, warn_only=True)
    except Exception: pass


def main():
    t0 = time.time(); _det(0)
    import torch, copy
    from torch import nn
    from PIL import Image
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    classes = sorted(d for d in os.listdir(os.path.join(DS, "test")) if os.path.isdir(os.path.join(DS, "test", d)))

    def files(d, c):
        p = os.path.join(d, c)
        return sorted(os.path.join(p, f) for f in os.listdir(p)) if os.path.isdir(p) else []
    test_paths = {c: files(os.path.join(DS, "test"), c) for c in classes}
    pool_paths = {c: files(POOL, c) for c in classes}

    def draw_support(seed, K):                      # identical to clip_seedcurve_v2
        rng = random.Random(10_000 * seed + K); sup = {}
        for c in classes:
            pp = list(pool_paths[c]); rng.shuffle(pp); sup[c] = pp[:min(K, len(pp))]
        return sup

    # ---------------- feature extractors ----------------
    if BASELINE.startswith("imagenet"):
        import torchvision
        from torchvision import transforms as Tv
        net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2).to(dev).eval()
        net.fc = nn.Identity()
        preprocess = Tv.Compose([Tv.Resize(224, interpolation=Tv.InterpolationMode.BICUBIC), Tv.CenterCrop(224), Tv.ToTensor(),
                                 Tv.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
        backbone = net; FEAT = 2048
        emb_text = None
    else:
        import clip
        model, preprocess = clip.load("ViT-B/32", device=dev); model = model.float()
        if ENCODER == "algae": model.visual.load_state_dict(torch.load(ALGAE, map_location=dev)["visual"])
        model.eval(); backbone = model.visual; FEAT = 512

        @torch.no_grad()
        def emb_text(s):
            e = model.encode_text(clip.tokenize([s], truncate=True).to(dev)).float()
            return (e / e.norm(dim=-1, keepdim=True))[0]

    @torch.no_grad()
    def emb_imgs(paths, bb=None):
        bb = bb or backbone; out = []
        for i in range(0, len(paths), 64):
            ims = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in paths[i:i + 64]]).to(dev)
            f = bb(ims).float(); out.append(f / f.norm(dim=-1, keepdim=True))
        return torch.cat(out) if out else torch.zeros(0, FEAT, device=dev)

    def norm(v): return v / v.norm()
    test_emb = {c: emb_imgs(test_paths[c]) for c in classes}
    print(f"[rev1-baseline] {TAG} classes={len(classes)} KS={KS} SEEDS={SEEDS} dev={dev}", flush=True)

    results = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
    pred_f = gzip.open(PRED, "at", encoding="utf-8")

    def evaluate(key, logits_by_c):
        per = {}; rows = []
        for ci, c in enumerate(classes):
            lg = logits_by_c[c]
            if len(lg) == 0: per[c] = None; continue
            mx, am = lg.max(1); per[c] = am.eq(ci).float().mean().item()
            for p, a, m in zip(test_paths[c], am.tolist(), mx.tolist()):
                rows.append([os.path.basename(p), c, classes[a], round(m, 5)])
        results[key] = per
        pred_f.write(json.dumps({"key": key, "preds": rows}, ensure_ascii=False) + "\n"); pred_f.flush()

    def finetune_cosine(init_W, sup, seed, bb_template):
        """our fine-tune recipe: whole backbone + cosine anchors, CE on 30*cos."""
        _det(seed)
        bb = copy.deepcopy(bb_template).to(dev).float(); bb.train()
        if FREEZE_BN:   # keep BatchNorm statistics fixed (standard for small-data fine-tuning of CNNs; trailing batches can hold 1 image)
            for m in bb.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm): m.eval()
        Wt = nn.Parameter(torch.stack([init_W[c].detach().clone() for c in classes]).to(dev))
        opt = torch.optim.AdamW(list(bb.parameters()) + [Wt], lr=1e-5, weight_decay=1e-4)
        items = [(p, ci) for ci, c in enumerate(classes) for p in sup[c]]
        random.Random(seed).shuffle(items)
        for _ in range(EP):
            for i in range(0, len(items), 32):
                b = items[i:i + 32]
                ims = torch.stack([preprocess(Image.open(p).convert("RGB")) for p, _ in b]).to(dev)
                ys = torch.tensor([y for _, y in b], device=dev)
                f = bb(ims).float(); f = f / f.norm(dim=-1, keepdim=True)
                Wn = Wt / Wt.norm(dim=-1, keepdim=True)
                loss = nn.functional.cross_entropy(30.0 * f @ Wn.t(), ys)
                opt.zero_grad(); loss.backward(); opt.step()
        bb.eval()
        te = {c: emb_imgs(test_paths[c], bb=bb) for c in classes}
        Wn = Wt.detach() / Wt.detach().norm(dim=-1, keepdim=True)
        return {c: te[c] @ Wn.t() for c in classes}

    if BASELINE == "tipadapter":
        names = {c: emb_text(f"a microscopy photograph of {c}, a microalga") for c in classes}
        Wname = torch.stack([names[c] for c in classes])
        beta, alpha = 5.5, 1.0
        evaluate(f"freeze|zeroshot_name|k0|s0", {c: 100.0 * test_emb[c] @ Wname.t() for c in classes})

    for seed in SEEDS:
        for K in KS:
            sup = draw_support(seed, K)
            sup_emb = {c: emb_imgs(sup[c]) for c in classes}
            proto = {c: norm(sup_emb[c].mean(0)) for c in classes}
            if BASELINE == "imagenet_proto":
                W = torch.stack([proto[c] for c in classes])
                evaluate(f"freeze|imagenet_proto|k{K}|s{seed}", {c: test_emb[c] @ W.t() for c in classes})
            elif BASELINE == "imagenet_ft":
                evaluate(f"finetune|imagenet_ft{'_bnfrozen' if FREEZE_BN else ''}|k{K}|s{seed}", finetune_cosine(proto, sup, seed, backbone))
            elif BASELINE == "tipadapter":
                F = torch.cat([sup_emb[c] for c in classes])                      # cache keys
                L = torch.cat([torch.full((len(sup_emb[c]),), ci) for ci, c in enumerate(classes)]).to(dev)
                onehot = nn.functional.one_hot(L, len(classes)).float()
                def tip(e, a, b, keys=F, vals=onehot):
                    zs = 100.0 * e @ Wname.t()
                    aff = torch.exp(-b * (1 - e @ keys.t()))
                    return zs + a * aff @ vals
                # (i) paper defaults
                evaluate(f"freeze|tipadapter|k{K}|s{seed}", {c: tip(test_emb[c], alpha, beta) for c in classes})
                # (ii) hyper-parameters chosen WITHOUT the test set: leave-one-out on the support cache
                #      (the paper searches alpha/beta on a validation split; we have none, so LOO on support)
                best, best_acc = (alpha, beta), -1.0
                if K >= 2:
                    for a in (0.1, 1.0, 3.0, 10.0, 30.0, 100.0):
                        for b in (1.0, 5.5, 10.0):
                            correct = 0
                            for i in range(len(F)):
                                m = torch.ones(len(F), dtype=torch.bool, device=dev); m[i] = False
                                lg = tip(F[i:i + 1], a, b, keys=F[m], vals=onehot[m])
                                correct += int(lg.argmax(1).item() == L[i].item())
                            acc = correct / len(F)
                            if acc > best_acc: best, best_acc = (a, b), acc
                a, b = best
                evaluate(f"freeze|tipadapter_loo|k{K}|s{seed}", {c: tip(test_emb[c], a, b) for c in classes})
                results[f"meta|tipadapter_loo|k{K}|s{seed}"] = {"alpha": a, "beta": b, "loo_acc": best_acc}
                # (iii) cache only (soft nearest-neighbour over support, no text)
                evaluate(f"freeze|tipadapter_cacheonly|k{K}|s{seed}",
                         {c: torch.exp(-beta * (1 - test_emb[c] @ F.t())) @ onehot for c in classes})
            elif BASELINE == "linprobe":
                _det(seed)
                X = torch.cat([sup_emb[c] for c in classes]); y = torch.cat([torch.full((len(sup_emb[c]),), ci) for ci, c in enumerate(classes)]).to(dev)
                lin = nn.Linear(FEAT, len(classes)).to(dev)
                opt = torch.optim.LBFGS(lin.parameters(), lr=1, max_iter=200, line_search_fn="strong_wolfe")
                def closure():
                    opt.zero_grad(); loss = nn.functional.cross_entropy(lin(X), y) + 1e-3 * (lin.weight ** 2).sum(); loss.backward(); return loss
                opt.step(closure)
                with torch.no_grad():
                    evaluate(f"freeze|linprobe|k{K}|s{seed}", {c: lin(test_emb[c]) for c in classes})
            elif BASELINE == "proto_ft":     # sanity: centroid init through this harness must reproduce ours finetune|few_shot
                evaluate(f"finetune|proto_ft|k{K}|s{seed}", finetune_cosine(proto, sup, seed, backbone))
            elif BASELINE == "randinit_ft":
                _det(seed)
                rnd = {c: norm(torch.randn(FEAT, device=dev)) for c in classes}
                evaluate(f"finetune|randinit_ft|k{K}|s{seed}", finetune_cosine(rnd, sup, seed, backbone))
            else:
                raise SystemExit("unknown BASELINE")
            json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
            print(f"  seed={seed} K={K} done  ({(time.time()-t0)/60:.1f} min)", flush=True)
    pred_f.close()

    def gm(key, mem):
        per = results.get(key)
        if not per: return None
        v = [per[c] for c in mem if per.get(c) is not None]
        return sum(v) / len(v) if v else None
    print(f"\n===== {TAG}: mean +/- std over support draws (all 11) =====")
    mode = "finetune" if BASELINE.endswith("_ft") else "freeze"
    row = ""
    for K in KS:
        vs = [gm(f"{mode}|{BASELINE}|k{K}|s{s}", CYANO + DIATOM) for s in SEEDS]; vs = [v for v in vs if v is not None]
        row += f"{statistics.mean(vs):11.3f}±{statistics.pstdev(vs) if len(vs)>1 else 0:.3f}" if vs else f"{'--':>18s}"
    print(f"{BASELINE:14s}{row}")
    print(f"BASELINE_DONE -> {OUT}  ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
