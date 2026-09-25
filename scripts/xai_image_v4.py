# -*- coding: utf-8 -*-
"""Image XAI for algae-CLIP v2 — a controlled K = 5 vs K = 30 comparison.

v3 built one panel per K and chose its crops independently inside each, so the two figures
showed different specimens and could not be compared: any difference between them mixed the
effect of the shot budget with the effect of having picked another crop.  Here both models
are fine-tuned first, the crops are chosen ONCE, and the same crops are rendered under both
models.  The only thing that differs between the columns is K.

  xai_shot_comparison.png   rows = crops the 5-shot model gets wrong (one per dominant
                            confusion).  Columns: the crop, its saliency under the 5-shot
                            model toward whatever that model predicted, and its saliency
                            under the 30-shot model toward whatever THAT model predicted.
                            Where the 30-shot column turns green the extra images fixed it;
                            where it stays red the confusion is not a data-quantity problem.

  xai_correct_panel_k{K}    one crop per taxon, correct under BOTH models, so the two panels
                            are again the same specimens and only K changes.

Both models reproduce percrop_preds_v2.json exactly; this is asserted before drawing.

Usage:  python xai_image_v4.py
"""
import os, sys, json, collections
os.environ["PYTHONUTF8"] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
from PIL import Image

ROOT = r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system"
SCR = os.path.join(ROOT, "data", "vlcls_v2")
DS = os.path.join(SCR, "vlcls_ds_v2", "novel")
POOL = os.path.join(DS, "support_pool")
ALGAE = os.path.join(SCR, "algae_clip_v2.pt")
PRED = os.path.join(SCR, "percrop_preds_v2.json")
OUT = os.path.join(ROOT, "reports", "mmfsod", "figures", "vlcls_xai_v2", "image")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.family"] = "DejaVu Sans"

SEED, EP = 42, 40
KS = (5, 30)
NROWS = 5                     # dominant confusions shown in the comparison figure
GRID, PATCH_FR = 8, 0.28
MIN_DROP = 0.010
GREEN, RED, INK, MUTE = "#177245", "#c0392b", "#1b2a4a", "#6b7280"

ORDER = ["Microcystis aeruginosa", "Microcystis wesenbergii", "Aphanizomenon",
         "Achnanthidium", "Aulacoseira", "Craticula", "Cyclotella", "Discostella",
         "Fragilaria", "Melosira", "Planothidium"]
SHORT = {"Microcystis aeruginosa": "M. aeruginosa", "Microcystis wesenbergii": "M. wesenbergii"}


def _det(seed=0):
    import random as _r, numpy as _np, torch as _t
    _r.seed(seed); _np.random.seed(seed); _t.manual_seed(seed); _t.cuda.manual_seed_all(seed)
    _t.backends.cudnn.deterministic = True; _t.backends.cudnn.benchmark = False
    try: _t.use_deterministic_algorithms(True, warn_only=True)
    except Exception: pass


def main():
    _det(0)
    import torch, clip, copy, random
    from torch import nn
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=dev); model = model.float()
    model.visual.load_state_dict(torch.load(ALGAE, map_location=dev)["visual"]); model.eval()
    classes = sorted(d for d in os.listdir(os.path.join(DS, "test"))
                     if os.path.isdir(os.path.join(DS, "test", d)))
    ref = json.load(open(PRED, encoding="utf-8"))

    def files(d, c):
        p = os.path.join(d, c)
        return sorted(os.path.join(p, f) for f in os.listdir(p)) if os.path.isdir(p) else []

    @torch.no_grad()
    def emb(pils, vis):
        out = []
        for i in range(0, len(pils), 64):
            ims = torch.stack([preprocess(p) for p in pils[i:i + 64]]).to(dev)
            f = vis(ims.type(next(vis.parameters()).dtype)).float()
            out.append(f / f.norm(dim=-1, keepdim=True))
        return torch.cat(out)

    test_paths = {c: files(os.path.join(DS, "test"), c) for c in classes}
    pool_paths = {c: files(POOL, c) for c in classes}

    # ---- fine-tune both budgets, keep both models ----------------------------------------
    MODELS = {}                       # K -> (vis, W, pred{path:(cls,prob)})
    for K in KS:
        rng = random.Random(10_000 * SEED + K)
        sup = {}
        for c in classes:
            pp = list(pool_paths[c]); rng.shuffle(pp); sup[c] = pp[:min(K, len(pp))]
        with torch.no_grad():
            proto = {c: (lambda e: e.mean(0) / e.mean(0).norm())(
                emb([Image.open(p).convert("RGB") for p in sup[c]], model.visual))
                for c in classes}
        _det(SEED)
        vis = copy.deepcopy(model.visual).to(dev).float(); vis.train()
        Wt = nn.Parameter(torch.stack([proto[c].detach().clone() for c in classes]).to(dev))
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
        W = (Wt.detach() / Wt.detach().norm(dim=-1, keepdim=True))
        pred, mismatch = {}, 0
        cell = ref.get(f"{K}|{SEED}", {}).get("few_shot", {})
        for ci, c in enumerate(classes):
            e = emb([Image.open(p).convert("RGB") for p in test_paths[c]], vis)
            pr = (30.0 * (e @ W.t())).softmax(1); idx = pr.argmax(1)
            archived = {os.path.basename(fn): q for fn, q, _ in cell.get(c, [])}
            for j, path in enumerate(test_paths[c]):
                pc = classes[int(idx[j])]
                pred[path] = (pc, float(pr[j, idx[j]]))
                if archived and archived.get(os.path.basename(path)) != pc: mismatch += 1
        acc = np.mean([pred[p][0] == c for c in classes for p in test_paths[c]])
        print(f"K={K}: accuracy {acc:.3f}, mismatches vs archive: {mismatch}")
        if mismatch:
            raise SystemExit("fine-tuning did not reproduce percrop_preds_v2.json")
        MODELS[K] = (vis, W, pred)

    @torch.no_grad()
    def occ(pil, vis, wvec):
        base = float(emb([pil], vis)[0] @ wvec)
        Wd, H = pil.size; arr = np.asarray(pil).copy()
        pw, ph = int(Wd * PATCH_FR), int(H * PATCH_FR)
        variants, coords = [], []
        for gy in range(GRID):
            for gx in range(GRID):
                cx, cy = int((gx + .5) / GRID * Wd), int((gy + .5) / GRID * H)
                x0, y0 = max(0, cx - pw // 2), max(0, cy - ph // 2)
                x1, y1 = min(Wd, cx + pw // 2), min(H, cy + ph // 2)
                v = arr.copy(); v[y0:y1, x0:x1] = 127
                variants.append(Image.fromarray(v)); coords.append((gy, gx))
        sims = []
        for i in range(0, len(variants), 64):
            sims.extend((emb(variants[i:i + 64], vis) @ wvec).tolist())
        heat = np.zeros((GRID, GRID), np.float32)
        for (gy, gx), s in zip(coords, sims): heat[gy, gx] = base - s
        heat = np.clip(heat, 0, None); d = float(heat.max())
        if d > 0: heat = heat / d
        return cv2.resize(heat, (Wd, H), interpolation=cv2.INTER_CUBIC), d

    def show(ax, pil, heat=None, title="", col=INK, italic=False):
        ax.imshow(pil)
        if heat is not None: ax.imshow(heat, cmap="jet", alpha=.5)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=7.4, color=col, fontweight="bold",
                     style="italic" if italic else "normal", pad=3)

    # ---- figure 1: the same crop under both models ---------------------------------------
    # rows chosen from the 5-shot error profile only, so the 30-shot outcome is not selected on
    err5 = collections.defaultdict(list)
    for c in classes:
        for p in test_paths[c]:
            pc, prob = MODELS[5][2][p]
            if pc != c: err5[(c, pc)].append((prob, p))
    pairs = sorted(err5, key=lambda k: -len(err5[k]))[:NROWS]
    rows = [(t, pr, max(err5[(t, pr)])[1], len(err5[(t, pr)])) for t, pr in pairs]

    fig, axes = plt.subplots(NROWS, 3, figsize=(5.6, 1.85 * NROWS))
    axes = np.atleast_2d(axes)
    for r, (true_c, pred5, path, n5) in enumerate(rows):
        pil = Image.open(path).convert("RGB")
        show(axes[r, 0], pil, None, SHORT.get(true_c, true_c), GREEN, italic=True)
        for j, K in enumerate(KS):
            vis, W, pred = MODELS[K]
            pc, prob = pred[path]
            heat, d = occ(pil, vis, W[classes.index(pc)])
            ok = pc == true_c
            show(axes[r, j + 1], pil, heat,
                 "%d-shot → %s\np=%.2f  Δ=%.3f" % (K, SHORT.get(pc, pc), prob, d),
                 GREEN if ok else RED)
        print(f"  row {r+1}: {true_c} (5-shot →{pred5}, n={n5}) "
              f"| 30-shot →{MODELS[30][2][path][0]}")
    plt.tight_layout()
    fig.text(.5, 1.040, "The same crop under 5-shot and 30-shot algae-CLIP",
             ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=INK)
    fig.text(.5, 1.008, "rows are the five dominant 5-shot confusions; saliency is computed "
             "toward whatever each model predicted, so green = that model got it right",
             ha="center", va="bottom", fontsize=6.8, color=MUTE)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"xai_shot_comparison.{ext}"),
                    dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig); print("  saved xai_shot_comparison")

    # ---- figure 2: per-taxon correct crops, identical in both panels ----------------------
    chosen = {}
    for c in classes:
        both = [p for p in test_paths[c]
                if MODELS[5][2][p][0] == c and MODELS[30][2][p][0] == c]
        both.sort(key=lambda p: -min(MODELS[5][2][p][1], MODELS[30][2][p][1]))
        best = None
        for p in both[:6]:
            pil = Image.open(p).convert("RGB")
            ds = [occ(pil, MODELS[K][0], MODELS[K][1][classes.index(c)])[1] for K in KS]
            if best is None or min(ds) > best[0]: best = (min(ds), p)
            if min(ds) >= MIN_DROP: break
        chosen[c] = best[1] if best else both[0]
        if not both: print(f"  note: {c} has no crop correct under both models")

    for K in KS:
        vis, W, pred = MODELS[K]
        ncol, nrow = 3, (len(ORDER) + 2) // 3
        fig, axes = plt.subplots(nrow, ncol * 2, figsize=(7.1, 1.32 * nrow))
        axes = np.atleast_2d(axes)
        for i, c in enumerate(ORDER):
            r, c0 = i // ncol, (i % ncol) * 2
            pil = Image.open(chosen[c]).convert("RGB")
            heat, d = occ(pil, vis, W[classes.index(c)])
            show(axes[r, c0], pil, None, SHORT.get(c, c), GREEN, italic=True)
            show(axes[r, c0 + 1], pil, heat,
                 "p=%.2f  Δ=%.3f" % (pred[chosen[c]][1], d), GREEN)
        for j in range(len(ORDER), nrow * ncol):
            r, c0 = j // ncol, (j % ncol) * 2
            axes[r, c0].axis("off"); axes[r, c0 + 1].axis("off")
        plt.tight_layout()
        fig.text(.5, 1.048, "What algae-CLIP uses when it is right — %d-shot" % K,
                 ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=INK)
        fig.text(.5, 1.013, "the same crops in both K panels, each correct under both models; "
                 "p = predicted probability, Δ = largest cosine drop under occlusion",
                 ha="center", va="bottom", fontsize=7, color=MUTE)
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(OUT, f"xai_correct_panel_k{K}.{ext}"),
                        dpi=400, bbox_inches="tight", facecolor="white")
        plt.close(fig); print(f"  saved xai_correct_panel_k{K}")
    print("XAI_IMAGE_V4_DONE")


if __name__ == "__main__":
    main()
