# -*- coding: utf-8 -*-
"""Misclassification XAI for algae-CLIP v2, one panel per shot budget (K = 5 and K = 30).

Two things differ from xai_misclass_v2.py, both deliberate:

 1. **Fine-tuned, not frozen.**  v2 classified against frozen image prototypes, i.e. the
    `freeze` regime (~0.78), while every number the manuscript reports comes from the
    fine-tuned regime (0.72 at K=5, 0.84 at K=30).  The two regimes fail differently, so the
    old panel illustrated errors the reported model does not actually make.  This script
    reproduces the exact fine-tuning of percrop_preds_v2.py / clip_seedcurve_v2.py (same
    support draw, same seed, same schedule) and asserts its per-crop predictions against
    percrop_preds_v2.json before drawing anything.

 2. **Ranked by how often a confusion happens, not by how confident one crop was.**  v2 took
    the single most confident error per true class, which surfaced rare-but-confident slips
    and hid the dominant pair: at K=30 *Cyclotella*->*Discostella* alone is 47 crops.  Ranking
    by frequency puts the designed confusable pairs (Cyclotella<->Discostella,
    Planothidium<->Fragilaria) where they belong, so the figure supports the claim that the
    intended confusions are the ones that survive.

For each of the top pairs the panel shows the crop and the occlusion saliency computed toward
the WRONG anchor -- what drove the mistake.

Usage:  python xai_misclass_v3.py [K ...]        default: 5 30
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
OUT = os.path.join(ROOT, "reports", "mmfsod", "figures", "vlcls_xai_v2", "misclass")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.family"] = "DejaVu Sans"

SEED = 42
EP = 40
KS = [int(a) for a in sys.argv[1:]] or [5, 30]
NPAIR = 8                       # confusion pairs shown per panel
GRID, PATCH_FR = 8, 0.28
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
    # the anchor matrix is ordered by the sorted class list, exactly as in the eval scripts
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

    for K in KS:
        # ---- same support draw and fine-tuning as the reported evaluation ----------------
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

        # ---- per-crop predictions, checked against the archived ones ---------------------
        errors = collections.defaultdict(list)      # (true, pred) -> [(margin, path)]
        mismatch = 0
        cell = ref.get(f"{K}|{SEED}", {}).get("few_shot", {})
        for ci, c in enumerate(classes):
            e = emb([Image.open(p).convert("RGB") for p in test_paths[c]], vis)
            p_ = (30.0 * (e @ W.t())).softmax(1)
            idx = p_.argmax(1)
            archived = {os.path.basename(fn): pr for fn, pr, _ in cell.get(c, [])}
            for j, path in enumerate(test_paths[c]):
                pred = classes[int(idx[j])]
                if archived and archived.get(os.path.basename(path)) != pred: mismatch += 1
                if pred != c:
                    margin = float(p_[j, idx[j]] - p_[j, ci])
                    errors[(c, pred)].append((margin, path))
        n_err = sum(len(v) for v in errors.values())
        n_tot = sum(len(v) for v in test_paths.values())
        print(f"K={K}: {n_err}/{n_tot} errors, accuracy {1 - n_err / n_tot:.3f}, "
              f"prediction mismatches vs archive: {mismatch}")
        if mismatch:
            print("  !! fine-tuning did not reproduce percrop_preds_v2.json -- not drawing")
            continue

        pairs = sorted(errors, key=lambda k: -len(errors[k]))[:NPAIR]
        print("  top confusions: " + ", ".join(
            f"{SHORT.get(t,t)}->{SHORT.get(p,p)} {len(errors[(t,p)])}" for t, p in pairs))

        # ---- occlusion saliency toward the wrong anchor ---------------------------------
        @torch.no_grad()
        def occ(pil, wvec):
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
            heat = np.clip(heat, 0, None)
            if heat.max() > 0: heat /= heat.max()
            return cv2.resize(heat, (Wd, H), interpolation=cv2.INTER_CUBIC)

        # ---- panel: 2 pair-columns x 4 rows, each pair = crop | saliency -----------------
        ncol, nrow = 2, (NPAIR + 1) // 2
        fig, axes = plt.subplots(nrow, ncol * 2, figsize=(7.1, 1.95 * nrow))
        axes = np.atleast_2d(axes)
        for i, (t, p) in enumerate(pairs):
            r, c0 = i // ncol, (i % ncol) * 2
            margin, path = max(errors[(t, p)])          # clearest instance of this pair
            pil = Image.open(path).convert("RGB")
            heat = occ(pil, W[classes.index(p)])
            a0 = axes[r, c0]; a0.imshow(pil); a0.set_xticks([]); a0.set_yticks([])
            a0.set_title("%s" % SHORT.get(t, t), fontsize=7.6, color=GREEN,
                         fontweight="bold", style="italic", pad=3)
            a1 = axes[r, c0 + 1]
            a1.imshow(pil); a1.imshow(heat, cmap="jet", alpha=.5)
            a1.set_xticks([]); a1.set_yticks([])
            a1.set_title("→ %s   (n=%d)" % (SHORT.get(p, p), len(errors[(t, p)])),
                         fontsize=7.6, color=RED, fontweight="bold", pad=3)
        for j in range(len(pairs), nrow * ncol):
            r, c0 = j // ncol, (j % ncol) * 2
            axes[r, c0].axis("off"); axes[r, c0 + 1].axis("off")
        plt.tight_layout()
        # titles placed above the tight_layout box so they cannot land on the first row
        fig.text(.5, 1.050, "Where algae-CLIP confuses taxa — %d-shot (fine-tuned)" % K,
                 ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=INK)
        fig.text(.5, 1.014, "the %d most frequent confusions; left = crop, right = occlusion "
                 "saliency toward the wrong taxon; n = crops confused this way" % NPAIR,
                 ha="center", va="bottom", fontsize=7, color=MUTE)
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(OUT, f"misclass_panel_k{K}.{ext}"),
                        dpi=400, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"  saved misclass_panel_k{K}.png / .pdf")

        # full confusion table for the caption
        with open(os.path.join(OUT, f"confusions_k{K}.txt"), "w", encoding="utf-8") as fh:
            fh.write(f"algae-CLIP v2, fine-tuned, K={K}, seed {SEED}\n")
            fh.write(f"{n_err}/{n_tot} errors, accuracy {1 - n_err / n_tot:.3f}\n\n")
            for (t, p) in sorted(errors, key=lambda k: -len(errors[k])):
                fh.write(f"{t:<26} -> {p:<26} {len(errors[(t,p)])}\n")
    print("MISCLASS_V3_DONE")


if __name__ == "__main__":
    main()
