# -*- coding: utf-8 -*-
"""Image XAI for algae-CLIP v2 on CORRECTLY identified crops — the counterpart to
xai_misclass_v3.py, at K = 5 and K = 30.

The v2 script (xai_image_v2.py) had the same two defects the misclassification panel had:
it used frozen prototypes rather than the fine-tuned model the manuscript reports, and it
picked examples by highest own-class similarity without ever checking that the crop is in
fact classified correctly.  Here every crop shown is verified correct under the reported
model, and the fine-tuning is the same code path as percrop_preds_v2.py, asserted against
percrop_preds_v2.json before anything is drawn.

Two panels per K:

  xai_correct_panel_k<K>      one confidently correct crop per taxon (all 11), saliency
                              toward the taxon's own anchor — what the model uses when it
                              succeeds.
  xai_correct_vs_wrong_k<K>   for the taxa that dominate the confusion table, a correct crop
                              beside a confused one, saliency toward the anchor the model
                              actually moved to.  Read across a row: the same taxon, right
                              and wrong, and where attention went in each case.

Usage:  python xai_image_v3.py [K ...]        default: 5 30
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
KS = [int(a) for a in sys.argv[1:]] or [5, 30]
NROWS_CONTRAST = 4                      # confusion pairs in the correct-vs-wrong panel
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

        correct = collections.defaultdict(list)     # class -> [(prob, path)]
        errors = collections.defaultdict(list)      # (true, pred) -> [(margin, path)]
        mismatch = 0
        cell = ref.get(f"{K}|{SEED}", {}).get("few_shot", {})
        for ci, c in enumerate(classes):
            e = emb([Image.open(p).convert("RGB") for p in test_paths[c]], vis)
            pr = (30.0 * (e @ W.t())).softmax(1); idx = pr.argmax(1)
            archived = {os.path.basename(fn): q for fn, q, _ in cell.get(c, [])}
            for j, path in enumerate(test_paths[c]):
                pred = classes[int(idx[j])]
                if archived and archived.get(os.path.basename(path)) != pred: mismatch += 1
                if pred == c:
                    correct[c].append((float(pr[j, ci]), path))
                else:
                    errors[(c, pred)].append((float(pr[j, idx[j]] - pr[j, ci]), path))
        n_err = sum(len(v) for v in errors.values())
        n_tot = sum(len(v) for v in test_paths.values())
        print(f"K={K}: accuracy {1 - n_err / n_tot:.3f}, mismatches vs archive: {mismatch}")
        if mismatch:
            print("  !! did not reproduce percrop_preds_v2.json — not drawing"); continue

        @torch.no_grad()
        def occ(pil, wvec):
            """-> (normalised heat, absolute maximum cosine drop)

            The absolute drop matters: when the model is saturated (p = 1.00) occluding any
            single patch changes almost nothing, and per-map normalisation then stretches
            pure noise to full colour range.  Returning the magnitude lets the caller reject
            those crops instead of printing a heatmap that points at background debris."""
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
            heat = np.clip(heat, 0, None); dmax = float(heat.max())
            if dmax > 0: heat = heat / dmax
            return cv2.resize(heat, (Wd, H), interpolation=cv2.INTER_CUBIC), dmax

        MIN_DROP = 0.010          # below this the saliency map carries no usable signal

        def pick_correct(c, wvec, ncand=6):
            """most confident correct crop whose saliency is actually localised"""
            cands = sorted(correct[c], reverse=True)[:ncand]
            best = None
            for prob, path in cands:
                heat, dmax = occ(Image.open(path).convert("RGB"), wvec)
                if best is None or dmax > best[0]: best = (dmax, prob, path, heat)
                if dmax >= MIN_DROP: return best[0], prob, path, heat
            return best

        def draw(ax_img, ax_heat, path, top, bottom, col, heat=None, wvec=None):
            pil = Image.open(path).convert("RGB")
            if heat is None: heat, _ = occ(pil, wvec)
            ax_img.imshow(pil); ax_img.set_xticks([]); ax_img.set_yticks([])
            ax_img.set_title(top, fontsize=7.6, color=col, fontweight="bold",
                             style="italic", pad=3)
            ax_heat.imshow(pil); ax_heat.imshow(heat, cmap="jet", alpha=.5)
            ax_heat.set_xticks([]); ax_heat.set_yticks([])
            ax_heat.set_title(bottom, fontsize=7.6, color=col, fontweight="bold", pad=3)

        # ---------- panel 1: one confidently correct crop per taxon ----------------------
        ncol, nrow = 3, (len(ORDER) + 2) // 3      # 3 pairs per row keeps it to one page
        fig, axes = plt.subplots(nrow, ncol * 2, figsize=(7.1, 1.32 * nrow))
        axes = np.atleast_2d(axes)
        for i, c in enumerate(ORDER):
            r, c0 = i // ncol, (i % ncol) * 2
            dmax, prob, path, heat = pick_correct(c, W[classes.index(c)])
            draw(axes[r, c0], axes[r, c0 + 1], path,
                 SHORT.get(c, c), "p=%.2f  Δ=%.3f" % (prob, dmax), GREEN, heat=heat)
        for j in range(len(ORDER), nrow * ncol):
            r, c0 = j // ncol, (j % ncol) * 2
            axes[r, c0].axis("off"); axes[r, c0 + 1].axis("off")
        plt.tight_layout()
        fig.text(.5, 1.048, "What algae-CLIP uses when it is right — %d-shot (fine-tuned)" % K,
                 ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=INK)
        fig.text(.5, 1.013, "a confidently correct crop of each taxon; left = crop, right = "
                 "occlusion saliency toward its own anchor.  p = predicted probability, "
                 "Δ = largest cosine drop under occlusion",
                 ha="center", va="bottom", fontsize=7, color=MUTE)
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(OUT, f"xai_correct_panel_k{K}.{ext}"),
                        dpi=400, bbox_inches="tight", facecolor="white")
        plt.close(fig); print(f"  saved xai_correct_panel_k{K}")

        # ---------- panel 2: correct beside confused, same taxon -------------------------
        pairs = sorted(errors, key=lambda k: -len(errors[k]))[:NROWS_CONTRAST]
        fig, axes = plt.subplots(len(pairs), 4, figsize=(7.1, 1.95 * len(pairs)))
        axes = np.atleast_2d(axes)
        for r, (t, p) in enumerate(pairs):
            dmax, prob, cpath, heat = pick_correct(t, W[classes.index(t)])
            draw(axes[r, 0], axes[r, 1], cpath, "%s — correct" % SHORT.get(t, t),
                 "→ %s  p=%.2f" % (SHORT.get(t, t), prob), GREEN, heat=heat)
            margin, wpath = max(errors[(t, p)])
            draw(axes[r, 2], axes[r, 3], wpath, "%s — confused" % SHORT.get(t, t),
                 "→ %s  (n=%d)" % (SHORT.get(p, p), len(errors[(t, p)])), RED,
                 wvec=W[classes.index(p)])
        plt.tight_layout()
        fig.text(.5, 1.048, "Right and wrong on the same taxon — %d-shot (fine-tuned)" % K,
                 ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=INK)
        fig.text(.5, 1.013, "left pair = a correctly identified crop, saliency toward its own "
                 "anchor;  right pair = a crop from the taxon's most frequent confusion, "
                 "saliency toward the wrong anchor",
                 ha="center", va="bottom", fontsize=7, color=MUTE)
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(OUT, f"xai_correct_vs_wrong_k{K}.{ext}"),
                        dpi=400, bbox_inches="tight", facecolor="white")
        plt.close(fig); print(f"  saved xai_correct_vs_wrong_k{K}")
    print("XAI_IMAGE_V3_DONE")


if __name__ == "__main__":
    main()
