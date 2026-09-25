# -*- coding: utf-8 -*-
"""One-page qualitative identification panel (algae-CLIP v2).

All eleven novel taxa on a single page.  Each taxon card shows one or more test crops and,
beneath them, the outcome of every learning scenario for those exact crops:

    green check       -> identified correctly
    red 3-letter code -> misidentified, the code naming what it was mistaken for

so the reader sees, on one page, that text alone (zero-shot) fails on most crops while the
same crops are recovered once a handful of support images is available -- and *what* the
text-only model mistakes each taxon for.

Reads percrop_preds_v2.json (written by percrop_preds_v2.py, whose accuracies are asserted
against vlcls_seedcurve_v2.json), so this figure cannot disagree with the tables.

Usage:  python build_ident_panel_v2.py [K] [layout]
        K      = 5 (default) or 30
        layout = "large"   1 crop per taxon, 4 x 3 cards   (~17 x 23 cm, portrait page)
                 "compact" 2 crops per taxon, 4 x 3 cards  (~21 x 21 cm, full page)
"""
import os, sys, json, collections
os.environ["PYTHONUTF8"] = "1"
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system"
SCR = os.path.join(ROOT, "data", "vlcls_v2")
DS = os.path.join(SCR, "vlcls_ds_v2", "novel", "test")
PRED = os.path.join(SCR, "percrop_preds_v2.json")
OUT = os.path.join(ROOT, "reports", "mmfsod", "figures", "vlcls_v2")

K = int(sys.argv[1]) if len(sys.argv) > 1 else 5
LAYOUT = sys.argv[2] if len(sys.argv) > 2 else "large"
SEED = 42
# every K listed here is shown the SAME crops, so the figures compare specimen by specimen
ANCHOR_KS = tuple(int(x) for x in os.environ.get("PANEL_ANCHOR_KS", "5,30").split(","))

# layout -> (crops per taxon, cards per row, crop side in inches, text line pitch)
GEOM = {"large":   dict(ncrop=1, ncol=4, img=1.10, line=0.160),
        "compact": dict(ncrop=2, ncol=4, img=0.74, line=0.158)}[LAYOUT]
NCROP, NCOL, IMG, LINE = GEOM["ncrop"], GEOM["ncol"], GEOM["img"], GEOM["line"]

plt.rcParams["font.family"] = "DejaVu Sans"
GREEN, RED, INK, MUTE = "#177245", "#c0392b", "#1b2a4a", "#6b7280"
CYC, DTC = "#2b6cb0", "#c9772f"

ORDER = ["Microcystis aeruginosa", "Microcystis wesenbergii", "Aphanizomenon",
         "Achnanthidium", "Aulacoseira", "Craticula", "Cyclotella", "Discostella",
         "Fragilaria", "Melosira", "Planothidium"]
CODE = {"Microcystis aeruginosa": "Mae", "Microcystis wesenbergii": "Mwe",
        "Aphanizomenon": "Aph", "Achnanthidium": "Ach", "Aulacoseira": "Aul",
        "Craticula": "Cra", "Cyclotella": "Cyc", "Discostella": "Dis",
        "Fragilaria": "Fra", "Melosira": "Mel", "Planothidium": "Pla"}

# scenario rows, top to bottom; the blank entry draws the rule between the two blocks
ROWS = [("zs_short",  "text only \u00b7 short"),
        ("zs_rich",   "text only \u00b7 rich"),
        ("zs_disc",   "text only \u00b7 discriminative"),
        ("few_shot",  "%d-shot \u00b7 images only" % K),
        ("rich_fs",   "%d-shot \u00b7 images + rich" % K),
        ("disc_fs",   "%d-shot \u00b7 images + discrim." % K)]
NROW = len(ROWS)
SPLIT = 3                                   # rule drawn above this row index


def pick_crops(cells, c):
    """Pick NCROP crops whose scenario outcome pattern is the most frequent for this taxon.

    `cells` is the list of per-K prediction blocks the selection must agree on.  The outcome
    pattern is built by concatenating the scenarios of *every* K in ANCHOR_KS, so the same
    crops are chosen no matter which K is being drawn -- the K=5 and K=30 figures then show
    the identical specimens and can be compared row by row.

    Deterministic and not hand-picked: the crops shown are the *typical* ones (modal outcome
    pattern), restricted to a near-square field of view so they stay recognisable when the
    figure is printed.
    """
    by_file = {}                      # predictions of the K actually being drawn
    for scen, _ in ROWS:
        for fn, pred, prob in cells[0][scen][c]:
            by_file.setdefault(fn, {})[scen] = (pred, prob)
    joint = {fn: [] for fn in by_file}   # correct/incorrect across every anchored K
    for cl in cells:
        for scen, _ in ROWS:
            for fn, pred, _ in cl[scen][c]:
                if fn in joint: joint[fn].append(pred == c)
    shapes = {}
    for fn in by_file:
        with Image.open(os.path.join(DS, c, fn)) as im:
            w, h = im.size
        shapes[fn] = max(w / h, h / w)
    ok = [fn for fn in by_file if shapes[fn] <= 1.8] or list(by_file)
    pattern = {fn: tuple(joint[fn]) for fn in ok}
    freq = collections.Counter(pattern.values())
    ranked = sorted(ok, key=lambda fn: (-freq[pattern[fn]], shapes[fn], fn))
    out, seen = [], set()
    for fn in ranked:                      # prefer distinct patterns among the typical ones
        if pattern[fn] in seen: continue
        seen.add(pattern[fn]); out.append(fn)
        if len(out) == NCROP: break
    for fn in ranked:                      # top up if fewer distinct patterns exist
        if len(out) == NCROP: break
        if fn not in out: out.append(fn)
    return out, by_file


def main():
    allpred = json.load(open(PRED, encoding="utf-8"))
    key = f"{K}|{SEED}"
    if key not in allpred:
        raise SystemExit(f"{key} not in {PRED}; run percrop_preds_v2.py first")
    cell = allpred[key]
    # the K being drawn first, then the other anchors -- so every K shows the same crops
    cells = [cell] + [allpred[f"{k}|{SEED}"] for k in ANCHOR_KS
                      if k != K and f"{k}|{SEED}" in allpred]
    missing = [k for k in ANCHOR_KS if f"{k}|{SEED}" not in allpred]
    if missing:
        print("  warning: anchor K %s missing from predictions; crops may differ between "
              "figures" % missing)

    ngrid = int(np.ceil(len(ORDER) / NCOL))
    # ---- geometry, inches ---------------------------------------------------
    LAB_W = 1.80                        # shared scenario-label column, once per grid row
    GAPI = 0.10                         # gap between crops inside a card
    CARD_W = NCROP * IMG + (NCROP - 1) * GAPI
    HEAD = 0.24                         # taxon name band
    CARD_H = HEAD + IMG + 0.09 + NROW * LINE + 0.10
    GAPX, GAPY = 0.24, 0.18
    MARG_L, MARG_R, MARG_T, MARG_B = 0.10, 0.10, 1.14, 0.30

    FW = MARG_L + LAB_W + NCOL * CARD_W + (NCOL - 1) * GAPX + MARG_R
    FH = MARG_B + ngrid * CARD_H + (ngrid - 1) * GAPY + MARG_T
    fig = plt.figure(figsize=(FW, FH))
    fx, fy = lambda v: v / FW, lambda v: v / FH
    rend = fig.canvas.get_renderer()

    def fit_text(x, y, s, size, avail, **kw):
        """place text, shrinking the font until it fits `avail` inches -- no clipped labels"""
        t = fig.text(x, y, s, fontsize=size, **kw)
        while size > 5.0 and t.get_window_extent(renderer=rend).width / fig.dpi > avail:
            size -= 0.2; t.set_fontsize(size)
        return t

    def card_x(gc):
        return MARG_L + LAB_W + gc * (CARD_W + GAPX)

    for i, c in enumerate(ORDER):
        gr, gc = divmod(i, NCOL)
        x0 = card_x(gc)
        ytop = FH - MARG_T - gr * (CARD_H + GAPY)
        crops, by_file = pick_crops(cells, c)
        col = CYC if i < 3 else DTC

        name = c.replace("Microcystis ", "M. ")
        fig.text(fx(x0), fy(ytop - 0.09), name, ha="left", va="center",
                 fontsize=9.0, fontweight="bold", fontstyle="italic", color=col)
        fig.add_artist(plt.Line2D([fx(x0), fx(x0 + CARD_W)], [fy(ytop - 0.175)] * 2,
                                  color=col, lw=1.1, alpha=.6))

        img_y = ytop - HEAD - IMG
        for k, fn in enumerate(crops):
            cx = x0 + k * (IMG + GAPI)
            ax = fig.add_axes([fx(cx), fy(img_y), fx(IMG), fy(IMG)])
            ax.imshow(np.asarray(Image.open(os.path.join(DS, c, fn)).convert("RGB")))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values(): sp.set_edgecolor("#9aa3ad"); sp.set_linewidth(.7)

        for ri, (scen, lab) in enumerate(ROWS):
            ty = img_y - 0.11 - ri * LINE - LINE / 2
            if ri == SPLIT:
                fig.add_artist(plt.Line2D([fx(x0), fx(x0 + CARD_W)],
                                          [fy(ty + LINE / 2 + 0.022)] * 2,
                                          color="#c8ccd2", lw=.8))
            if gc == 0:                                     # labels once per grid row
                fig.text(fx(MARG_L + LAB_W - 0.10), fy(ty), lab, ha="right", va="center",
                         fontsize=8.0, fontweight="bold" if ri >= SPLIT else "normal",
                         color=INK if ri >= SPLIT else MUTE)
            for k, fn in enumerate(crops):
                pred, prob = by_file[fn][scen]
                cx = x0 + k * (IMG + GAPI) + IMG / 2
                ok = pred == c
                fig.text(fx(cx - 0.015), fy(ty), "\u2713" if ok else CODE[pred],
                         ha="right", va="center", fontsize=9.4 if ok else 8.0,
                         fontweight="bold", color=GREEN if ok else RED)
                fig.text(fx(cx + 0.035), fy(ty), "%.2f" % prob, ha="left", va="center",
                         fontsize=7.0, color=MUTE)

    # ---- summary box in the unused card slot --------------------------------
    used = len(ORDER) % NCOL
    if used:
        gr, gc = (len(ORDER) - 1) // NCOL, used
        x0 = card_x(gc); ytop = FH - MARG_T - gr * (CARD_H + GAPY)
        acc = {}
        for scen, _ in ROWS:
            per = [float(np.mean([p == c for _, p, _ in cell[scen][c]])) for c in ORDER]
            acc[scen] = (float(np.mean(per)), float(np.mean(per[:3])), float(np.mean(per[3:])))
        fig.text(fx(x0), fy(ytop - 0.09), "mean accuracy", ha="left", va="center",
                 fontsize=9.0, fontweight="bold", color=INK)
        fig.add_artist(plt.Line2D([fx(x0), fx(x0 + CARD_W)], [fy(ytop - 0.175)] * 2,
                                  color=INK, lw=1.1, alpha=.6))
        base = ytop - HEAD - IMG - 0.11
        colx = [x0 + CARD_W * f for f in (0.32, 0.66, 1.00)]
        for j, (lab, cc) in enumerate((("all\n11", INK), ("cyano\n3", CYC), ("diatom\n8", DTC))):
            fig.text(fx(colx[j]), fy(base + LINE * 0.80), lab, linespacing=1.0,
                     ha="right", va="center", fontsize=6.2, fontweight="bold", color=cc)
        for ri, (scen, _) in enumerate(ROWS):
            ty = base - ri * LINE - LINE / 2
            if ri == SPLIT:
                fig.add_artist(plt.Line2D([fx(x0), fx(x0 + CARD_W)],
                                          [fy(ty + LINE / 2 + 0.022)] * 2,
                                          color="#c8ccd2", lw=.8))
            for j, cc in enumerate((INK, CYC, DTC)):
                fig.text(fx(colx[j]), fy(ty), "%.2f" % acc[scen][j],
                         ha="right", va="center", fontsize=7.4,
                         fontweight="bold" if ri >= SPLIT else "normal", color=cc)

    # ---- title and legend ---------------------------------------------------
    AVAIL = FW - MARG_L - MARG_R
    fit_text(fx(MARG_L), 1 - fy(0.26),
             "algae-CLIP identification of the eleven novel taxa (%d-shot)" % K,
             12.5, AVAIL, ha="left", va="center", fontweight="bold", color=INK)
    fit_text(fx(MARG_L), 1 - fy(0.47),
             "the same crop under six scenarios   \u00b7   \u2713 correct   \u00b7   "
             "red three-letter code = the taxon it was mistaken for   \u00b7   "
             "grey number = predicted probability",
             8.0, AVAIL, ha="left", va="center", color=INK)
    fit_text(fx(MARG_L), 1 - fy(0.66),
             "Cyanobacteria  " + "   ".join("%s %s" % (CODE[c], c.replace("Microcystis ", "M. "))
                                            for c in ORDER[:3]),
             7.4, AVAIL, ha="left", va="center", color=CYC, fontstyle="italic")
    fit_text(fx(MARG_L), 1 - fy(0.79),
             "Diatoms  " + "   ".join("%s %s" % (CODE[c], c) for c in ORDER[3:7]),
             7.4, AVAIL, ha="left", va="center", color=DTC, fontstyle="italic")
    fit_text(fx(MARG_L + 0.47), 1 - fy(0.92),
             "   ".join("%s %s" % (CODE[c], c) for c in ORDER[7:]),
             7.4, AVAIL - 0.47, ha="left", va="center", color=DTC, fontstyle="italic")
    fit_text(1 - fx(MARG_R), fy(0.11),
             "support draw seed %d \u00b7 crops are the modal outcome pattern of each taxon across "
             "K = %s, not hand-picked, and are identical in every K panel"
             % (SEED, " and ".join(str(k) for k in ANCHOR_KS)),
             7.2, AVAIL, ha="right", va="center", color=MUTE)

    os.makedirs(OUT, exist_ok=True)
    stem = f"ident_panel_k{K}_{LAYOUT}"
    for ext in ("png", "pdf"):
        p = os.path.join(OUT, f"{stem}.{ext}")
        fig.savefig(p, dpi=400, facecolor="white")
        print("wrote", p)
    print("figure size %.1f x %.1f cm  (%d crops)" % (FW * 2.54, FH * 2.54, NCROP * len(ORDER)))
    plt.close(fig)


if __name__ == "__main__":
    main()
