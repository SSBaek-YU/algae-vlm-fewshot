# -*- coding: utf-8 -*-
"""Per-taxon accuracy radars for algae-CLIP v2, in the six scenarios of the identification
panel, at K = 5 and K = 30.

Everything is derived from percrop_preds_v2.json -- the same file the identification panel
reads, whose accuracies were asserted crop-for-crop against vlcls_seedcurve_v2.json.  Figure
and table therefore cannot disagree.

The three text-only scenarios use no support images and no training, so they are identical
for every K; they are written once, without a K suffix.

Outputs (reports/mmfsod/figures/vlcls_v2/radar_v2/)
    radar_zs_short.png / radar_zs_rich.png / radar_zs_disc.png     zero-shot, K-independent
    radar_few_shot_k{5,30}.png / radar_rich_fs_k{5,30}.png / radar_disc_fs_k{5,30}.png
    radar_ALL_k{5,30}.png        six scenarios overlaid on one radar
    radar_grid_k{5,30}.png       2 x 3 small multiples, one panel per scenario
    radar_k5_vs_k30.png          the two overlays side by side, one page
"""
import os, json
os.environ["PYTHONUTF8"] = "1"
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system"
SCR = os.path.join(ROOT, "data", "vlcls_v2")
PRED = os.path.join(SCR, "percrop_preds_v2.json")
OUT = os.path.join(ROOT, "reports", "mmfsod", "figures", "vlcls_v2", "radar_v2")
SEED = 42
KS = (5, 30)

plt.rcParams["font.family"] = "DejaVu Sans"
INK, MUTE = "#1b2a4a", "#6b7280"
CYC, DTC = "#2b6cb0", "#c9772f"

ORDER = ["Microcystis aeruginosa", "Microcystis wesenbergii", "Aphanizomenon",
         "Achnanthidium", "Aulacoseira", "Craticula", "Cyclotella", "Discostella",
         "Fragilaria", "Melosira", "Planothidium"]
SHORT = {"Microcystis aeruginosa": "M. aeruginosa", "Microcystis wesenbergii": "M. wesenbergii"}
COLc = {c: (CYC if i < 3 else DTC) for i, c in enumerate(ORDER)}
# same three-letter codes as the identification panel, so the two figures share one key
CODE = {"Microcystis aeruginosa": "Mae", "Microcystis wesenbergii": "Mwe",
        "Aphanizomenon": "Aph", "Achnanthidium": "Ach", "Aulacoseira": "Aul",
        "Craticula": "Cra", "Cyclotella": "Cyc", "Discostella": "Dis",
        "Fragilaria": "Fra", "Melosira": "Mel", "Planothidium": "Pla"}

# the six scenarios of the identification panel, in the same order
ZS = ("zs_short", "zs_rich", "zs_disc")
FS = ("few_shot", "rich_fs", "disc_fs")
SCEN = ZS + FS
# simple_fs (images + short text) completes the images x text matrix but is left out of the
# six-scenario figures, which mirror the identification panel
ALL_SCEN = SCEN + ("simple_fs",)
LAB = {"zs_short": "Text only · short",
       "zs_rich": "Text only · rich",
       "zs_disc": "Text only · discriminative",
       "few_shot": "%d-shot · images only",
       "simple_fs": "%d-shot · images + short",
       "rich_fs": "%d-shot · images + rich",
       "disc_fs": "%d-shot · images + discriminative"}
# grey ramp for the text-only family, saturated hues for the few-shot family
COL = {"zs_short": "#b0b8c1", "zs_rich": "#7f8c9b", "zs_disc": "#4a5866",
       "few_shot": "#2b6cb0", "simple_fs": "#e08a1e", "rich_fs": "#c0392b",
       "disc_fs": "#6b3fa0"}


def label_of(scen, K):
    return LAB[scen] % K if "%d" in LAB[scen] else LAB[scen]


def accuracies(cell):
    """{scenario: [per-taxon accuracy in ORDER]}"""
    out = {}
    for s in ALL_SCEN:
        out[s] = [float(np.mean([p == c for _, p, _ in cell[s][c]])) for c in ORDER]
    return out


N = len(ORDER)
ANG = np.linspace(0, 2 * np.pi, N, endpoint=False)
ANGC = np.concatenate([ANG, ANG[:1]])


def style(ax, labelsize=8.0, rlabelsize=7.5, pad=1.17, codes=False):
    """codes=True labels the axes with the three-letter taxon codes, so that many small
    radars stay legible at page width; the key is printed once per figure."""
    ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1); ax.set_ylim(0, 1)
    ax.set_rgrids([.2, .4, .6, .8, 1.], labels=[".2", ".4", ".6", ".8", "1"],
                  angle=90, fontsize=rlabelsize, color="#666")
    ax.set_xticks(ANG); ax.set_xticklabels([])
    ax.grid(color="#c8ccd2", lw=.8); ax.spines["polar"].set_color("#c8ccd2")
    for a, c in zip(ANG, ORDER):
        ha = "center"
        if 0.05 < a < np.pi - 0.05: ha = "left"
        elif np.pi + 0.05 < a < 2 * np.pi - 0.05: ha = "right"
        ax.text(a, pad, CODE[c] if codes else SHORT.get(c, c), ha=ha, va="center",
                fontsize=labelsize, fontstyle="italic", color=COLc[c])


def means(v):
    return float(np.mean(v)), float(np.mean(v[:3])), float(np.mean(v[3:]))


def single(scen, vals, K, fname):
    v = np.concatenate([vals, vals[:1]]); col = COL[scen]
    fig = plt.figure(figsize=(6.6, 6.6)); ax = fig.add_subplot(111, polar=True)
    fig.subplots_adjust(left=.10, right=.90, top=.88, bottom=.10); style(ax)
    ax.plot(ANGC, v, color=col, lw=2.2); ax.fill(ANGC, v, color=col, alpha=.30)
    fig.text(.035, .965, "Classification accuracy (algae-CLIP)", ha="left", va="top",
             fontsize=12.5, fontweight="bold", color=INK)
    a, cy, di = means(vals)
    fig.text(.035, .925, "all 11 %.3f   ·   cyanobacteria %.3f   ·   diatoms %.3f" % (a, cy, di),
             ha="left", va="top", fontsize=9, color=MUTE)
    fig.text(.965, .035, label_of(scen, K), ha="right", va="bottom",
             fontsize=11.5, fontweight="bold", color=col)
    fig.savefig(os.path.join(OUT, fname), dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def overlay(acc, K, fname):
    fig = plt.figure(figsize=(8.4, 9.9)); ax = fig.add_subplot(111, polar=True)
    fig.subplots_adjust(left=.10, right=.90, top=.86, bottom=.22); style(ax)
    for s in SCEN:
        v = np.concatenate([acc[s], acc[s][:1]])
        # only the weakest text-only curve gets a fill; six stacked fills would muddy the plot
        ax.plot(ANGC, v, color=COL[s], lw=2.0, label=label_of(s, K),
                ls="--" if s in ZS else "-", zorder=2 if s in ZS else 3)
        if s == "zs_short": ax.fill(ANGC, v, color=COL[s], alpha=.16, zorder=1)
    fig.text(.035, .975, "algae-CLIP classification accuracy across the six scenarios (%d-shot)"
             % K, ha="left", va="top", fontsize=12.5, fontweight="bold", color=INK)
    fig.text(.035, .940, "dashed = text only (no support images, identical at every K)   ·   "
             "solid = %d support images per taxon" % K,
             ha="left", va="top", fontsize=8.8, color=MUTE)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=9, frameon=False)
    fig.savefig(os.path.join(OUT, fname), dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def grid(acc, K, fname):
    fig = plt.figure(figsize=(15.0, 11.4))
    fig.subplots_adjust(left=.05, right=.97, top=.80, bottom=.05, wspace=.62, hspace=.90)
    for i, s in enumerate(SCEN):
        ax = fig.add_subplot(2, 3, i + 1, polar=True); style(ax, labelsize=7.2,
                                                            rlabelsize=6.5, pad=1.15)
        v = np.concatenate([acc[s], acc[s][:1]])
        ax.plot(ANGC, v, color=COL[s], lw=2.0); ax.fill(ANGC, v, color=COL[s], alpha=.30)
        a, cy, di = means(acc[s])
        # title above the topmost taxon label, not on top of it
        ax.text(0.5, 1.24, label_of(s, K), transform=ax.transAxes, ha="center", va="bottom",
                fontsize=11, fontweight="bold", color=COL[s])
        ax.text(0.5, -0.16, "all 11 %.3f   cyano %.3f   diatom %.3f" % (a, cy, di),
                transform=ax.transAxes, ha="center", va="top", fontsize=8.2, color=MUTE)
    fig.text(.02, .980, "algae-CLIP per-taxon accuracy, six scenarios (%d-shot)" % K,
             ha="left", va="top", fontsize=14, fontweight="bold", color=INK)
    fig.text(.02, .952, "top row: text only, no support images (identical at every K)   ·   "
             "bottom row: %d support images per taxon" % K,
             ha="left", va="top", fontsize=9.5, color=MUTE)
    fig.savefig(os.path.join(OUT, fname), dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def matrix(accs, fname):
    """One figure for the whole design: rows = how many support images, columns = which text.

    This replaces the separate per-K grids, whose top row (text only, no support images) was
    necessarily identical and therefore printed twice.  The top-left cell -- no images and no
    text -- does not exist and carries the taxon-code key instead.
    """
    COLS = [(None, "no text"), ("short", "+ short text"),
            ("rich", "+ rich text"), ("disc", "+ discriminative text")]
    ROWS_ = [(0, "0 support\nimages\n(zero-shot)")] + \
            [(K, "%d support\nimages" % K) for K in KS]
    # (row K, column text) -> scenario key;  None = empty cell
    def scen_of(K, txt):
        if K == 0:
            return {"short": "zs_short", "rich": "zs_rich", "disc": "zs_disc"}.get(txt)
        return {None: "few_shot", "short": "simple_fs",
                "rich": "rich_fs", "disc": "disc_fs"}[txt]

    # built at final print size (~25 x 21 cm, landscape full page) so that the point sizes
    # below are the ones the reader actually gets -- a figure drawn oversize and scaled down
    # in the manuscript would land at 3-4 pt
    fig = plt.figure(figsize=(9.9, 8.3))
    L, R, T, B = .150, .985, .840, .040
    fig.subplots_adjust(left=L, right=R, top=T, bottom=B, wspace=.46, hspace=.56)
    for r, (K, rlab) in enumerate(ROWS_):
        for c, (txt, clab) in enumerate(COLS):
            s = scen_of(K, txt)
            if s is None: continue
            ax = fig.add_subplot(3, 4, r * 4 + c + 1, polar=True)
            style(ax, labelsize=6.6, rlabelsize=5.6, pad=1.22, codes=True)
            v = np.concatenate([accs[K or KS[0]][s], accs[K or KS[0]][s][:1]])
            col = COL[s]
            ax.plot(ANGC, v, color=col, lw=1.9); ax.fill(ANGC, v, color=col, alpha=.30)
            a = means(accs[K or KS[0]][s])[0]
            ax.text(0.5, -0.19, "all 11 = %.3f" % a, transform=ax.transAxes,
                    ha="center", va="top", fontsize=8.4, fontweight="bold", color=col)
    # row and column headings
    cw = (R - L) / 4
    for c, (_, clab) in enumerate(COLS):
        fig.text(L + (c + .5) * cw, T + .050, clab, ha="center", va="center",
                 fontsize=10.5, fontweight="bold", color=INK)
    rh = (T - B) / 3
    for r, (_, rlab) in enumerate(ROWS_):
        fig.text(L - .080, T - (r + .5) * rh, rlab, ha="center", va="center",
                 fontsize=9.8, fontweight="bold", color=INK, linespacing=1.5)
    fig.text(.012, .982, "algae-CLIP per-taxon accuracy: support images × morphological text",
             ha="left", va="top", fontsize=13, fontweight="bold", color=INK)
    fig.text(.012, .952,
             "the top row uses no support images, so it is the same at every K — "
             "reading down a column shows what images add, reading across a row what text adds",
             ha="left", va="top", fontsize=8.2, color=MUTE)
    # taxon-code key in the empty top-left cell (blue = cyanobacteria, orange = diatoms)
    fig.text(L + .016, T - .044, "taxon codes", ha="left", va="top",
             fontsize=8.2, fontweight="bold", color=INK)
    for i, c in enumerate(ORDER):
        fig.text(L + .016, T - .068 - i * .0175, "%s  %s" % (CODE[c], SHORT.get(c, c)),
                 ha="left", va="top", fontsize=7.0, color=COLc[c], fontstyle="italic")
    for ext in ("png", "pdf"):                     # vector copy for the manuscript
        fig.savefig(os.path.join(OUT, fname.replace(".png", "." + ext)),
                    dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def compare(accs, fname):
    """the two overlays side by side, for a single-page K = 5 vs K = 30 comparison"""
    fig = plt.figure(figsize=(13.6, 8.4))
    fig.subplots_adjust(left=.06, right=.94, top=.76, bottom=.15, wspace=.55)
    for j, K in enumerate(KS):
        ax = fig.add_subplot(1, 2, j + 1, polar=True); style(ax, labelsize=7.6, rlabelsize=7.0,
                                                            pad=1.15)
        for s in SCEN:
            v = np.concatenate([accs[K][s], accs[K][s][:1]])
            ax.plot(ANGC, v, color=COL[s], lw=1.9, label=label_of(s, K) if j == 0 else None,
                    ls="--" if s in ZS else "-", zorder=2 if s in ZS else 3)
            if s == "zs_short": ax.fill(ANGC, v, color=COL[s], alpha=.16, zorder=1)
        a = means(accs[K]["few_shot"])[0]
        ax.text(0.5, 1.26, "%d support images per taxon   (images only: %.3f)" % (K, a),
                transform=ax.transAxes, ha="center", va="bottom",
                fontsize=12, fontweight="bold", color=INK)
    fig.text(.02, .980, "algae-CLIP: what a handful of support images buys over text alone",
             ha="left", va="top", fontsize=14, fontweight="bold", color=INK)
    fig.text(.02, .950, "dashed = text only (no support images, identical in both panels)   ·   "
             "solid = few-shot", ha="left", va="top", fontsize=9.5, color=MUTE)
    h, l = fig.axes[0].get_legend_handles_labels()
    l = [x.replace("5-shot", "K-shot") for x in l]
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=9.5, frameon=False,
               bbox_to_anchor=(0.5, 0.01))
    fig.savefig(os.path.join(OUT, fname), dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    allpred = json.load(open(PRED, encoding="utf-8"))
    os.makedirs(OUT, exist_ok=True)
    accs = {}
    for K in KS:
        key = f"{K}|{SEED}"
        if key not in allpred:
            raise SystemExit(f"{key} not in {PRED}; run percrop_preds_v2.py first")
        accs[K] = accuracies(allpred[key])

    # the zero-shot rows must be K-independent -- assert it rather than assume it
    for s in ZS:
        if not np.allclose(accs[KS[0]][s], accs[KS[1]][s]):
            raise SystemExit(f"{s} differs between K values; predictions are inconsistent")
    for s in ZS:
        single(s, accs[KS[0]][s], None, f"radar_{s}.png")
    for K in KS:
        for s in FS:
            single(s, accs[K][s], K, f"radar_{s}_k{K}.png")
        overlay(accs[K], K, f"radar_ALL_k{K}.png")
        grid(accs[K], K, f"radar_grid_k{K}.png")
    compare(accs, "radar_k5_vs_k30.png")
    matrix(accs, "radar_matrix.png")

    print("radars ->", OUT)
    hdr = "%-34s %7s %7s %7s" % ("scenario", "all 11", "cyano3", "diatom8")
    for K in KS:
        print(f"\n-- K = {K} --\n{hdr}")
        for s in SCEN:
            a, cy, di = means(accs[K][s])
            print("%-34s %7.3f %7.3f %7.3f" % (label_of(s, K), a, cy, di))


if __name__ == "__main__":
    main()
