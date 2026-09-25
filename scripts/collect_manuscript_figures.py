# -*- coding: utf-8 -*-
"""Assemble the manuscript figure set for algae-CLIP v2 into one clean folder.

Why this exists: the generation folders mix v1 and v2 output, and within v2 they mix figures
that were superseded (frozen-regime misclassification, the non-deterministic radars, the
single-draw text-gain bar chart) with the ones the manuscript actually uses.  Picking by hand
from those folders is how a v1 figure ends up in a v2 paper.

This script COPIES the current, verified files into reports/manuscript_v2/figures/ under
manuscript names, and writes MANIFEST.md recording where each came from and what produced it.
Nothing is generated here, so the copy can never disagree with the source -- but it can go
stale: after re-running any figure script, run this again.

    python collect_manuscript_figures.py
"""
import os, shutil, sys, datetime
os.environ["PYTHONUTF8"] = "1"

ROOT = r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system"
FIG = os.path.join(ROOT, "reports", "mmfsod", "figures")
DST = os.path.join(ROOT, "reports", "manuscript_v2", "figures")

# (manuscript name, source relative to FIG, what it shows, which script builds the source)
MAIN = [
    ("Fig1a_dataset_novel",   "vlcls_v2/species_montage_novel.png",
     "the 11 novel taxa, one representative crop each",        "build_species_montage_v3.py"),
    ("Fig1b_dataset_base",    "vlcls_v2/species_montage_base.png",
     "the 38 base genera used only for domain adaptation",     "build_species_montage_v3.py"),
    ("Fig2_shotcurve",        "vlcls_v2/shotcurve_seedband.png",
     "accuracy vs K, mean +/- 1 SD over 5 support draws",      "build_seedcurve_figs_v2.py"),
    ("Fig3_text_gain",        "vlcls_v2/text_gain_paired.png",
     "paired text gain over image-only, 95% CI",               "build_seedcurve_figs_v2.py"),
    ("Fig4_radar_matrix",     "vlcls_v2/radar_v2/radar_matrix.png",
     "per-taxon accuracy, support images x morphological text","build_radar_v2.py"),
    ("Fig5a_identification_k5",  "vlcls_v2/ident_panel_k5_compact.png",
     "per-crop outcome under six scenarios, 5-shot",           "build_ident_panel_v2.py"),
    ("Fig5b_identification_k30", "vlcls_v2/ident_panel_k30_compact.png",
     "the same crops, 30-shot",                                "build_ident_panel_v2.py"),
    ("Fig6a_xai_expression_type", "vlcls_xai_v2/text/expression_type_by_group.png",
     "image-text alignment gain per morphological category",   "xai_text_category_bygroup_v2.py"),
    ("Fig6b_xai_expression_heatmap", "vlcls_xai_v2/text/expression_type_heatmap.png",
     "the same, resolved per taxon",                           "xai_text_category_v2.py"),
    ("Fig7a_image_xai_k5",    "vlcls_xai_v2/image/xai_correct_vs_wrong_k5.png",
     "same taxon right and wrong, with saliency, 5-shot",      "xai_image_v3.py"),
    ("Fig7b_image_xai_k30",   "vlcls_xai_v2/image/xai_correct_vs_wrong_k30.png",
     "same taxon right and wrong, with saliency, 30-shot",     "xai_image_v3.py"),
    ("Fig8a_misclass_k5",     "vlcls_xai_v2/misclass/misclass_panel_k5.png",
     "8 most frequent confusions with saliency, 5-shot",       "xai_misclass_v3.py"),
    ("Fig8b_misclass_k30",    "vlcls_xai_v2/misclass/misclass_panel_k30.png",
     "8 most frequent confusions with saliency, 30-shot",      "xai_misclass_v3.py"),
]

# whole directories copied as supplementary sets
SUPP_DIRS = [
    ("S1_correct_saliency", None,
     "a verified-correct crop per taxon with saliency, both K", "xai_image_v3.py"),
    ("S2_image_to_text",   "vlcls_xai_v2/img2text",
     "clauses ranked by similarity to the crop, all 11 taxa",  "xai_img2text_v2.py"),
    ("S3_clause_importance", None,
     "clause-deletion importance for short / rich / discriminative", "xai_text_v2.py"),
    ("S4_expression_per_taxon", "vlcls_xai_v2/text/per_species",
     "expression-type response, per taxon",                    "xai_text_figs_all_v2.py"),
    ("S5_radar_per_scenario", "vlcls_v2/radar_v2",
     "single-scenario radars and the two overlays",            "build_radar_v2.py"),
    ("S6_identification_large", None,
     "one-crop-per-taxon identification panels, larger crops", "build_ident_panel_v2.py"),
]

# loose supplementary files that do not form a whole directory
SUPP_FILES = {
    "S1_correct_saliency": ["vlcls_xai_v2/image/xai_correct_panel_k5.png",
                            "vlcls_xai_v2/image/xai_correct_panel_k30.png"],
    "S3_clause_importance": ["vlcls_xai_v2/text/clause_importance_short.png",
                             "vlcls_xai_v2/text/clause_importance_rich.png",
                             "vlcls_xai_v2/text/clause_importance_discriminative.png"],
    "S6_identification_large": ["vlcls_v2/ident_panel_k5_large.png",
                                "vlcls_v2/ident_panel_k30_large.png"],
}

# numbers quoted in captions travel with the figures
DATA = [("confusions_k5.txt",  "vlcls_xai_v2/misclass/confusions_k5.txt"),
        ("confusions_k30.txt", "vlcls_xai_v2/misclass/confusions_k30.txt")]


def cp(src, dst):
    """copy with both extensions when a vector twin exists"""
    n = 0
    for ext in (".png", ".pdf"):
        s = os.path.splitext(src)[0] + ext
        if os.path.exists(s):
            shutil.copy2(s, os.path.splitext(dst)[0] + ext); n += 1
    if n == 0 and os.path.exists(src):
        shutil.copy2(src, dst); n = 1
    return n


def main():
    # Rebuild from scratch so that deletions propagate.  Clear the contents rather than the
    # directory itself: on Windows, Dropbox keeps a handle on the folder and rmtree of the
    # top level raises WinError 32 after it has already emptied it.
    if os.path.isdir(DST):
        for e in os.listdir(DST):
            p = os.path.join(DST, e)
            for _ in range(3):
                try:
                    shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
                    break
                except PermissionError:
                    import time; time.sleep(0.4)
    os.makedirs(DST, exist_ok=True)
    os.makedirs(os.path.join(DST, "supplementary"))
    os.makedirs(os.path.join(DST, "data"))
    rows, missing = [], []

    for name, rel, what, script in MAIN:
        src = os.path.join(FIG, rel)
        if not os.path.exists(src):
            missing.append(rel); continue
        n = cp(src, os.path.join(DST, name + ".png"))
        rows.append((name, rel, what, script, n))

    srows = []
    for name, reldir, what, script in SUPP_DIRS:
        out = os.path.join(DST, "supplementary", name); os.makedirs(out, exist_ok=True)
        cnt = 0
        if reldir:
            d = os.path.join(FIG, reldir)
            if not os.path.isdir(d):
                missing.append(reldir); continue
            for f in sorted(os.listdir(d)):
                p = os.path.join(d, f)
                if os.path.isfile(p) and not f.startswith("_"):
                    shutil.copy2(p, os.path.join(out, f)); cnt += 1
        for rel in SUPP_FILES.get(name, []):
            s = os.path.join(FIG, rel)
            if os.path.exists(s):
                cnt += cp(s, os.path.join(out, os.path.basename(rel)))
            else:
                missing.append(rel)
        srows.append((name, what, script, cnt))

    for name, rel in DATA:
        s = os.path.join(FIG, rel)
        if os.path.exists(s): shutil.copy2(s, os.path.join(DST, "data", name))
        else: missing.append(rel)

    stamp = datetime.date.fromtimestamp(os.path.getmtime(__file__)).isoformat()
    with open(os.path.join(DST, "..", "MANIFEST.md"), "w", encoding="utf-8") as fh:
        w = fh.write
        w("# algae-CLIP v2 — manuscript figure set\n\n")
        w("Assembled by `data/vlcls_v2/scripts/collect_manuscript_figures.py`. "
          "**Do not edit files here** — they are copies. Fix the source, re-run its build "
          "script, then re-run the collector.\n\n")
        w("Every figure below is derived from `data/vlcls_v2/percrop_preds_v2.json` or "
          "`vlcls_seedcurve_v2.json`, both of which were checked crop-for-crop against the "
          "reported evaluation, so figures and tables cannot disagree.\n\n")
        w("## Main figures\n\n| File | Shows | Built by |\n|---|---|---|\n")
        for name, rel, what, script, n in rows:
            w(f"| `{name}.png`{' + .pdf' if n > 1 else ''} | {what} | `{script}` |\n")
        w("\n## Supplementary\n\n| Folder | Contents | Built by | Files |\n|---|---|---|---|\n")
        for name, what, script, cnt in srows:
            w(f"| `supplementary/{name}/` | {what} | `{script}` | {cnt} |\n")
        w("\n## Caption data\n\n`data/confusions_k5.txt`, `data/confusions_k30.txt` — full "
          "confusion tables for the numbers quoted in the Fig 7 captions.\n")
        w("\n## Deliberately excluded\n\n")
        w("- `figures/vlcls/`, `figures/vlcls_xai/` — v1 (Roboflow dataset, 12 genera "
          "including green algae). Superseded in full.\n")
        w("- `figures/vlcls_v2/radar_*_k30.png`, `figures/vlcls_v2/grids/` — built by "
          "`build_vlcls_figs_v2.py`, which re-trains without a determinism guard, so values "
          "drift between runs. Replaced by `radar_v2/` and the identification panels.\n")
        w("- `figures/vlcls_v2/shotcurve_by_group.png` — single draw, no error bars. "
          "Replaced by `Fig2_shotcurve`.\n")
        w("- `figures/vlcls_xai_v2/misclass/misclass_panel.png` — frozen-regime, ranked by "
          "confidence rather than frequency. Replaced by `Fig8a/b`.\n")
        w("- `figures/vlcls_xai_v2/image/_superseded_freeze/` — the old per-taxon image XAI: "
          "frozen prototypes, and examples chosen by own-class similarity without checking "
          "they are classified correctly. Replaced by `Fig7a/b` and `S1`.\n")
        w("- `_RETIRED_text_gain_confusable_singledraw.png` — single draw; the effect it "
          "showed does not survive repeated draws.\n")
        if missing:
            w("\n## ⚠ Missing sources at collection time\n\n")
            for m in missing: w(f"- `{m}`\n")
    print(f"collected {len(rows)} main figures, {len(srows)} supplementary sets -> {DST}")
    if missing:
        print("MISSING:", *missing, sep="\n  ")


if __name__ == "__main__":
    main()
