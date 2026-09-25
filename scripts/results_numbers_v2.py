# -*- coding: utf-8 -*-
"""Every number quoted in Section 3, read from the archived evaluations.

The aggregation is identical to build_seedcurve_figs_v2.py (same group membership,
same seeds, same paired statistic), so the text cannot disagree with the figures.
Nothing is recomputed from the models; this script only reads and summarises.
"""
import os, sys, io, json, statistics as st
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

ROOT = r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system"
SCR = os.path.join(ROOT, "data", "vlcls_v2")

R = json.load(open(os.path.join(SCR, "vlcls_seedcurve_v2.json"), encoding="utf-8"))
CY = ["Microcystis aeruginosa", "Microcystis wesenbergii", "Aphanizomenon"]
D = ["Achnanthidium", "Aulacoseira", "Craticula", "Cyclotella", "Fragilaria",
     "Melosira", "Planothidium", "Discostella"]
ALL = CY + D
SEEDS = [0, 21, 42, 63, 84]
KS = [1, 2, 3, 5, 15, 30, 50]
SC = ["few_shot", "simple_fs", "rich_fs", "disc_fs"]
LAB = {"few_shot": "image few-shot", "simple_fs": "+short", "rich_fs": "+rich",
       "disc_fs": "+discriminative"}
GROUPS = [("Cyanobacteria", CY), ("Diatoms", D), ("All taxa", ALL)]
T4 = 2.776          # t(4), two-sided 95 %


def gm(key, mem):
    p = R.get(key)
    if not p:
        return None
    v = [p[c] for c in mem if p.get(c) is not None]
    return sum(v) / len(v) if v else None


def band(scen, K, mem):
    v = [gm("finetune|%s|k%d|s%d" % (scen, K, s), mem) for s in SEEDS]
    v = [x for x in v if x is not None]
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0)


def paired(scen, K, mem):
    d = [gm("finetune|%s|k%d|s%d" % (scen, K, s), mem)
         - gm("finetune|few_shot|k%d|s%d" % (K, s), mem) for s in SEEDS]
    m, sd = st.mean(d), st.stdev(d)
    return m, T4 * sd / len(d) ** 0.5


print("=" * 78)
print("ZERO-SHOT (text only, no support image, seed-independent)")
for g, mem in GROUPS:
    print("  %-14s %.3f" % (g, gm("freeze|text_only|k0|s0", mem)))
print("  per taxon:")
z = R["freeze|text_only|k0|s0"]
for t in ALL:
    print("    %-26s %.3f" % (t, z[t]))

print("\n" + "=" * 78)
print("ACCURACY vs K  (fine-tune regime, mean +/- SD of 5 draws)")
for g, mem in GROUPS:
    print("\n  %s" % g)
    print("    %-18s %s" % ("condition", "".join("%13s" % ("K=%d" % k) for k in KS)))
    for scen in SC:
        row = "".join("  %.3f+-%.3f" % band(scen, K, mem) for K in KS)
        print("    %-18s%s" % (LAB[scen], row))

print("\n" + "=" * 78)
print("FREEZE vs FINE-TUNE (image few-shot, All taxa)")
for K in KS:
    fz = [gm("freeze|few_shot|k%d|s%d" % (K, s), ALL) for s in SEEDS]
    ft = [gm("finetune|few_shot|k%d|s%d" % (K, s), ALL) for s in SEEDS]
    print("  K=%-3d freeze %.3f   fine-tune %.3f   gain %+.3f"
          % (K, st.mean(fz), st.mean(ft), st.mean(ft) - st.mean(fz)))

print("\n" + "=" * 78)
print("PAIRED TEXT GAIN over image few-shot  (mean, 95 % CI half-width)")
for g, mem in GROUPS:
    print("\n  %s" % g)
    for scen in ("simple_fs", "rich_fs", "disc_fs"):
        cells = []
        for K in KS:
            m, ci = paired(scen, K, mem)
            star = "*" if abs(m) > ci else " "
            cells.append("%+.3f+-%.3f%s" % (m, ci, star))
        print("    %-18s %s" % (LAB[scen], "  ".join(cells)))
print("\n  (* marks an interval that excludes zero)")

print("\n" + "=" * 78)
print("PER-TAXON accuracy, image few-shot, mean of 5 draws")
print("  %-26s %s" % ("taxon", "".join("%8s" % ("K=%d" % k) for k in KS)))
for t in ALL:
    row = ""
    for K in KS:
        v = [R["finetune|few_shot|k%d|s%d" % (K, s)][t] for s in SEEDS]
        row += "%8.3f" % st.mean(v)
    print("  %-26s%s" % (t, row))

print("\n" + "=" * 78)
print("PER-TAXON best text gain at K=5 and K=30 (paired, single taxon)")
for K in (5, 30):
    print("\n  K = %d" % K)
    for t in ALL:
        base = [R["finetune|few_shot|k%d|s%d" % (K, s)][t] for s in SEEDS]
        out = []
        for scen in ("simple_fs", "rich_fs", "disc_fs"):
            v = [R["finetune|%s|k%d|s%d" % (scen, K, s)][t] for s in SEEDS]
            d = [a - b for a, b in zip(v, base)]
            out.append((st.mean(d), T4 * st.stdev(d) / 5 ** 0.5, LAB[scen]))
        best = max(out, key=lambda x: x[0])
        print("    %-26s base %.3f | best %s %+.3f +-%.3f%s"
              % (t, st.mean(base), best[2], best[0], best[1],
                 "  *" if abs(best[0]) > best[1] else ""))

# ─────────────────────── text-side attribution ───────────────────────
pt = os.path.join(SCR, "xai_text_results_v2.json")
if os.path.exists(pt):
    X = json.load(open(pt, encoding="utf-8"))
    print("\n" + "=" * 78)
    print("TEXT XAI keys:", list(X.keys())[:14])
    for k in list(X.keys())[:4]:
        print("  %-28s %s" % (k, str(X[k])[:160]))

pc = os.path.join(SCR, "xai_text_category_v2.json")
if os.path.exists(pc):
    C = json.load(open(pc, encoding="utf-8"))
    print("\n" + "=" * 78)
    print("EXPRESSION-TYPE keys:", list(C.keys())[:14])
    for k in list(C.keys())[:4]:
        print("  %-28s %s" % (k, str(C[k])[:200]))

ps = os.path.join(SCR, "xai_species_category_v2.json")
if os.path.exists(ps):
    S = json.load(open(ps, encoding="utf-8"))
    print("\n" + "=" * 78)
    print("SPECIES-CATEGORY keys:", list(S.keys())[:14])
    for k in list(S.keys())[:3]:
        print("  %-28s %s" % (k, str(S[k])[:200]))
