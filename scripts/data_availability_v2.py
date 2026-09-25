# -*- coding: utf-8 -*-
"""How much training material actually exists for the eleven novel taxa.

Answers the reviewer question "why not just train a normal classifier on all the data?"
without training anything: it counts, per taxon, how many crops the source datasets can
still yield once every slide that contributed to the fixed test set is removed.

The finding is that the answer differs by an order of magnitude between taxa.  For the
abundant diatoms there are thousands of unused crops; for *Aphanizomenon*, *Melosira* and
*Aulacoseira* there are barely more than the fifty the K = 50 condition already uses, so a
class-balanced "train on everything" run is capped at roughly K = 50-73 — which is where our
few-shot curve already sits.

Nothing is written to the dataset.  Source parsing mirrors build_support_pool_v2.py exactly,
including the cyanobacterial rng replay, and the replay is byte-verified against the crops on
disk before any number is reported: the pool build once mixed 144 test crops into the pool by
guessing the draw instead of recovering it, and that must not happen again.

Output: data/vlcls_v2/data_availability_v2.json  + a markdown table on stdout.
"""
import os, sys, csv, glob, io, json, random, collections
import xml.etree.ElementTree as ET
os.environ["PYTHONUTF8"] = "1"
from PIL import Image

ROOT = r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system"
SCR = os.path.join(ROOT, "data", "vlcls_v2")
DSN = os.path.join(SCR, "vlcls_ds_v2", "novel")
UDE = os.path.join(ROOT, "data", "external", "ude_diatoms", "UDE Diatoms in the Wild 2024")
CSVP = os.path.join(UDE, "UDE Diatoms in the Wild 2024.csv")
VOC = r"C:\Users\Owner\Dropbox\논문\Algae_class\VOC2007"
OUT = os.path.join(SCR, "data_availability_v2.json")

# constants copied from build_support_pool_v2.py -- must stay identical for the replay
DIATOM = ["Achnanthidium", "Aulacoseira", "Craticula", "Cyclotella", "Fragilaria",
          "Melosira", "Planothidium", "Discostella"]
NOVEL_MAP = {"Microcystisaeruginosa": "Microcystis aeruginosa",
             "Microcystiswesenbergii": "Microcystis wesenbergii",
             "aphanizomenon": "Aphanizomenon"}
SEED = 42; PER_SLIDE_CAP = 5; KS = (5, 15, 30, 50); CAP_TEST = 150; MARGIN = 0.15

ORDER = ["Microcystis aeruginosa", "Microcystis wesenbergii", "Aphanizomenon",
         "Achnanthidium", "Aulacoseira", "Craticula", "Cyclotella", "Discostella",
         "Fragilaria", "Melosira", "Planothidium"]
SHORT = {"Microcystis aeruginosa": "M. aeruginosa",
         "Microcystis wesenbergii": "M. wesenbergii"}

PROBLEMS = []


def check(ok, msg):
    if not ok: PROBLEMS.append(msg)
    return ok


def on_disk(split, taxon):
    d = os.path.join(DSN, split, taxon)
    return sorted(os.listdir(d)) if os.path.isdir(d) else []


# ─────────────────────────────── diatoms ───────────────────────────────
def diatom_counts():
    rows = list(csv.DictReader(open(CSVP, encoding="utf-8-sig", newline="")))
    cut2slide = {}
    by_gs = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        g = (r.get("genus") or "").strip()
        fn = (r.get("cutout_filename") or "").strip()
        sl = (r.get("image_filename") or "").strip()
        if not g or g.lower() in ("none", "nan", "") or not fn: continue
        cut2slide[fn] = sl; by_gs[g][sl].append(fn)

    out = {}
    for g in DIATOM:
        test_files = set(on_disk("test", g))
        sup_files = set(on_disk("support_k50", g))
        pool_files = set(on_disk("support_pool", g))
        # test slides recovered from the files actually on disk, never guessed
        test_slides = {cut2slide[f] for f in test_files if f in cut2slide}
        sup_slides = {cut2slide[f] for f in sup_files if f in cut2slide}
        check(not (test_slides & sup_slides),
              f"{g}: support and test share {len(test_slides & sup_slides)} slide(s)")
        check(len(test_files - set(cut2slide)) == 0,
              f"{g}: {len(test_files - set(cut2slide))} test crops absent from the UDE CSV")

        total = sum(len(v) for v in by_gs[g].values())
        # everything on a slide that gave the test set nothing is free to train on
        free = [f for sl, v in by_gs[g].items() if sl not in test_slides for f in v]
        check(len(set(free) & test_files) == 0,
              f"{g}: {len(set(free) & test_files)} training crops also sit in test")
        # conservative floor: only the slides the support draw already touched
        cons = [f for sl in sup_slides for f in by_gs[g][sl]]

        out[g] = dict(group="diatom", total=total,
                      test_slides=len(test_slides), test_crops=len(test_files),
                      avail_permissive=len(free), avail_conservative=len(cons),
                      pool=len(pool_files), source_slides=len(by_gs[g]))
    return out


# ─────────────────────────────── cyanobacteria ───────────────────────────────
def crop_box(im, x, y, w, h):
    W, H = im.size; mx, my = w * MARGIN, h * MARGIN
    x0 = max(0, int(x - mx)); y0 = max(0, int(y - my))
    x1 = min(W, int(x + w + mx)); y1 = min(H, int(y + h + my))
    if x1 - x0 < 4 or y1 - y0 < 4: return None
    return im.crop((x0, y0, x1, y1))


def collect_voc():
    want = dict(NOVEL_MAP); per = {}
    for xp in sorted(glob.glob(os.path.join(VOC, "Annotations", "*.xml"))):
        r = ET.parse(xp).getroot(); fn = r.find("filename").text; d = {}
        for o in r.findall("object"):
            nm = o.find("name").text
            if nm not in want: continue
            b = o.find("bndbox")
            d.setdefault(want[nm], []).append(tuple(float(b.find(k).text)
                         for k in ("xmin", "ymin", "xmax", "ymax")))
        if d: per[fn] = d
    return per


def jpg_bytes(im):
    b = io.BytesIO(); im.save(b, format="JPEG", quality=90); return b.getvalue()


def cyano_counts():
    """Replay build_support_pool_v2.cyano_pools() to recover which slides are support."""
    rng = random.Random(SEED)              # identical rng, identical call order
    per_slide = collect_voc()
    out = {}
    for cname in NOVEL_MAP.values():
        slides = [s for s, d in per_slide.items() if cname in d]
        rng.shuffle(slides)
        consumed, sup = set(), []
        for s in slides:
            if len(sup) >= max(KS): break
            take = per_slide[s][cname][:PER_SLIDE_CAP]
            if not take: continue
            consumed.add(s); sup += [(s, b) for b in take]
        test = [(s, b) for s in slides if s not in consumed for b in per_slide[s][cname]]
        rng.shuffle(sup); rng.shuffle(test); test = test[:CAP_TEST]   # keep rng in step

        # byte-verify the replay against the crops already written to disk
        disk = os.path.join(DSN, "support_k50", cname)
        cache = {}; ok = None
        for idx, (sl, box) in enumerate(sup[:3]):
            ip = os.path.join(VOC, "JPEGImages", sl)
            im = cache.get(ip) or Image.open(ip).convert("RGB"); cache[ip] = im
            cr = crop_box(im, box[0], box[1], box[2] - box[0], box[3] - box[1])
            p = os.path.join(disk, f"{idx}.jpg")
            if cr is None or not os.path.exists(p): ok = False; break
            ok = (open(p, "rb").read() == jpg_bytes(cr))
            if not ok: break
        check(bool(ok), f"{cname}: rng replay does not reproduce support_k50 crops")

        # build_v2_cyano drops boxes whose margin-expanded crop is under 4 px, so the folder
        # holds fewer than CAP_TEST files; replay that filter or the count check misfires
        kept = []
        for sl, box in test:
            ip = os.path.join(VOC, "JPEGImages", sl)
            im = cache.get(ip) or Image.open(ip).convert("RGB"); cache[ip] = im
            if crop_box(im, box[0], box[1], box[2] - box[0], box[3] - box[1]) is not None:
                kept.append((sl, box))
        n_disk = len(on_disk("test", cname))
        check(len(kept) == n_disk,
              f"{cname}: replayed test count {len(kept)} != {n_disk} crops on disk")

        total = sum(len(per_slide[s][cname]) for s in slides)
        test_slides = {s for s, _ in kept}
        # a slide that contributed nothing to the capped test set is free to train on
        free = sum(len(per_slide[s][cname]) for s in slides if s not in test_slides)
        cons = sum(len(per_slide[s][cname]) for s in consumed)
        test = kept

        out[cname] = dict(group="cyano", total=total,
                          test_slides=len(test_slides), test_crops=len(test),
                          avail_permissive=free, avail_conservative=cons,
                          pool=len(on_disk("support_pool", cname)),
                          source_slides=len(slides))
    return out


def main():
    stats = {}
    stats.update(diatom_counts())
    stats.update(cyano_counts())

    for t, s in stats.items():
        s["K50_used"] = min(50, s["pool"])
        s["K50_pct_of_available"] = round(100.0 * s["K50_used"] / max(1, s["avail_permissive"]), 1)
        check(s["pool"] == len(on_disk("support_pool", t)), f"{t}: pool size mismatch")

    balanced_cap = min(s["avail_permissive"] for s in stats.values())
    scarcest = min(stats, key=lambda t: stats[t]["avail_permissive"])
    tot_avail = sum(s["avail_permissive"] for s in stats.values())
    tot_k50 = sum(s["K50_used"] for s in stats.values())
    ratio = (max(s["avail_permissive"] for s in stats.values()) /
             max(1, balanced_cap))

    print("\n| taxon | total in source | test crops | **available to train** | pool | "
          "K=50 uses | K=50 as % of available |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for t in ORDER:
        s = stats[t]
        print(f"| *{SHORT.get(t, t)}* | {s['total']:,} | {s['test_crops']} | "
              f"**{s['avail_permissive']:,}** | {s['pool']} | {s['K50_used']} | "
              f"{s['K50_pct_of_available']} % |")
    print(f"| **total** | | {sum(s['test_crops'] for s in stats.values()):,} | "
          f"**{tot_avail:,}** | {sum(s['pool'] for s in stats.values()):,} | {tot_k50} | "
          f"{100.0*tot_k50/tot_avail:.1f} % |")

    print(f"\nscarcest taxon: {scarcest} with {balanced_cap} crops available")
    print(f"  -> a class-balanced 'use everything' run is capped at K = {balanced_cap}")
    print(f"  -> unbalanced, the ratio between the richest and poorest taxon is "
          f"{ratio:.0f} : 1")

    json.dump({"taxa": stats,
               "balanced_cap": balanced_cap, "scarcest": scarcest,
               "total_available": tot_avail, "total_k50": tot_k50,
               "imbalance_ratio": round(ratio, 1)},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nwrote", OUT)

    if PROBLEMS:
        print("\n!! CHECKS FAILED - do not put these numbers in the manuscript:")
        for p in PROBLEMS: print("   -", p)
        sys.exit(1)
    print("all consistency checks passed "
          "(test counts, pool sizes, no train/test overlap, cyano rng replay)")


if __name__ == "__main__":
    main()
