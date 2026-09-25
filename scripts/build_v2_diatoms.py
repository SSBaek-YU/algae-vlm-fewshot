# -*- coding: utf-8 -*-
"""v2 dataset - DIATOM part, from UDE Diatoms in the Wild 2024 (CC0).
Images are already individual cutouts -> no cropping needed, just copy/split.

novel 8 : Achnanthidium, Aulacoseira, Craticula, Cyclotella, Fragilaria, Melosira,
          Planothidium, Discostella
base    : every other genus with >= MIN_BASE images (capped at CAP_BASE)

Split rule (leakage-safe): split by ORIGINAL SLIDE (image_filename), not by cutout,
so support and test never share a slide.  Same K set as before: 5/15/30/50, seed 42.
"""
import os, csv, io, random, shutil, collections
os.environ["PYTHONUTF8"]="1"

ROOT = r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system"
UDE  = os.path.join(ROOT,"data","external","ude_diatoms","UDE Diatoms in the Wild 2024")
CSV  = os.path.join(UDE,"UDE Diatoms in the Wild 2024.csv")
IMG  = os.path.join(UDE,"images")
SCR  = os.path.join(ROOT, "data", "vlcls_v2")
OUT  = os.path.join(SCR,"vlcls_ds_v2")

NOVEL = ["Achnanthidium","Aulacoseira","Craticula","Cyclotella","Fragilaria","Melosira",
         "Planothidium","Discostella"]
KS        = (5,15,30,50)
SEED      = 42
CAP_BASE  = 400      # per base genus (same spirit as v1)
MIN_BASE  = 100      # a genus needs this many cutouts to serve as a base class
CAP_TEST  = 150      # cap novel test crops per genus (keeps eval balanced & fast)
PER_SLIDE_CAP = 5    # at most this many support cutouts from any single slide

def load_rows():
    with open(CSV, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def main():
    rows = load_rows()
    by_genus = collections.defaultdict(list)
    for r in rows:
        g = (r.get("genus") or "").strip()
        fn = (r.get("cutout_filename") or "").strip()
        slide = (r.get("image_filename") or "").strip()
        if not g or g.lower() in ("none","nan","") or not fn: continue   # drop unidentified genus
        by_genus[g].append((fn, slide))

    rng = random.Random(SEED)
    os.makedirs(OUT, exist_ok=True)

    # ---------------- NOVEL ----------------
    stats_novel = {}
    for g in NOVEL:
        items = by_genus.get(g, [])
        if not items:
            print(f"  !! {g}: MISSING"); continue
        # group cutouts by slide, shuffle slides -> support slides first, rest = test
        slides = collections.defaultdict(list)
        for fn, sl in items: slides[sl].append(fn)
        keys = sorted(slides)
        rng.shuffle(keys)
        # Spread the support pool over as many slides as possible: round-robin, taking a
        # few cutouts per slide, so K=50 is not dominated by one slide. Slides used for
        # support are fully excluded from test (no slide-level leakage).
        consumed, sup_pool = set(), []
        per_slide = PER_SLIDE_CAP
        for k in keys:
            if len(sup_pool) >= max(KS): break
            take = slides[k][:per_slide]
            if not take: continue
            consumed.add(k); sup_pool.extend(take)
        test_pool = [fn for k in keys if k not in consumed for fn in slides[k]]
        rng.shuffle(sup_pool); rng.shuffle(test_pool)
        test_pool = test_pool[:CAP_TEST]

        for K in KS:
            d = os.path.join(OUT,"novel",f"support_k{K}",g); os.makedirs(d, exist_ok=True)
            for fn in sup_pool[:K]:
                s = os.path.join(IMG,fn)
                if os.path.exists(s): shutil.copy2(s, os.path.join(d,fn))
        d = os.path.join(OUT,"novel","test",g); os.makedirs(d, exist_ok=True)
        for fn in test_pool:
            s = os.path.join(IMG,fn)
            if os.path.exists(s): shutil.copy2(s, os.path.join(d,fn))
        stats_novel[g] = (len(sup_pool), len(test_pool), len(consumed), len(keys))
        print(f"  {g:16s} support_pool={len(sup_pool):5d} test={len(test_pool):4d} "
              f"(slides {len(consumed)}/{len(keys)})", flush=True)

    # ---------------- BASE ----------------
    stats_base = {}
    for g, items in sorted(by_genus.items(), key=lambda kv: -len(kv[1])):
        if g in NOVEL: continue
        if len(items) < MIN_BASE: continue
        fns = [fn for fn,_ in items]
        rng.shuffle(fns)
        fns = fns[:CAP_BASE]
        d = os.path.join(OUT,"base",g); os.makedirs(d, exist_ok=True)
        n=0
        for fn in fns:
            s = os.path.join(IMG,fn)
            if os.path.exists(s): shutil.copy2(s, os.path.join(d,fn)); n+=1
        stats_base[g]=n
    print(f"\nbase genera (diatom): {len(stats_base)}  total crops {sum(stats_base.values())}")
    for g,n in sorted(stats_base.items(), key=lambda kv:-kv[1]): print(f"  {g:20s} {n}")
    print("DIATOM_V2_DONE")

if __name__=="__main__":
    main()
