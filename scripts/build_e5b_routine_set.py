# -*- coding: utf-8 -*-
"""Additional benchmark: novel set of six common, morphologically distinct diatom genera that were
BASE genera in the submitted study.  They are split here exactly as the original novel diatoms were
(build_v2_diatoms.py): slide-level partition, support pool spread over slides (<= 5 cutouts per slide),
support slides fully excluded from test, test capped at 150, seed 42.  The pool is made larger (up to 180,
as in build_support_pool_v2.py) so that the five support draws can be repeated.

Output: data/vlcls_v2/rev1/e5b_ds/novel/{support_pool,test}/<genus>/   (+ base32 genus list)
The base encoder must be re-trained WITHOUT these six genera (clip_base_ft_rev1.py, EXCLUDE=...).
"""
import os, csv, random, shutil, collections, json
os.environ["PYTHONUTF8"] = "1"
ROOT = r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system"
UDE = os.path.join(ROOT, "data", "external", "ude_diatoms", "UDE Diatoms in the Wild 2024")
CSV = os.path.join(UDE, "UDE Diatoms in the Wild 2024.csv"); IMG = os.path.join(UDE, "images")
OUT = os.path.join(ROOT, "data", "vlcls_v2", "rev1", "e5b_ds")
NEW_NOVEL = ["Navicula", "Nitzschia", "Gomphonema", "Cocconeis", "Surirella", "Amphora"]
SEED, POOL_MAX, PER_SLIDE_CAP, CAP_TEST = 42, 180, 5, 150

def main():
    rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
    by_genus = collections.defaultdict(list)
    for r in rows:
        if r["genus"] in NEW_NOVEL and r.get("cutout_filename"):
            by_genus[r["genus"]].append((r["cutout_filename"], r["image_filename"]))
    rng = random.Random(SEED); stats = {}
    for g in NEW_NOVEL:
        slides = collections.defaultdict(list)
        for fn, sl in by_genus[g]: slides[sl].append(fn)
        keys = sorted(slides); rng.shuffle(keys)
        consumed, pool = set(), []
        for k in keys:
            if len(pool) >= POOL_MAX: break
            take = slides[k][:PER_SLIDE_CAP]
            if not take: continue
            consumed.add(k); pool.extend(take)
        test = [fn for k in keys if k not in consumed for fn in slides[k]]
        rng.shuffle(pool); rng.shuffle(test); test = test[:CAP_TEST]
        assert not (set(pool) & set(test))
        for sub, lst in (("support_pool", pool), ("test", test)):
            d = os.path.join(OUT, "novel", sub, g); os.makedirs(d, exist_ok=True)
            for fn in lst:
                s = os.path.join(IMG, fn)
                if os.path.exists(s): shutil.copy2(s, os.path.join(d, fn))
        stats[g] = dict(pool=len(pool), test=len(test), support_slides=len(consumed), slides=len(keys))
        print(f"  {g:14s} pool={len(pool):4d} test={len(test):4d} slides {len(consumed)}/{len(keys)}", flush=True)
    base_all = sorted(d for d in os.listdir(os.path.join(ROOT, "data", "vlcls_v2", "vlcls_ds_v2", "base")))
    base32 = [g for g in base_all if g not in NEW_NOVEL]
    json.dump({"new_novel": NEW_NOVEL, "stats": stats, "base_genera_remaining": base32, "seed": SEED,
               "rule": "slide-level split as build_v2_diatoms.py; support slides excluded from test; <=5 cutouts per slide in pool"},
              open(os.path.join(OUT, "e5b_split.json"), "w", encoding="utf-8"), indent=1)
    print("base genera remaining:", len(base32), "-> e5b_split.json")

if __name__ == "__main__":
    main()
