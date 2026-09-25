# -*- coding: utf-8 -*-
"""v2 dataset - CYANO part, built DIRECTLY from the UNIST VOC2007 source.

Rebuilt without shutil.copy2: copy2 preserves the source mtime, and crops copied from
the old v1 dataset were swept by the Temp cleaner along with their (old-dated) originals.
Everything here is written fresh from Dropbox-resident VOC2007 annotations.

 - novel 3 : Microcystis aeruginosa / M. wesenbergii / Aphanizomenon
 - base  2 : Oscillatoria / Anabaena
Split rule matches the diatom side: whole SLIDES are assigned to support or test, so the
two never share an original image.  Support is spread over many slides (<=PER_SLIDE_CAP
crops per slide).  Exactly K crops are kept per support_k{K}.
"""
import os, glob, random, shutil
import xml.etree.ElementTree as ET
os.environ["PYTHONUTF8"]="1"
from PIL import Image

VOC = r"C:\Users\Owner\Dropbox\논문\Algae_class\VOC2007"
SCR = os.path.join(ROOT, "data", "vlcls_v2")
OUT = os.path.join(SCR,"vlcls_ds_v2")

MARGIN   = 0.15
KS       = (5,15,30,50)
SEED     = 42
CAP_BASE = 400
CAP_TEST = 150
PER_SLIDE_CAP = 5

# VOC label -> our class name
NOVEL_MAP = {"Microcystisaeruginosa":"Microcystis aeruginosa",
             "Microcystiswesenbergii":"Microcystis wesenbergii",
             "aphanizomenon":"Aphanizomenon"}
BASE_MAP  = {"oscillatoria":"Oscillatoria", "anabeana":"Anabaena"}

def crop_box(im,x,y,w,h):
    W,H=im.size; mx,my=w*MARGIN,h*MARGIN
    x0=max(0,int(x-mx)); y0=max(0,int(y-my)); x1=min(W,int(x+w+mx)); y1=min(H,int(y+h+my))
    if x1-x0<4 or y1-y0<4: return None
    return im.crop((x0,y0,x1,y1))

def collect():
    """slide -> {class: [bbox,...]} for every annotated object we care about."""
    want = dict(NOVEL_MAP); want.update(BASE_MAP)
    per_slide = {}
    for xp in sorted(glob.glob(os.path.join(VOC,"Annotations","*.xml"))):
        r=ET.parse(xp).getroot()
        fn=r.find("filename").text
        d={}
        for o in r.findall("object"):
            nm=o.find("name").text
            if nm not in want: continue
            b=o.find("bndbox")
            box=tuple(float(b.find(k).text) for k in ("xmin","ymin","xmax","ymax"))
            d.setdefault(want[nm],[]).append(box)
        if d: per_slide[fn]=d
    return per_slide

def save_crop(ip, box, dst_dir, idx, cache):
    im = cache.get(ip)
    if im is None:
        if not os.path.exists(ip): return False
        im = Image.open(ip).convert("RGB"); cache[ip]=im
    x0,y0,x1,y1 = box
    c = crop_box(im, x0, y0, x1-x0, y1-y0)
    if c is None: return False
    os.makedirs(dst_dir, exist_ok=True)
    c.save(os.path.join(dst_dir, f"{idx}.jpg"), quality=90)
    return True

def main():
    rng=random.Random(SEED)
    per_slide=collect()
    print(f"slides with target objects: {len(per_slide)}")

    # ---------------- NOVEL (slide-disjoint support/test) ----------------
    for cname in NOVEL_MAP.values():
        slides=[s for s,d in per_slide.items() if cname in d]
        rng.shuffle(slides)
        consumed, sup = set(), []
        for s in slides:
            if len(sup) >= max(KS): break
            take=per_slide[s][cname][:PER_SLIDE_CAP]
            if not take: continue
            consumed.add(s); sup += [(s,b) for b in take]
        test=[(s,b) for s in slides if s not in consumed for b in per_slide[s][cname]]
        rng.shuffle(sup); rng.shuffle(test); test=test[:CAP_TEST]

        cache={}
        for K in KS:
            d=os.path.join(OUT,"novel",f"support_k{K}",cname)
            shutil.rmtree(d, ignore_errors=True); os.makedirs(d, exist_ok=True)
            n=0
            for s,b in sup:
                if n>=K: break
                if save_crop(os.path.join(VOC,"JPEGImages",s), b, d, n, cache): n+=1
        d=os.path.join(OUT,"novel","test",cname)
        shutil.rmtree(d, ignore_errors=True); os.makedirs(d, exist_ok=True)
        nt=0
        for s,b in test:
            if save_crop(os.path.join(VOC,"JPEGImages",s), b, d, nt, cache): nt+=1
        print(f"  {cname:26s} support_pool={len(sup):3d} (slides {len(consumed)}/{len(slides)})  test={nt}")

    # ---------------- BASE ----------------
    for cname in BASE_MAP.values():
        d=os.path.join(OUT,"base",cname)
        shutil.rmtree(d, ignore_errors=True); os.makedirs(d, exist_ok=True)
        slides=[s for s,dd in per_slide.items() if cname in dd]
        rng.shuffle(slides)
        cache={}; n=0
        for s in slides:
            if n>=CAP_BASE: break
            for b in per_slide[s][cname]:
                if n>=CAP_BASE: break
                if save_crop(os.path.join(VOC,"JPEGImages",s), b, d, n, cache): n+=1
        print(f"  base {cname:21s} {n}")
    print("CYANO_V2_DONE")

if __name__=="__main__":
    main()
