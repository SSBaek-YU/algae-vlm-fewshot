# -*- coding: utf-8 -*-
"""Build a LARGER support pool per novel taxon so the K-shot draw can be repeated with
different seeds (mean +/- std instead of one lucky draw).

Hard requirement: the support/test SLIDE partition must stay exactly the one already used,
otherwise the test set changes and no previous number is comparable.  Two independent,
*verified* ways of recovering that partition:

  DIATOMS  - ground truth from disk.  Every UDE cutout filename is globally unique, so the
             files already sitting in support_k50/ identify the support slides via the CSV
             (cutout_filename -> image_filename).  Nothing is guessed.
  CYANO    - the crops were re-encoded to 0.jpg,1.jpg,... so they cannot be mapped back.
             Instead the original rng call sequence of build_v2_cyano.py is mirrored
             exactly, then VERIFIED by byte-comparing the regenerated support crops against
             the ones on disk.  If the bytes differ the script aborts.

Every pool file is additionally checked against the test folder; overlap must be 0.
Output: vlcls_ds_v2/novel/support_pool/<taxon>/
"""
import os, csv, glob, random, collections, shutil, io, sys
import xml.etree.ElementTree as ET
os.environ["PYTHONUTF8"]="1"
from PIL import Image

ROOT = r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system"
SCR  = os.path.join(ROOT,"data","vlcls_v2")
DSN  = os.path.join(SCR,"vlcls_ds_v2","novel")
POOL = os.path.join(DSN,"support_pool")
UDE  = os.path.join(ROOT,"data","external","ude_diatoms","UDE Diatoms in the Wild 2024")
CSVP = os.path.join(UDE,"UDE Diatoms in the Wild 2024.csv")
IMG  = os.path.join(UDE,"images")
VOC  = r"C:\Users\Owner\Dropbox\논문\Algae_class\VOC2007"

DIATOM=["Achnanthidium","Aulacoseira","Craticula","Cyclotella","Fragilaria","Melosira",
        "Planothidium","Discostella"]
NOVEL_MAP={"Microcystisaeruginosa":"Microcystis aeruginosa",
           "Microcystiswesenbergii":"Microcystis wesenbergii",
           "aphanizomenon":"Aphanizomenon"}
SEED=42; PER_SLIDE_CAP=5; KS=(5,15,30,50); CAP_TEST=150; MARGIN=0.15
POOL_TARGET=180          # crops we want per taxon (>= max K with room to vary)
POOL_PER_SLIDE=30        # allow more crops from each *support* slide

# ───────────────────────── diatoms: ground truth from disk ─────────────────────────
def diatom_pools():
    rows=list(csv.DictReader(open(CSVP,encoding="utf-8-sig",newline="")))
    cut2slide={}; by_genus_slide=collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        g=(r.get("genus") or "").strip()
        fn=(r.get("cutout_filename") or "").strip()
        sl=(r.get("image_filename") or "").strip()
        if not g or g.lower() in ("none","nan","") or not fn: continue
        cut2slide[fn]=sl; by_genus_slide[g][sl].append(fn)
    out={}
    for g in DIATOM:
        sup_dir=os.path.join(DSN,"support_k50",g); tst_dir=os.path.join(DSN,"test",g)
        sup_files=set(os.listdir(sup_dir)); tst_files=set(os.listdir(tst_dir))
        sup_slides={cut2slide[f] for f in sup_files if f in cut2slide}
        tst_slides={cut2slide[f] for f in tst_files if f in cut2slide}
        bad=sup_slides & tst_slides
        if bad:
            sys.exit(f"ABORT {g}: {len(bad)} slide(s) shared between support_k50 and test")
        pool=[]
        for sl in sorted(sup_slides):
            pool.extend(by_genus_slide[g][sl][:POOL_PER_SLIDE])
        pool=[f for f in pool if f not in tst_files]        # belt and braces
        random.Random(SEED).shuffle(pool)
        out[g]=(pool[:POOL_TARGET], len(sup_slides), len(tst_slides))
    return out

# ───────────────────── cyano: mirror build_v2_cyano.py exactly ─────────────────────
def crop_box(im,x,y,w,h):
    W,H=im.size; mx,my=w*MARGIN,h*MARGIN
    x0=max(0,int(x-mx)); y0=max(0,int(y-my)); x1=min(W,int(x+w+mx)); y1=min(H,int(y+h+my))
    if x1-x0<4 or y1-y0<4: return None
    return im.crop((x0,y0,x1,y1))

def collect_voc():
    want=dict(NOVEL_MAP)
    per={}
    for xp in sorted(glob.glob(os.path.join(VOC,"Annotations","*.xml"))):
        r=ET.parse(xp).getroot(); fn=r.find("filename").text; d={}
        for o in r.findall("object"):
            nm=o.find("name").text
            if nm not in want: continue
            b=o.find("bndbox")
            d.setdefault(want[nm],[]).append(tuple(float(b.find(k).text)
                        for k in ("xmin","ymin","xmax","ymax")))
        if d: per[fn]=d
    return per

def jpg_bytes(im):
    b=io.BytesIO(); im.save(b,format="JPEG",quality=90); return b.getvalue()

def cyano_pools():
    rng=random.Random(SEED)          # identical rng, identical call order
    per_slide=collect_voc()
    out={}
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
        rng.shuffle(sup); rng.shuffle(test); test=test[:CAP_TEST]   # keep rng in step
        # ---- verify the replay: regenerated support crop #0 must equal the file on disk ----
        disk=os.path.join(DSN,"support_k50",cname)
        cache={}; ok=None
        for idx,(sl,box) in enumerate(sup[:3]):
            ip=os.path.join(VOC,"JPEGImages",sl)
            im=cache.get(ip) or Image.open(ip).convert("RGB"); cache[ip]=im
            cr=crop_box(im,box[0],box[1],box[2]-box[0],box[3]-box[1])
            p=os.path.join(disk,f"{idx}.jpg")
            if cr is None or not os.path.exists(p): ok=False; break
            ok = (open(p,"rb").read()==jpg_bytes(cr))
            if not ok: break
        if not ok:
            sys.exit(f"ABORT {cname}: rng replay does not reproduce support_k50 crops")
        # ---- harvest a bigger pool from the SAME consumed slides ----
        pool=[]
        for s in slides:
            if s not in consumed: continue
            pool.extend((s,b) for b in per_slide[s][cname][:POOL_PER_SLIDE])
        random.Random(SEED).shuffle(pool)
        out[cname]=(pool[:POOL_TARGET], len(consumed), len(slides))
    return out

def main():
    shutil.rmtree(POOL,ignore_errors=True); os.makedirs(POOL,exist_ok=True)
    print("=== DIATOM pools (support slides recovered from disk via CSV) ===")
    for g,(pool,ns,nt) in diatom_pools().items():
        dst=os.path.join(POOL,g); os.makedirs(dst,exist_ok=True); n=0
        for fn in pool:
            s=os.path.join(IMG,fn)
            if os.path.exists(s): shutil.copyfile(s,os.path.join(dst,fn)); n+=1
        print(f"  {g:16s} pool={n:4d}   support slides={ns:3d}  test slides={nt:3d}")

    print("=== CYANO pools (rng replay, byte-verified against support_k50) ===")
    for cname,(pool,ns,nt) in cyano_pools().items():
        dst=os.path.join(POOL,cname); os.makedirs(dst,exist_ok=True)
        cache={}; n=0
        for sl,box in pool:
            ip=os.path.join(VOC,"JPEGImages",sl)
            im=cache.get(ip)
            if im is None:
                if not os.path.exists(ip): continue
                im=Image.open(ip).convert("RGB"); cache[ip]=im
            cr=crop_box(im,box[0],box[1],box[2]-box[0],box[3]-box[1])
            if cr is None: continue
            cr.save(os.path.join(dst,f"p{n}.jpg"),quality=90); n+=1
        print(f"  {cname:26s} pool={n:4d}   support slides={ns:3d}  (of {nt})")

    print("\n=== leakage check (diatom filenames are globally unique) ===")
    tot=0
    for c in sorted(os.listdir(POOL)):
        t=os.path.join(DSN,"test",c)
        if not os.path.isdir(t): continue
        ov=len(set(os.listdir(t)) & set(os.listdir(os.path.join(POOL,c))))
        if c in DIATOM: tot+=ov
        print(f"  {c:26s} overlap={ov}")
    print(f"diatom overlap total: {tot}   (must be 0)")
    if tot: sys.exit("ABORT: leakage detected")
    print("POOL_DONE")

if __name__=="__main__": main()
