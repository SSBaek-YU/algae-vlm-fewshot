# -*- coding: utf-8 -*-
"""Author REAL discriminative prompts for all 11 novel taxa.

Previously `discriminative_prompt` was a verbatim copy of `rich_prompt` for the 9
original taxa, so the "discriminative" condition measured nothing distinct.  Here each
discriminative prompt = the rich description PLUS an explicit contrast against the
genera the model actually confuses it with, taken from the v2 confusion matrix:

    M. aeruginosa -> M. wesenbergii  26      Discostella -> Melosira    19
    Aulacoseira   -> Discostella     25      Fragilaria  -> Craticula   17
    Melosira      -> Cyclotella      23      Fragilaria  -> Aulacoseira 15
                                             Melosira    -> Aulacoseira 13

Morphological content is grounded in the existing authoritative descriptions and the
Diatoms of North America genus pages (diatoms.org; open access, cite Spaulding et al. 2021).
Writes: authoritative_v002_cyano.yaml (new) and updates authoritative_v002_diatoms.yaml.
"""
import os, yaml, copy
os.environ["PYTHONUTF8"]="1"
ROOT = r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system"
DESC = os.path.join(ROOT,"multimodal_fsod","descriptions")
SRC_CY = os.path.join(DESC,"authoritative_v002_cyano.yaml")
OUT_CY = os.path.join(DESC,"authoritative_v002_cyano.yaml")
DIA    = os.path.join(DESC,"authoritative_v002_diatoms.yaml")

# contrast clause appended to each rich prompt -> discriminative prompt
CONTRAST = {
 "Microcystis_aeruginosa":
   " Unlike Microcystis wesenbergii, the mucilage margin is diffuse and poorly defined, "
   "and the cells are densely and irregularly packed within the colony.",
 "Microcystis_wesenbergii":
   " Unlike Microcystis aeruginosa, the colony is bounded by a robust, sharply defined "
   "mucilaginous envelope, and the cells are loosely dispersed rather than densely packed.",
 "Aphanizomenon":
   " Unlike Anabaena and Dolichospermum, whose filaments are solitary and often curved or "
   "coiled, the straight filaments of Aphanizomenon are clustered side by side into parallel "
   "bundles (fascicles).",
 "Achnanthidium":
   " Unlike Planothidium, in which the striae are multiseriate and the terminal raphe fissures "
   "are long and curved, the striae of Achnanthidium are uniseriate and the valves are smaller "
   "and narrower.",
 "Aulacoseira":
   " Unlike Melosira, whose valves are smooth and lack costae, septae and spines, the valve "
   "mantle of Aulacoseira is deep and strongly ornamented with mantle striae, a ringleiste may "
   "be present, and adjacent cells are joined by linking spines. Unlike Cyclotella and "
   "Discostella, the cells are cylindrical filaments seen in girdle view rather than discs with "
   "a patterned valve face.",
 "Craticula":
   " Unlike the araphid genus Fragilaria, which lacks a raphe and forms ribbon-like colonies "
   "joined by marginal spines, Craticula is a solitary raphid diatom with a distinct raphe along "
   "the apical axis.",
 "Cyclotella":
   " Unlike Discostella, whose central area bears large star-shaped alveoli, the central area of "
   "Cyclotella is smooth or tangentially undulate. Unlike Melosira and Aulacoseira, which are "
   "cylindrical chain-forming cells usually seen in girdle view, Cyclotella is a disc seen in "
   "valve view.",
 "Fragilaria":
   " Unlike the raphid genus Craticula, Fragilaria lacks a raphe and instead has a central "
   "sternum. Unlike the centric genus Aulacoseira, the frustules are elongate and araphid and "
   "form flat ribbon-like colonies rather than cylindrical filaments with a deep mantle.",
 "Melosira":
   " Unlike Aulacoseira, whose mantle is deep and ornamented and whose cells are joined by "
   "linking spines, Melosira valves are smooth and lack costae, septae and spines. Unlike "
   "Cyclotella and Discostella, the valve face carries no differentiated central and marginal "
   "ornamentation.",
 # already authored, but strengthen Discostella with the Melosira contrast we observe
 "Discostella":
   " Unlike Melosira and Aulacoseira, which are cylindrical chain-forming cells seen in girdle "
   "view, Discostella is a disc seen in valve view with a strongly patterned central area.",
 "Planothidium": None,   # already has a real contrast (vs Achnanthidium)
}

def apply(cls_dict, keymap):
    n=0
    for k, v in cls_dict.items():
        extra = CONTRAST.get(k, keymap.get(k))
        if extra is None: continue
        rich = v["prompts"]["rich_prompt"].rstrip()
        if not rich.endswith("."): rich += "."
        base = v["prompts"].get("discriminative_prompt","")
        # if a genuine discriminative already exists (differs from rich), extend it instead
        if base and base.rstrip().rstrip(".") != v["prompts"]["rich_prompt"].rstrip().rstrip("."):
            newp = base.rstrip()
            if not newp.endswith("."): newp += "."
            newp = newp + extra
        else:
            newp = rich + extra
        v["prompts"]["discriminative_prompt"] = newp
        n+=1
    return n

def main():
    # ---- cyano ----
    d = yaml.safe_load(open(SRC_CY, encoding="utf-8"))
    n1 = apply(d["classes"], {})
    yaml.safe_dump(d, open(OUT_CY,"w",encoding="utf-8"), allow_unicode=True, sort_keys=False, width=10000)
    print(f"cyano  : {n1} discriminative prompts written -> {os.path.basename(OUT_CY)}")
    # ---- diatoms ----
    d2 = yaml.safe_load(open(DIA, encoding="utf-8"))
    n2 = apply(d2["classes"], {})
    yaml.safe_dump(d2, open(DIA,"w",encoding="utf-8"), allow_unicode=True, sort_keys=False, width=10000)
    print(f"diatoms: {n2} discriminative prompts written -> {os.path.basename(DIA)}")
    # ---- verify distinctness ----
    print("\n== rich vs discriminative (must all be False) ==")
    for f in (OUT_CY, DIA):
        dd = yaml.safe_load(open(f, encoding="utf-8"))["classes"]
        for k,v in dd.items():
            p=v["prompts"]
            same = p["rich_prompt"].strip()==p["discriminative_prompt"].strip()
            print(f"  {k:26s} identical={same}   disc_len={len(p['discriminative_prompt'])}")

if __name__=="__main__": main()
