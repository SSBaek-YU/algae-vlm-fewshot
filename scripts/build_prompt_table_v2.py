# -*- coding: utf-8 -*-
"""Per-taxon table of the three text prompts (short / rich / discriminative) used by
algae-CLIP v2.  Emits CSV (full text), Markdown (blocks) and a styled HTML table."""
import os, re, csv, html, yaml
os.environ["PYTHONUTF8"]="1"
ROOT=r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system"
DESC=os.path.join(ROOT,"multimodal_fsod","descriptions")
OUTD=os.path.join(ROOT,"reports","mmfsod"); os.makedirs(OUTD,exist_ok=True)

ORDER=[("Microcystis aeruginosa","Cyanobacteria"),("Microcystis wesenbergii","Cyanobacteria"),
       ("Aphanizomenon","Cyanobacteria"),("Achnanthidium","Diatom"),("Aulacoseira","Diatom"),
       ("Craticula","Diatom"),("Cyclotella","Diatom"),("Discostella","Diatom"),
       ("Fragilaria","Diatom"),("Melosira","Diatom"),("Planothidium","Diatom")]
KEYS=(("short","short_prompt"),("rich","rich_prompt"),("discriminative","discriminative_prompt"))
GC={"Cyanobacteria":"#2b6cb0","Diatom":"#c9772f"}

def load():
    P={}
    for fn in ("authoritative_v002_cyano.yaml","authoritative_v002_diatoms.yaml"):
        d=yaml.safe_load(open(os.path.join(DESC,fn),encoding="utf-8"))["classes"]
        for k,v in d.items(): P[k.replace("_"," ")]=v.get("prompts",{})
    return P

def strip_name(t,name):
    """drop a leading taxon name however it is punctuated (':', ',', '-', ' is')."""
    t=(t or "").strip()
    m=re.match(rf"^{re.escape(name)}\s*[:,\-–]\s*", t)
    if m: t=t[m.end():]
    return t.strip()

def main():
    P=load()
    rows=[]
    for i,(name,grp) in enumerate(ORDER,1):
        texts={lab:strip_name(P[name].get(key,""),name) for lab,key in KEYS}
        rows.append((i,grp,name,texts))

    # ---------- CSV ----------
    p=os.path.join(OUTD,"TABLE_prompts_v2.csv")
    with open(p,"w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f); w.writerow(["No","Group","Taxon","Prompt type","Text","Chars","Words"])
        for i,grp,name,tx in rows:
            for lab,_ in KEYS:
                t=tx[lab]; w.writerow([i,grp,name,lab,t,len(t),len(t.split())])
    print("saved",p)

    # ---------- Markdown ----------
    p=os.path.join(OUTD,"TABLE_prompts_v2.md")
    with open(p,"w",encoding="utf-8") as f:
        f.write("# Morphological text prompts per taxon (algae-CLIP v2)\n\n"
                "Three variants are fed to the frozen CLIP text encoder:\n\n"
                "- **short** — one diagnostic sentence\n"
                "- **rich** — the full genus/species description\n"
                "- **discriminative** — rich *plus an explicit contrast* against the taxa the model actually "
                "confuses it with (contrast clauses derived from the v2 confusion matrix)\n\n"
                "The taxon name is prepended at inference time (`\"<taxon>: <text>\"`), so it is omitted below.\n\n"
                "Sources: cyanobacteria — authoritative USGS-based compilation; diatoms — Diatoms of North "
                "America (diatoms.org; Spaulding et al. 2021).\n\n"
                "## Length overview (words)\n\n"
                "| No | Group | Taxon | short | rich | discriminative |\n|---:|:--|:--|--:|--:|--:|\n")
        for i,grp,name,tx in rows:
            f.write(f"| {i} | {grp} | *{name}* | "
                    + " | ".join(str(len(tx[l].split())) for l,_ in KEYS) + " |\n")
        f.write("\n---\n\n## Full text\n\n")
        for i,grp,name,tx in rows:
            f.write(f"### {i}. *{name}* — {grp}\n\n")
            for lab,_ in KEYS:
                f.write(f"**{lab}**\n\n> {tx[lab]}\n\n")
    print("saved",p)

    # ---------- HTML ----------
    def mark(t):
        """highlight the contrast clause(s) that make a prompt discriminative"""
        t=html.escape(t)
        # bold from a contrast cue up to the end of that sentence
        return re.sub(r"((?:Unlike|Like the genera)\b[^.]*\.)", r"<b>\1</b>", t)
    trs=[]
    for i,grp,name,tx in rows:
        cells="".join(f'<td><div class="txt">{mark(tx[l])}</div>'
                      f'<div class="len">{len(tx[l].split())} words</div></td>' for l,_ in KEYS)
        trs.append(f'<tr><td class="num">{i}</td>'
                   f'<td class="grp" style="color:{GC[grp]}">{grp}</td>'
                   f'<td class="tax"><i>{html.escape(name)}</i></td>{cells}</tr>')
    doc=f"""<title>Text prompts per taxon — algae-CLIP v2</title>
<style>
:root{{--fg:#1f2933;--mut:#6b7684;--line:#dde3ea;--bg:#fff;--acc:#6b3fa0}}
@media (prefers-color-scheme:dark){{:root{{--fg:#e6e9ee;--mut:#9aa5b1;--line:#2f3742;--bg:#14181d;--acc:#b799e0}}}}
:root[data-theme="dark"]{{--fg:#e6e9ee;--mut:#9aa5b1;--line:#2f3742;--bg:#14181d;--acc:#b799e0}}
:root[data-theme="light"]{{--fg:#1f2933;--mut:#6b7684;--line:#dde3ea;--bg:#fff;--acc:#6b3fa0}}
body{{background:var(--bg);color:var(--fg);font:15px/1.55 -apple-system,Segoe UI,Roboto,sans-serif;margin:0;padding:26px}}
h1{{font-size:21px;margin:0 0 8px}}
p.sub{{color:var(--mut);margin:0 0 8px;max-width:74em;font-size:13.5px}}
ul.leg{{color:var(--mut);font-size:13px;margin:0 0 18px;padding-left:1.2em;max-width:74em}}
.wrap{{overflow-x:auto;border:1px solid var(--line);border-radius:10px}}
table{{border-collapse:collapse;width:100%;min-width:1120px}}
th,td{{border-bottom:1px solid var(--line);padding:10px 12px;vertical-align:top;text-align:left}}
th{{background:color-mix(in srgb,var(--fg) 7%,transparent);font-size:12px;letter-spacing:.04em;
   text-transform:uppercase;color:var(--mut);position:sticky;top:0}}
td.num{{color:var(--mut);width:2.2em}}
td.grp{{font-weight:600;font-size:12.5px;white-space:nowrap}}
td.tax{{font-weight:600;white-space:nowrap}}
.txt{{font-size:13px;max-width:30em}}
.len{{color:var(--mut);font-size:11px;margin-top:6px}}
b{{color:var(--acc)}}
tr:hover td{{background:color-mix(in srgb,var(--fg) 3%,transparent)}}
</style>
<h1>Morphological text prompts per taxon</h1>
<p class="sub">Three variants per taxon are fed to the frozen CLIP text encoder. The taxon name is prepended
at inference time (<code>"&lt;taxon&gt;: &lt;text&gt;"</code>) and is omitted here.</p>
<ul class="leg">
<li><b style="color:inherit">short</b> — one diagnostic sentence</li>
<li><b style="color:inherit">rich</b> — full genus/species description</li>
<li><b style="color:inherit">discriminative</b> — rich plus an explicit contrast (highlighted) against the
taxa the model actually confuses it with, derived from the v2 confusion matrix</li>
</ul>
<div class="wrap"><table>
<tr><th>#</th><th>Group</th><th>Taxon</th><th>short</th><th>rich</th><th>discriminative</th></tr>
{''.join(trs)}
</table></div>
<p class="sub" style="margin-top:14px">Sources: cyanobacteria — authoritative USGS-based compilation;
diatoms — Diatoms of North America (diatoms.org; Spaulding et al. 2021).</p>"""
    p=os.path.join(OUTD,"TABLE_prompts_v2.html")
    open(p,"w",encoding="utf-8").write(doc); print("saved",p)

    # console overview
    print("\n=== words per prompt ===")
    print(f"{'taxon':26s} {'short':>6s} {'rich':>6s} {'disc':>6s}")
    for i,grp,name,tx in rows:
        print(f"{name:26s} "+" ".join(f"{len(tx[l].split()):6d}" for l,_ in KEYS))

if __name__=="__main__": main()
