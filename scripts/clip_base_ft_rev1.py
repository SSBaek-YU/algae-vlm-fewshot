# -*- coding: utf-8 -*-
"""Base training for revision experiments (same recipe as clip_base_ft_v2.py: CLIP ViT-B/32 image encoder,
frozen text classifier of name templates, CE on 30*cos, AdamW 3e-6, wd 1e-4, batch 64, 15 epochs, seed 0)
but reading the base crops from the project folder and EXCLUDING the genera listed in EXCLUDE (comma-separated).
Env: EXCLUDE=Navicula,Nitzschia,...   OUTW=<path of the saved encoder>
"""
import os, random, time
os.environ["PYTHONUTF8"] = "1"; os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system"
DS = os.path.join(ROOT, "data", "vlcls_v2", "vlcls_ds_v2", "base")
EXCLUDE = set(x for x in os.environ.get("EXCLUDE", "").split(",") if x)
OUTW = os.environ.get("OUTW", os.path.join(ROOT, "data", "vlcls_v2", "rev1", "algae_clip_rev1_base32.pt"))

def main():
    import torch, clip, numpy as np
    from torch import nn
    from torch.utils.data import Dataset, DataLoader
    from PIL import Image
    random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=dev); model = model.float()
    genera = sorted(d for d in os.listdir(DS) if os.path.isdir(os.path.join(DS, d)) and d not in EXCLUDE)
    print("base genera:", len(genera), "excluded:", sorted(EXCLUDE), flush=True)
    templates = [f"a microscopy photograph of {g}, a microalga" for g in genera]
    with torch.no_grad():
        txt = model.encode_text(clip.tokenize(templates).to(dev)).float(); txt = txt / txt.norm(dim=-1, keepdim=True)
    samples = [(os.path.join(DS, g, f), ci) for ci, g in enumerate(genera) for f in sorted(os.listdir(os.path.join(DS, g)))]
    print("base crops:", len(samples), flush=True)
    class CropDS(Dataset):
        def __init__(s, items): s.items = items
        def __len__(s): return len(s.items)
        def __getitem__(s, i):
            p, y = s.items[i]; return preprocess(Image.open(p).convert("RGB")), y
    g = torch.Generator(); g.manual_seed(0)
    dl = DataLoader(CropDS(samples), batch_size=64, shuffle=True, num_workers=0, generator=g)
    for p in model.transformer.parameters(): p.requires_grad = False
    for p in model.token_embedding.parameters(): p.requires_grad = False
    opt = torch.optim.AdamW([p for p in model.visual.parameters()], lr=3e-6, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss(); EP = 15; t0 = time.time()
    for ep in range(EP):
        model.train(); tot = cor = 0; ls = 0.0
        for imgs, ys in dl:
            imgs = imgs.to(dev); ys = ys.to(dev)
            fe = model.encode_image(imgs).float(); fe = fe / fe.norm(dim=-1, keepdim=True)
            logits = 30.0 * fe @ txt.t(); loss = lossf(logits, ys)
            opt.zero_grad(); loss.backward(); opt.step()
            ls += loss.item() * len(ys); tot += len(ys); cor += (logits.argmax(1) == ys).sum().item()
        print(f"  epoch {ep+1}/{EP}  loss {ls/tot:.3f}  base-train-acc {cor/tot:.3f}  ({(time.time()-t0)/60:.1f} min)", flush=True)
    torch.save({"visual": model.visual.state_dict(), "genera": genera}, OUTW)
    print("BASE_DONE ->", OUTW, flush=True)

if __name__ == "__main__":
    main()
