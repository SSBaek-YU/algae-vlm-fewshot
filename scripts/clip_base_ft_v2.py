# -*- coding: utf-8 -*-
"""algae-CLIP: fine-tune CLIP image encoder on BASE genera crops.
Text encoder FROZEN; classify against frozen text embeddings of base class-name
templates (CE with cosine logits). Preserves CLIP joint image-text space so novel
text scenarios still work. Preserves novelty (base only). Saves image-encoder state."""
import os
os.environ["PYTHONUTF8"] = "1"
ROOT = r"C:\Users\Owner\Dropbox\논문\Algae_class\algae_roi_system"
DS = os.path.join(ROOT, "data", "vlcls_v2", "vlcls_ds_v2", "base")
OUTW = os.path.join(ROOT, "data", "vlcls_v2", "algae_clip_v2.pt")

def main():
    import torch, clip, random
    from torch import nn
    from torch.utils.data import Dataset, DataLoader
    from PIL import Image
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=dev)
    model = model.float()

    genera = sorted(d for d in os.listdir(DS) if os.path.isdir(os.path.join(DS, d)))
    print("base genera:", len(genera))
    # frozen text classifier weights
    templates = [f"a microscopy photograph of {g}, a microalga" for g in genera]
    with torch.no_grad():
        tok = clip.tokenize(templates).to(dev)
        txt = model.encode_text(tok).float()
        txt = txt / txt.norm(dim=-1, keepdim=True)   # [C,d] frozen classifier

    samples = []
    for ci, g in enumerate(genera):
        for f in os.listdir(os.path.join(DS, g)):
            samples.append((os.path.join(DS, g, f), ci))
    print("base crops:", len(samples))

    class CropDS(Dataset):
        def __init__(s, items): s.items = items
        def __len__(s): return len(s.items)
        def __getitem__(s, i):
            p, y = s.items[i]
            return preprocess(Image.open(p).convert("RGB")), y
    dl = DataLoader(CropDS(samples), batch_size=64, shuffle=True, num_workers=0)

    # freeze text encoder, train image encoder
    for p in model.transformer.parameters(): p.requires_grad = False
    for p in model.token_embedding.parameters(): p.requires_grad = False
    opt = torch.optim.AdamW([p for p in model.visual.parameters()], lr=3e-6, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    logit_scale = 30.0
    EP = 15
    for ep in range(EP):
        model.train(); tot = 0; cor = 0; ls = 0
        for imgs, ys in dl:
            imgs = imgs.to(dev); ys = ys.to(dev)
            fe = model.encode_image(imgs).float()
            fe = fe / fe.norm(dim=-1, keepdim=True)
            logits = logit_scale * fe @ txt.t()
            loss = lossf(logits, ys)
            opt.zero_grad(); loss.backward(); opt.step()
            ls += loss.item()*len(ys); tot += len(ys); cor += (logits.argmax(1) == ys).sum().item()
        print(f"  epoch {ep+1}/{EP}  loss {ls/tot:.3f}  base-train-acc {cor/tot:.3f}", flush=True)
    torch.save({"visual": model.visual.state_dict(), "genera": genera}, OUTW)
    print("saved algae-CLIP ->", OUTW)
    print("BASE_FT_DONE")

if __name__ == "__main__":
    main()
