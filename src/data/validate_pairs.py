import os, csv, random
from collections import Counter
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

random.seed(0)
DS = ["CelebAHQ", "CityScapes", "OpenImages", "SUN_RGBD"]
rows = list(csv.DictReader(open("manifests/inp_x_manifest.csv", newline="")))


def load(p, mode="RGB"):
    return np.asarray(Image.open(p).convert(mode), dtype=np.float32)


# ---- 1. Eq. 1 check on edits that have original + standard + mask ----
full = [r for r in rows if r["original"] and r["standard"] and r["mask"]]
print("edits with original+standard+mask:", len(full), "of", len(rows))
sample = random.sample(full, min(300, len(full)))
keys = ["std_vs_orig_outside", "exch_vs_orig_outside", "std_vs_orig_inside",
        "exch_vs_orig_inside", "exch_vs_std_inside", "mask_fraction"]
vals = {k: [] for k in keys}
skipped = 0
first = None
for r in sample:
    O, S, X = load(r["original"]), load(r["standard"]), load(r["exchange"])
    M = load(r["mask"], "L") > 127
    if not (O.shape == S.shape == X.shape) or M.shape != O.shape[:2] or M.all() or not M.any():
        skipped += 1
        continue
    dso = np.abs(S - O).mean(axis=2)
    dxo = np.abs(X - O).mean(axis=2)
    dxs = np.abs(X - S).mean(axis=2)
    vals["std_vs_orig_outside"].append(dso[~M].mean())
    vals["exch_vs_orig_outside"].append(dxo[~M].mean())
    vals["std_vs_orig_inside"].append(dso[M].mean())
    vals["exch_vs_orig_inside"].append(dxo[M].mean())
    vals["exch_vs_std_inside"].append(dxs[M].mean())
    vals["mask_fraction"].append(M.mean())
    if first is None:
        first = (r, O, S, X, M, dso, dxo, dxs)

print("skipped (shape mismatch or empty mask):", skipped)
print("\nmean abs pixel difference (0-255 scale), mean / median over samples:")
for k in keys:
    v = np.array(vals[k])
    if len(v):
        print(f"  {k:24s} {v.mean():8.3f} / {np.median(v):8.3f}")

if first:
    r, O, S, X, M, dso, dxo, dxs = first
    fig, ax = plt.subplots(2, 4, figsize=(16, 8))
    for a, img, t in zip(ax[0], [O, S, X, M], ["original", "standard inpainted", "exchanged", "mask"]):
        a.imshow(img.astype(np.uint8) if img.ndim == 3 else img, cmap="gray")
        a.set_title(t)
    for a, d, t in zip(ax[1], [dso, dxo, dxs], ["|standard - original| x10",
                                                "|exchanged - original| x10",
                                                "|exchanged - standard| x10"]):
        a.imshow(np.clip(d * 10, 0, 255), cmap="magma", vmin=0, vmax=255)
        a.set_title(t)
    ax[1][3].axis("off")
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    plt.tight_layout()
    plt.savefig("reports/figures/eq1_check.png", dpi=80)
    print("\nsaved reports/figures/eq1_check.png for", os.path.basename(r["exchange"]))

# ---- 2. The missing / extra test masks ----
print("\n---- masks ----")
for split in ("train-data", "test-data"):
    p = f"data/inpainting_exchange/{split}/masks/mask_sizes.csv"
    c = Counter(x["folder"] for x in csv.DictReader(open(p, newline="")))
    print(split, "mask_sizes.csv rows per folder:", dict(c))
for ds in DS:
    folder = f"data/inpainting_exchange/test-data/masks/{ds}_masks"
    have = {os.path.splitext(f)[0] for f in os.listdir(folder)}
    used = {r["stem"] for r in rows if r["split"] == "test-data" and r["dataset"] == ds and r["mask"]}
    extra = sorted(have - used)
    print(f"test {ds}: mask files not used by any edit: {len(extra)}", extra[:4])
missing = [r["stem"] for r in rows if r["split"] == "test-data" and r["dataset"] == "CityScapes" and not r["mask"]]
print("test CityScapes edits without a mask:", len(missing), missing[:4])

# ---- 3. Naming of originals vs edits ----
print("\n---- originals naming ----")
for split in ("train-data", "test-data"):
    for ds in DS:
        un = [r for r in rows if r["split"] == split and r["dataset"] == ds and not r["original"]]
        odir = f"data/inpainting_exchange/{split}/data/originals/{ds}"
        print(split, ds, "edits without original:", len(un))
        for r in un[:2]:
            print("   edit stem    :", r["stem"])
        for f in sorted(os.listdir(odir))[:2]:
            print("   original file:", f)
