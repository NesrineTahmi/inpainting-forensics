"""Match inpainting exchange images to their original source images and standard inpainting images, and write a manifest.csv file with the results.
Also check for missing or extra masks, and for naming of original images vs edits."""
import os, re, sys, csv
from collections import Counter

ROOT = sys.argv[1] if len(sys.argv) > 1 else "data/inpainting_exchange"
DATASETS = ["CelebAHQ", "CityScapes", "OpenImages", "SUN_RGBD"]
PAT = re.compile(r"^(?P<stem>.+)_(?P<ds>CelebAHQ|CityScapes|OpenImages|SUN_RGBD)_(?P<model>.+?)(?:_simple)?$")


def stems(folder):
    if not os.path.isdir(folder):
        return {}
    return {os.path.splitext(f)[0]: os.path.join(folder, f)
            for f in os.listdir(folder) if f.lower().endswith(".jpg")}


def find_original(stem, originals):
    parts = stem.split("_")
    for k in range(len(parts), 0, -1):
        cand = "_".join(parts[:k])
        if cand in originals:
            return cand
    return None


rows = []
for split in ("train-data", "test-data"):
    base = os.path.join(ROOT, split)
    all_masks = {}
    for ds in DATASETS:
        for s, p in stems(os.path.join(base, "masks", f"{ds}_masks")).items():
            all_masks.setdefault(s, []).append((ds, p))
    for ds in DATASETS:
        exch = stems(os.path.join(base, "data", "inpainting_exchange", ds))
        std = stems(os.path.join(base, "data", "standard_inpainting", ds))
        orig = stems(os.path.join(base, "data", "originals", ds))
        own_masks = stems(os.path.join(base, "masks", f"{ds}_masks"))
        for name, ep in exch.items():
            m = PAT.match(name)
            if not m:
                print("UNPARSED:", name)
                continue
            stem, model = m["stem"], m["model"]
            sname = name[:-7] if name.endswith("_simple") else name
            src = find_original(stem, orig)
            mp, note = "", ""
            if stem in own_masks:
                mp = own_masks[stem]
            elif stem in all_masks:
                note = "mask_in_" + all_masks[stem][0][0]
                mp = all_masks[stem][0][1]
            rows.append(dict(split=split, dataset=ds, model=model, stem=stem,
                             source=src or "", exchange=ep,
                             standard=std.get(sname, ""), mask=mp, mask_note=note,
                             original=orig.get(src, "") if src else ""))

print(f"{'split':11}{'dataset':12}{'n':>6}{'std':>7}{'mask':>7}{'misplaced':>10}{'orig':>7}{'sources':>8}")
for split in ("train-data", "test-data"):
    for ds in DATASETS:
        r = [x for x in rows if x["split"] == split and x["dataset"] == ds]
        print(f"{split:11}{ds:12}{len(r):6}{sum(bool(x['standard']) for x in r):7}"
              f"{sum(bool(x['mask']) for x in r):7}{sum(bool(x['mask_note']) for x in r):10}"
              f"{sum(bool(x['original']) for x in r):7}{len({x['source'] for x in r if x['source']}):8}")
        print("   models:", dict(Counter(x["model"] for x in r)))

print("\nsource images shared between train and test:")
for ds in DATASETS:
    tr = {x["source"] for x in rows if x["split"] == "train-data" and x["dataset"] == ds and x["source"]}
    te = {x["source"] for x in rows if x["split"] == "test-data" and x["dataset"] == ds and x["source"]}
    print(f"  {ds}: {len(tr & te)}")

print("\nexamples of rows missing something:")
for key in ("standard", "mask", "original"):
    bad = [x for x in rows if not x[key]][:3]
    for x in bad:
        print(f"  no {key}:", os.path.basename(x["exchange"]))

os.makedirs("manifests", exist_ok=True)
manifest_path = os.path.join("manifests", "inp_x_manifest.csv")
with open(manifest_path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("\nwrote", manifest_path, "with", len(rows), "rows")
