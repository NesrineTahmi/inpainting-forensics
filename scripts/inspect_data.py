"""Inspect the structure and content of a data directory."""

import os, sys, random
from collections import Counter, defaultdict
from PIL import Image

root = sys.argv[1] if len(sys.argv) > 1 else "data"

ext_count = Counter()
per_dir = defaultdict(int)
files = []
for d, _, fs in os.walk(root):
    for f in fs:
        p = os.path.join(d, f)
        files.append(p)
        ext_count[os.path.splitext(f)[1].lower()] += 1
        per_dir[os.path.relpath(d, root)] += 1

print("total files:", len(files))
print("extensions:", dict(ext_count))
print("\nfiles per folder (top 40):")
for k, v in sorted(per_dir.items())[:40]:
    print(f"  {v:7d}  {k}")

print("\nrandom samples with size/mode:")
random.seed(0)
imgs = [p for p in files if p.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))]
for p in random.sample(imgs, min(12, len(imgs))):
    try:
        with Image.open(p) as im:
            print(f"  {im.size} {im.mode}  {p}")
    except Exception as e:
        print("  could not open", p, e)
