"""Contact sheet: 4 frames (10/35/60/85 %) of every rendered clip under a directory, one row per clip.
python -m tools.contact_sheet out/samples out/samples/contact_sheet.jpg"""

import os
import sys

from PIL import Image, ImageDraw

root, out = sys.argv[1], sys.argv[2]
clips = []
for dp, _dn, _fn in os.walk(root):
    if os.path.isdir(os.path.join(dp, "frames")) and os.path.exists(os.path.join(dp, "scene.json")):
        clips.append(dp)
clips.sort()
W, H = 400, 225
im = Image.new("RGB", (W * 4, H * len(clips)), (20, 20, 20))
for r, c in enumerate(clips):
    fr = sorted(f for f in os.listdir(os.path.join(c, "frames")) if f.startswith("rgb_"))
    for k, q in enumerate((0.10, 0.35, 0.60, 0.85)):
        f = Image.open(os.path.join(c, "frames", fr[int(q * (len(fr) - 1))])).convert("RGB").resize((W, H))
        if k == 0:
            ImageDraw.Draw(f).text((6, 6), os.path.relpath(c, root), fill=(255, 255, 0))
        im.paste(f, (k * W, r * H))
im.save(out, quality=88)
print(len(clips), "clips ->", out)
