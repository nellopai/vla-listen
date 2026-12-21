"""Side-by-side GIF: same Italian instruction, aug (word embeddings) vs codeaug (LaBSE code input), task 1, ep 0."""
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = sys.argv[1] if len(sys.argv) > 1 else "it_side_by_side.gif"
RUNS = [
    ("aug_it_task1_ep0.mp4", "Fine-tuned on English paraphrases", "2% on Italian", False),
    ("codeaug_it_task1_ep0.mp4", "+ multilingual sentence encoder", "57% on Italian", True),
]
INSTR = "“metti la scodella sul piano cottura”  (put the bowl on the stove)"
STEP, FPS, HOLD = 2, 20, 2.5   # 20 fps source, every 2nd frame -> 2x speed
S, GAP = 360, 8
TOP_H, TITLE_H, FOOT_H = 40, 46, 30
W = 2 * S + GAP
H = TOP_H + TITLE_H + S + FOOT_H
DARK, GREY, GREEN, RED = (18, 46, 83), (110, 110, 110), (22, 140, 60), (200, 40, 40)
FONT = "/usr/share/fonts/opentype/inter/Inter-{}.otf"
F_INSTR, F_TITLE, F_RATE = (ImageFont.truetype(FONT.format(w), s) for w, s in
                            (("SemiBold", 16), ("Medium", 14), ("Regular", 13)))
F_TAG, F_FOOT = ImageFont.truetype(FONT.format("SemiBold"), 20), ImageFont.truetype(FONT.format("Regular"), 12)


def read_frames(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, S, S, 3)


videos = [read_frames(f) for f, *_ in RUNS]
n = max(len(v) for v in videos)
idx = list(range(0, n, STEP)) + [n - 1] * int(HOLD * FPS)
frames = []
for i in idx:
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((W // 2, TOP_H // 2 + 2), INSTR, fill=DARK, font=F_INSTR, anchor="mm")
    for k, ((_, title, rate, ok), vid) in enumerate(zip(RUNS, videos)):
        x = k * (S + GAP)
        d.text((x + S // 2, TOP_H + 14), title, fill=DARK, font=F_TITLE, anchor="mm")
        d.text((x + S // 2, TOP_H + 33), rate, fill=GREEN if ok else RED, font=F_RATE, anchor="mm")
        img.paste(Image.fromarray(vid[min(i, len(vid) - 1)]), (x, TOP_H + TITLE_H))
        if i >= len(vid) - 1:
            tag, col = ("✓ done", GREEN) if ok else ("✗ time out", RED)
            tw = d.textlength(tag, font=F_TAG)
            y0 = TOP_H + TITLE_H + 10
            d.rounded_rectangle((x + S - tw - 30, y0, x + S - 10, y0 + 34), 8, fill="white")
            d.text((x + S - 20, y0 + 17), tag, fill=col, font=F_TAG, anchor="rm")
    d.text((W // 2, H - FOOT_H // 2), "SmolVLA on LIBERO-Goal · both trained on English only · same start · 2x speed",
           fill=GREY, font=F_FOOT, anchor="mm")
    frames.append(img)

pal = frames[-1].quantize(colors=122, method=Image.Quantize.MEDIANCUT)
fixed = [GREEN, RED, DARK, GREY, (255, 255, 255), (0, 0, 0)]
pal.putpalette(pal.getpalette()[: 3 * 122] + [c for rgb in fixed for c in rgb])
frames = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
frames[0].save(OUT, save_all=True, append_images=frames[1:], duration=1000 // FPS, loop=0, optimize=True)
print(OUT, len(frames), "frames")
