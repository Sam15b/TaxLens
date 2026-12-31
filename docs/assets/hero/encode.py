"""Turns the frames from render.mjs into hero.webp and hero-still.webp (reduced motion).

uv run python docs/assets/hero/encode.py <frames folder>

Every frame is stored whole (kmax=1): WebP's frame reuse leaves smudges behind moving pages.
"""

import sys
from pathlib import Path

from PIL import Image

SIZE = (1000, 500)
FPS = 20

out = Path(__file__).resolve().parents[1]
frames = [
    Image.open(f).convert("RGB").resize(SIZE, Image.Resampling.LANCZOS)
    for f in sorted(Path(sys.argv[1]).glob("*.png"))
]
frames[0].save(
    out / "hero.webp",
    save_all=True,
    append_images=frames[1:],
    duration=1000 // FPS,
    loop=0,
    quality=40,
    method=4,
    kmin=0,
    kmax=1,
)
frames[0].save(out / "hero-still.webp", quality=88, method=6)
