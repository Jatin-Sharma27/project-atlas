"""Contact sheet of a demo video: every N-th frame (camera + top-down), to inspect what the agent did.
Usage: python scripts/video_sheet.py <video.mp4> <out.jpg> [every_n_frames] [start] [end]"""
import sys

import imageio.v2 as imageio
import numpy as np

video, out = sys.argv[1], sys.argv[2]
every = int(sys.argv[3]) if len(sys.argv) > 3 else 30
start = int(sys.argv[4]) if len(sys.argv) > 4 else 0
end = int(sys.argv[5]) if len(sys.argv) > 5 else 10**9
tiles = []
for i, frame in enumerate(imageio.get_reader(video)):
    if i > end:
        break
    if i >= start and (i - start) % every == 0:
        from PIL import Image, ImageDraw            # (no OpenCV: the login node has no libGL)
        img = Image.fromarray(frame[::2, ::2].copy())  # half size: 480 x 444
        ImageDraw.Draw(img).rectangle([0, 0, 110, 20], fill=(0, 0, 0))
        ImageDraw.Draw(img).text((6, 4), f"frame {i}", fill=(255, 255, 0))
        tiles.append(np.asarray(img))
cols = 4
while len(tiles) % cols:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)]
imageio.imwrite(out, np.vstack(rows), quality=85)
print(f"{len(tiles)} tiles -> {out}")
