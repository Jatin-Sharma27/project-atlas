"""Video frames: camera | CLIP relevancy | LLaVA evidence, over a top-down map with the Gaussian map, path and goals."""
import cv2
import numpy as np

from atlas_sim.frames import atlas_to_habitat

PANEL_W, PANEL_H = 320, 240          # three camera-sized panels side by side
MAP_W, MAP_H = 3 * PANEL_W, 480
HEADER_H = 48
GRAPH_H = 152                        # live graph strip; total frame 960 x 920: both divisible by 8 for H.264
DARK, LIGHT, ACCENT = (24, 24, 28), (235, 235, 235), (60, 200, 255)


def _label(img, text, org, scale=0.5, color=LIGHT, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def relevancy_overlay(rgb, relevancy):
    heat = cv2.applyColorMap((np.clip(relevancy, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    return (0.45 * rgb + 0.55 * heat).astype(np.uint8)


class TopDown:
    """Top-down canvas in Habitat (x, z) coordinates, built from the navmesh."""
    GOAL_COLORS = {"semantic": (80, 255, 120), "explore": (255, 200, 60), "verify": (255, 90, 255),
                   "final": (80, 255, 120)}

    def __init__(self, nav_grid, origin_hab, mpp):
        self.mpp, self.origin = mpp, origin_hab
        base = np.where(nav_grid[..., None], np.array([70, 70, 78], np.uint8), np.array(DARK, np.uint8))
        self.base = base.astype(np.uint8)
        h, w = nav_grid.shape
        self.scale = min(MAP_W / w, MAP_H / h)
        self.size = (int(w * self.scale), int(h * self.scale))

    def px(self, atlas_xy):
        """ATLAS (x, y) -> canvas pixel (u, v)."""
        p = atlas_to_habitat([atlas_xy[0], atlas_xy[1], 0.0])
        return (int((p[0] - self.origin[0]) / self.mpp * self.scale), int((p[2] - self.origin[2]) / self.mpp * self.scale))

    def render(self, gauss_xy=None, gauss_rel=None, trail=(), goal=None, goal_kind="", regions=(), pose=None,
               rejected=(), targets=()):
        img = cv2.resize(self.base, self.size, interpolation=cv2.INTER_NEAREST)
        if gauss_xy is not None and len(gauss_xy):
            colors = cv2.applyColorMap((np.clip(gauss_rel, 0, 1) * 255).astype(np.uint8)[:, None], cv2.COLORMAP_JET)[:, 0, ::-1]
            for (x, y), c in zip(gauss_xy, colors):
                cv2.circle(img, self.px((x, y)), 1, tuple(int(v) for v in c), -1)
        for (x, y), rel in regions:
            cv2.circle(img, self.px((x, y)), 4 + int(6 * min(rel, 1.0)), (255, 255, 255), 1, cv2.LINE_AA)
        for t in targets:     # hand-labelled ground truth (the agent doesn't see these)
            cv2.drawMarker(img, self.px(t), (0, 230, 230), cv2.MARKER_DIAMOND, 14, 2, cv2.LINE_AA)
        if len(trail) > 1:
            pts = np.array([self.px(p) for p in trail], np.int32)
            cv2.polylines(img, [pts], False, ACCENT, 2, cv2.LINE_AA)
        for r in rejected:   # spots the VLM said "no" to
            cv2.drawMarker(img, self.px(r), (255, 70, 70), cv2.MARKER_TILTED_CROSS, 14, 2, cv2.LINE_AA)
        if goal is not None:
            cv2.drawMarker(img, self.px(goal), self.GOAL_COLORS.get(goal_kind, (255, 200, 60)), cv2.MARKER_STAR, 18, 2, cv2.LINE_AA)
        if pose is not None:
            (x, y), heading = pose
            u, v = self.px((x, y))
            tip = self.px((x + 0.6 * np.cos(heading), y + 0.6 * np.sin(heading)))
            cv2.circle(img, (u, v), 6, (255, 80, 80), -1, cv2.LINE_AA)
            cv2.arrowedLine(img, (u, v), tip, (255, 80, 80), 2, cv2.LINE_AA, tipLength=0.4)
        canvas = np.full((MAP_H, MAP_W, 3), DARK, np.uint8)
        oy, ox = (MAP_H - img.shape[0]) // 2, (MAP_W - img.shape[1]) // 2
        canvas[oy:oy + img.shape[0], ox:ox + img.shape[1]] = img
        return canvas


def llava_tile(llava):
    """LLaVA panel: occlusion evidence ('which parts its answer depends on') for the latest question."""
    if llava is None:
        tile = np.full((PANEL_H, PANEL_W, 3), DARK, np.uint8)
        _label(tile, "LLaVA: not asked yet", (10, 130))
        return tile
    if llava.get("why") is None:      # Part 2 Step 5: the imagined view, shown as rendered (black = never mapped)
        tile = np.ascontiguousarray(llava["image"]).copy()
    else:
        tile = relevancy_overlay(llava["image"], llava["why"] / max(llava["why"].max(), 1e-6))
    if llava["box"] is not None:
        x0, y0, s = llava["box"]
        cv2.rectangle(tile, (x0, y0), (x0 + s - 1, y0 + s - 1), (255, 90, 255), 2)
    _label(tile, f"step {llava['step']}  P(yes) = {llava['p_yes']:.2f}", (8, PANEL_H - 10), 0.5, ACCENT)
    return tile


def timeline(series, max_steps):
    """Live graph strip: true distance to the target (white), CLIP's top score in view (cyan), target actually in view
    (green band), LLaVA P(yes) at each question (magenta dots) with the 0.5 decision line."""
    img = np.full((GRAPH_H, MAP_W, 3), (18, 18, 22), np.uint8)
    x0, x1, y0, y1 = 60, MAP_W - 70, 22, GRAPH_H - 18          # plot area
    sx = lambda t: int(x0 + (x1 - x0) * t / max(max_steps - 1, 1))
    sy01 = lambda v: int(y1 - (y1 - y0) * float(np.clip(v, 0, 1)))
    dmax = max([d for d in series["dist"] if d is not None] + [4.0])
    syd = lambda d: int(y1 - (y1 - y0) * min(d / dmax, 1.0))
    for t, vis in enumerate(series["vis"]):
        if vis:
            cv2.line(img, (sx(t), y0), (sx(t), y1), (30, 90, 40), max(1, (x1 - x0) // max_steps + 1))
    cv2.rectangle(img, (x0, y0), (x1, y1), (70, 70, 80), 1)
    for xx in range(x0, x1, 12):                               # 0.5 decision line (dashed)
        cv2.line(img, (xx, sy01(0.5)), (xx + 5, sy01(0.5)), (160, 90, 160), 1)
    d = [(sx(t), syd(v)) for t, v in enumerate(series["dist"]) if v is not None]
    if len(d) > 1:
        cv2.polylines(img, [np.array(d, np.int32)], False, (235, 235, 235), 2, cv2.LINE_AA)
    c = [(sx(t), sy01(v)) for t, v in enumerate(series["clip"]) if v is not None]
    if len(c) > 1:
        cv2.polylines(img, [np.array(c, np.int32)], False, (60, 200, 255), 1, cv2.LINE_AA)
    for t, p in series["vlm"]:
        cv2.circle(img, (sx(t), sy01(p)), 5, (255, 90, 255), -1, cv2.LINE_AA)
    _label(img, f"{dmax:.0f} m", (8, y0 + 10), 0.4)
    _label(img, "0", (40, y1 + 4), 0.4)
    _label(img, "1.0", (x1 + 6, y0 + 10), 0.4)
    _label(img, "0.5", (x1 + 6, sy01(0.5) + 4), 0.4, (200, 120, 200))
    _label(img, "distance to real target (white) | CLIP top score (cyan) | target in view (green) | LLaVA P(yes) (magenta)",
           (x0, 14), 0.4)
    _label(img, f"step {len(series['dist']) - 1} / {max_steps}", (x0, GRAPH_H - 3), 0.4)
    return img


def compose(rgb, relevancy, topdown_img, task, step, status, info="", llava=None, clip_label="CLIP",
            series=None, max_steps=400, clip_words=None):
    cam, rel, lla = rgb.copy(), relevancy_overlay(rgb, relevancy), llava_tile(llava)
    _label(cam, "Agent camera", (8, 18))
    _label(rel, f"{clip_label}: {clip_words}" if clip_words else f"{clip_label}: '{task}'", (8, 18))
    _label(lla, (llava or {}).get("title", "LLaVA: what its answer rests on"), (8, 18))
    _label(topdown_img, "map | stars: yellow explore, green semantic, magenta checking | x rejected | cyan = real target",
           (8, 18), 0.45)
    header = np.full((HEADER_H, MAP_W, 3), DARK, np.uint8)
    _label(header, f"ATLAS in Habitat  |  find {task}  |  step {step}  |  {status}", (12, 30), 0.65, ACCENT, 2)
    if info:
        _label(topdown_img, info, (12, MAP_H - 12), 0.5)
    rows = [header, np.hstack([cam, rel, lla]), topdown_img]
    if series is not None:
        rows.append(timeline(series, max_steps))
    return np.vstack(rows)
