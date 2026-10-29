"""Video frames: agent camera | task-relevancy overlay, and a top-down map with the Gaussian map, path and goal."""
import cv2
import numpy as np

from atlas_sim.frames import atlas_to_habitat

PANEL_W, PANEL_H = 480, 360          # camera panels (upscaled from 320x240)
MAP_W, MAP_H = 2 * PANEL_W, 480
HEADER_H = 48                        # total frame 960 x 888: both divisible by 8 for the H.264 encoder
DARK, LIGHT, ACCENT = (24, 24, 28), (235, 235, 235), (60, 200, 255)


def _label(img, text, org, scale=0.55, color=LIGHT, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def relevancy_overlay(rgb, relevancy):
    heat = cv2.applyColorMap((np.clip(relevancy, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    return (0.45 * rgb + 0.55 * heat).astype(np.uint8)


class TopDown:
    """Top-down canvas in Habitat (x, z) coordinates, built from the navmesh."""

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

    GOAL_COLORS = {"semantic": (80, 255, 120), "explore": (255, 200, 60), "verify": (255, 90, 255)}

    def render(self, gauss_xy=None, gauss_rel=None, trail=(), goal=None, goal_kind="", regions=(), pose=None, rejected=()):
        img = cv2.resize(self.base, self.size, interpolation=cv2.INTER_NEAREST)
        if gauss_xy is not None and len(gauss_xy):
            colors = cv2.applyColorMap((np.clip(gauss_rel, 0, 1) * 255).astype(np.uint8)[:, None], cv2.COLORMAP_JET)[:, 0, ::-1]
            for (x, y), c in zip(gauss_xy, colors):
                cv2.circle(img, self.px((x, y)), 1, tuple(int(v) for v in c), -1)
        for (x, y), rel in regions:
            cv2.circle(img, self.px((x, y)), 4 + int(6 * min(rel, 1.0)), (255, 255, 255), 1, cv2.LINE_AA)
        if len(trail) > 1:
            pts = np.array([self.px(p) for p in trail], np.int32)
            cv2.polylines(img, [pts], False, ACCENT, 2, cv2.LINE_AA)
        for r in rejected:   # spots the VLM said "no" to
            cv2.drawMarker(img, self.px(r), (255, 70, 70), cv2.MARKER_TILTED_CROSS, 14, 2, cv2.LINE_AA)
        if goal is not None:
            u, v = self.px(goal)
            color = self.GOAL_COLORS.get(goal_kind, (255, 200, 60))
            cv2.drawMarker(img, (u, v), color, cv2.MARKER_STAR, 18, 2, cv2.LINE_AA)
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


def compose(rgb, relevancy, topdown_img, task, step, status, info=""):
    cam = cv2.resize(rgb, (PANEL_W, PANEL_H))
    rel = cv2.resize(relevancy_overlay(rgb, relevancy), (PANEL_W, PANEL_H))
    _label(cam, "Agent camera (RGB)", (10, 24))
    _label(rel, f"Relevancy to '{task}'", (10, 24))
    _label(topdown_img, "Top-down map  |  star: yellow explore, green semantic, magenta checking  |  x: rejected", (10, 24), 0.5)
    header = np.full((HEADER_H, MAP_W, 3), DARK, np.uint8)
    _label(header, f"ATLAS in Habitat  |  task: find {task}  |  step {step}  |  {status}", (12, 28), 0.65, ACCENT, 2)
    frame = np.vstack([header, np.hstack([cam, rel]), topdown_img])
    if info:
        _label(frame, info, (12, frame.shape[0] - 12), 0.5)
    return frame
