"""CMU-VLA-Challenge scene loader, 2D/3D occupancy simulator, LiDAR + BEV observations, and A* expert oracle."""

from __future__ import annotations

import heapq
import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

IGNORED_STRUCTURAL_LABELS = {"floor", "ceiling", "wall", "unknown", "carpet"}

# Objects frequently referenced in CMU-VLA questions across all 15 indoor scenes.
COMMON_INDOOR_LABELS = [
    "sofa",
    "chair",
    "pillow",
    "potted plant",
    "cabinet",
    "tv cabinet",
    "table",
    "coffee table",
    "dining table",
    "round table",
    "bedside table",
    "tea table",
    "dressing table",
    "vase",
    "lamp",
    "picture",
    "window",
    "door",
    "book",
    "bowl",
    "cup",
    "bottle",
    "stool",
    "ottoman",
    "nightstand",
    "kettle",
    "bench",
    "bed",
    "tv",
    "monitor",
    "computer monitor",
    "clock",
    "speaker",
    "trash can",
    "fridge",
    "refrigerator",
    "curtain",
    "fireplace",
    "bookcase",
    "shelf",
    "desk",
    "whiteboard",
    "projector screen",
    "water cooler",
    "guitar",
    "easel",
    "lantern",
    "folding screen",
    "hookah",
    "tray",
    "microwave",
    "magazine",
    "mirror",
    "box",
    "folder",
    "deck chair",
]

# Floor furniture categories whose footprints block robot traversal when constructing layouts.
OBSTACLE_LABELS = {
    "sofa",
    "chair",
    "deck chair",
    "cabinet",
    "tv cabinet",
    "table",
    "coffee table",
    "dining table",
    "round table",
    "bedside table",
    "tea table",
    "dressing table",
    "stool",
    "ottoman",
    "nightstand",
    "bench",
    "bed",
    "bookcase",
    "fridge",
    "refrigerator",
    "desk",
    "folding screen",
    "water cooler",
    "easel",
}


@dataclass
class SceneObject:
    """3D semantic object instance inside a CMU indoor scene."""

    obj_id: int
    label: str
    center: np.ndarray  # (3,) x, y, z in meters
    size: np.ndarray    # (3,) l, w, h in meters
    heading: float = 0.0


@dataclass
class NavTask:
    """Single navigation / object-reference / instruction-following evaluation episode."""

    task_id: str
    scene_name: str
    query: str
    query_type: str  # "object_reference" | "instruction_following"
    start_pose: np.ndarray  # (3,) x, y, yaw
    waypoints: List[np.ndarray]  # sequence of (2,) target xy coordinates
    target_labels: List[str]
    target_obj_ids: List[int] = field(default_factory=list)
    avoid_points: List[np.ndarray] = field(default_factory=list)
    is_real_mesh: bool = False


@dataclass
class CMUScene:
    """Loaded indoor scene with occupancy grid, semantic objects, and real PLY trajectories."""

    name: str
    is_real_mesh: bool
    objects: List[SceneObject]
    origin_xy: np.ndarray  # (2,) world xy of grid[0, 0]
    resolution: float
    occupancy_grid: np.ndarray  # (H, W) uint8: 0=free, 1=occupied
    start_pose: np.ndarray  # (3,)
    expert_trajectories: Dict[str, np.ndarray] = field(default_factory=dict)
    raw_questions: Dict[str, List[str]] = field(default_factory=dict)

    def world_to_grid(self, xy: np.ndarray) -> Tuple[int, int]:
        gx = int(round((float(xy[0]) - float(self.origin_xy[0])) / self.resolution))
        gy = int(round((float(xy[1]) - float(self.origin_xy[1])) / self.resolution))
        h, w = self.occupancy_grid.shape
        gx = max(0, min(w - 1, gx))
        gy = max(0, min(h - 1, gy))
        return gy, gx

    def grid_to_world(self, gy: int, gx: int) -> np.ndarray:
        return np.array(
            [
                float(self.origin_xy[0]) + gx * self.resolution,
                float(self.origin_xy[1]) + gy * self.resolution,
            ],
            dtype=np.float32,
        )

    def is_free_world(self, xy: np.ndarray, radius_m: float = 0.18) -> bool:
        h, w = self.occupancy_grid.shape
        x, y = float(xy[0]), float(xy[1])
        gx_f = (x - float(self.origin_xy[0])) / self.resolution
        gy_f = (y - float(self.origin_xy[1])) / self.resolution
        if gx_f < 0 or gy_f < 0 or gx_f >= w - 1 or gy_f >= h - 1:
            return False
        rad_cells = max(0, int(math.floor(radius_m / self.resolution)))
        cx, cy = int(round(gx_f)), int(round(gy_f))
        for dy in range(-rad_cells, rad_cells + 1):
            for dx in range(-rad_cells, rad_cells + 1):
                ny, nx = cy + dy, cx + dx
                if ny < 0 or ny >= h or nx < 0 or nx >= w:
                    return False
                if self.occupancy_grid[ny, nx] != 0:
                    return False
        return True

    def nearest_free_world(self, xy: np.ndarray, max_radius_m: float = 2.5) -> np.ndarray:
        if self.is_free_world(xy, radius_m=0.10):
            return np.asarray(xy, dtype=np.float32)
        h, w = self.occupancy_grid.shape
        cy, cx = self.world_to_grid(xy)
        max_r = int(math.ceil(max_radius_m / self.resolution))
        best = None
        best_d2 = float("inf")
        for r in range(1, max_r + 1):
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and self.occupancy_grid[ny, nx] == 0:
                        d2 = dy * dy + dx * dx
                        if d2 < best_d2:
                            best_d2 = d2
                            best = self.grid_to_world(ny, nx)
            if best is not None:
                return best
        return self.start_pose[:2].copy()


def parse_ply_xyz(path: str | Path) -> np.ndarray:
    """Parse ASCII PLY vertex x y z coordinates."""
    pts: List[Tuple[float, float, float]] = []
    header_done = False
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not header_done:
                if s == "end_header":
                    header_done = True
                continue
            if not s:
                continue
            parts = s.split()
            if len(parts) >= 3:
                pts.append((float(parts[0]), float(parts[1]), float(parts[2])))
            elif len(parts) == 2:
                pts.append((float(parts[0]), float(parts[1]), 0.0))
    if not pts:
        return np.zeros((0, 3), dtype=np.float32)
    return np.asarray(pts, dtype=np.float32)


def parse_object_list(path: str | Path) -> List[SceneObject]:
    """Parse CMU `object_list.txt` into SceneObject instances."""
    objects: List[SceneObject] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 9:
                continue
            obj_id = int(parts[0])
            cx, cy, cz = float(parts[1]), float(parts[2]), float(parts[3])
            ol, ow, oh = float(parts[4]), float(parts[5]), float(parts[6])
            heading = float(parts[7])
            label = " ".join(parts[8:]).strip().strip('"').lower()
            if label in IGNORED_STRUCTURAL_LABELS:
                continue
            objects.append(
                SceneObject(
                    obj_id=obj_id,
                    label=label,
                    center=np.array([cx, cy, cz], dtype=np.float32),
                    size=np.array([ol, ow, oh], dtype=np.float32),
                    heading=heading,
                )
            )
    return objects


def _extract_candidate_labels(text: str) -> List[str]:
    """Extract known indoor object nouns mentioned in a natural-language query."""
    t = text.lower()
    # Sort longest-first so 'potted plant' matches before 'plant', 'tv cabinet' before 'cabinet'
    ordered = sorted(COMMON_INDOOR_LABELS, key=len, reverse=True)
    found: List[str] = []
    masked = t
    for lbl in ordered:
        pattern = r"\b" + re.escape(lbl) + r"s?\b"
        if re.search(pattern, masked):
            found.append(lbl)
            masked = re.sub(pattern, " ", masked)
    return found


class SceneLoader:
    """Loads CMU `livingroom_1` real geometry + all 15 `questions.json` scenes and PLY trajectories."""

    def __init__(self, data_root: Optional[str | Path] = None, resolution: float = 0.25):
        if data_root is None:
            data_root = Path(__file__).resolve().parent / "data"
        self.data_root = Path(data_root)
        self.resolution = float(resolution)
        self.questions_path = self.data_root / "cmu_questions" / "questions.json"
        self.livingroom_dir = self.data_root / "cmu_scenes" / "livingroom_1"

    def load_all_scenes(self, seed: int = 42) -> Dict[str, CMUScene]:
        with open(self.questions_path, "r", encoding="utf-8") as f:
            q_entries = json.load(f)

        scenes: Dict[str, CMUScene] = {}
        rng = np.random.default_rng(seed)
        for entry in q_entries:
            name = entry["scene"]
            raw_q = entry["questions"]
            trajs = self._load_scene_trajectories(name)
            if name == "livingroom_1" and (self.livingroom_dir / "object_list.txt").exists():
                scenes[name] = self._build_real_livingroom_scene(name, raw_q, trajs)
            else:
                scenes[name] = self._build_synthetic_scene_from_questions(name, raw_q, trajs, rng)
        return scenes

    def _load_scene_trajectories(self, scene_name: str) -> Dict[str, np.ndarray]:
        q_dir = self.data_root / "cmu_questions" / scene_name
        out: Dict[str, np.ndarray] = {}
        for q_tag in ("trajectory_q4.ply", "trajectory_q5.ply"):
            p = q_dir / q_tag
            if p.exists():
                pts = parse_ply_xyz(p)
                if len(pts) > 0:
                    out[q_tag.replace(".ply", "")] = pts[:, :2].astype(np.float32)
        return out

    def _build_real_livingroom_scene(
        self, scene_name: str, raw_q: Dict[str, List[str]], trajs: Dict[str, np.ndarray]
    ) -> CMUScene:
        objs = parse_object_list(self.livingroom_dir / "object_list.txt")
        trav = parse_ply_xyz(self.livingroom_dir / "traversable_area.ply")[:, :2]

        all_xy = [trav] + list(trajs.values())
        pts = np.concatenate(all_xy, axis=0)
        pad = 1.0
        min_x, min_y = float(pts[:, 0].min() - pad), float(pts[:, 1].min() - pad)
        max_x, max_y = float(pts[:, 0].max() + pad), float(pts[:, 1].max() + pad)
        w = int(math.ceil((max_x - min_x) / self.resolution)) + 1
        h = int(math.ceil((max_y - min_y) / self.resolution)) + 1

        # Default occupied, mark traversable points + 1-cell neighborhood as free
        occ = np.ones((h, w), dtype=np.uint8)
        gxs = np.clip(np.round((trav[:, 0] - min_x) / self.resolution).astype(int), 0, w - 1)
        gys = np.clip(np.round((trav[:, 1] - min_y) / self.resolution).astype(int), 0, h - 1)
        for gy, gx in zip(gys, gxs):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = gy + dy, gx + dx
                    if 0 <= ny < h and 0 <= nx < w:
                        occ[ny, nx] = 0

        # Ensure expert trajectories + start pose (0, 0) stay traversable
        for tpts in list(trajs.values()) + [np.array([[0.0, 0.0]], dtype=np.float32)]:
            txs = np.clip(np.round((tpts[:, 0] - min_x) / self.resolution).astype(int), 0, w - 1)
            tys = np.clip(np.round((tpts[:, 1] - min_y) / self.resolution).astype(int), 0, h - 1)
            for gy, gx in zip(tys, txs):
                occ[gy, gx] = 0

        return CMUScene(
            name=scene_name,
            is_real_mesh=True,
            objects=objs,
            origin_xy=np.array([min_x, min_y], dtype=np.float32),
            resolution=self.resolution,
            occupancy_grid=occ,
            start_pose=np.array([0.0, 0.0, -math.pi / 2.0], dtype=np.float32),
            expert_trajectories=trajs,
            raw_questions=raw_q,
        )

    def _build_synthetic_scene_from_questions(
        self,
        scene_name: str,
        raw_q: Dict[str, List[str]],
        trajs: Dict[str, np.ndarray],
        rng: np.random.Generator,
    ) -> CMUScene:
        """Construct a physically consistent indoor grid & 3D semantic layout anchored to real PLY trajectories."""
        if trajs:
            pts = np.concatenate(list(trajs.values()), axis=0)
            min_x = min(float(pts[:, 0].min()), -3.5) - 2.0
            max_x = max(float(pts[:, 0].max()), 3.5) + 2.0
            min_y = min(float(pts[:, 1].min()), -3.5) - 2.0
            max_y = max(float(pts[:, 1].max()), 3.5) + 2.0
        else:
            min_x, max_x, min_y, max_y = -5.0, 5.0, -5.0, 5.0

        w = int(math.ceil((max_x - min_x) / self.resolution)) + 1
        h = int(math.ceil((max_y - min_y) / self.resolution)) + 1
        occ = np.zeros((h, w), dtype=np.uint8)
        # Outer walls
        occ[0, :] = 1
        occ[-1, :] = 1
        occ[:, 0] = 1
        occ[:, -1] = 1

        # Extract mentioned labels from scene's real questions + add distractors for relational grounding
        mentioned: List[str] = []
        for qlist in raw_q.values():
            for q in qlist:
                for lbl in _extract_candidate_labels(q):
                    if lbl not in mentioned:
                        mentioned.append(lbl)
        if len(mentioned) < 8:
            for extra in COMMON_INDOOR_LABELS:
                if extra not in mentioned:
                    mentioned.append(extra)
                if len(mentioned) >= 12:
                    break

        # Protect a 0.65m corridor around start (0,0) and all real PLY trajectory points
        protected_pts = [np.array([0.0, 0.0], dtype=np.float32)]
        for tpts in trajs.values():
            protected_pts.extend(tpts[::5])
        protected_arr = np.asarray(protected_pts, dtype=np.float32)

        objects: List[SceneObject] = []
        obj_id = 0
        # Place repeated instances of key objects so relational queries ("closest to X", "farthest from Y") are non-trivial
        label_pool = list(mentioned)
        for lbl in mentioned[:6]:
            label_pool.append(lbl)

        for lbl in label_pool:
            is_obs = lbl in OBSTACLE_LABELS
            placed = False
            for _ in range(40):
                cx = float(rng.uniform(min_x + 1.0, max_x - 1.0))
                cy = float(rng.uniform(min_y + 1.0, max_y - 1.0))
                d_prot = np.linalg.norm(protected_arr - np.array([cx, cy]), axis=1).min()
                if d_prot < (0.85 if is_obs else 0.50):
                    continue
                if any(np.linalg.norm(o.center[:2] - np.array([cx, cy])) < 0.75 for o in objects):
                    continue
                placed = True
                break
            if not placed:
                continue

            sz = (
                np.array([rng.uniform(0.7, 1.3), rng.uniform(0.6, 1.1), rng.uniform(0.6, 1.0)], dtype=np.float32)
                if is_obs
                else np.array([rng.uniform(0.25, 0.5), rng.uniform(0.25, 0.5), rng.uniform(0.3, 0.7)], dtype=np.float32)
            )
            cz = float(rng.uniform(0.35, 1.4)) if not is_obs else float(sz[2] * 0.5)
            objects.append(
                SceneObject(
                    obj_id=obj_id,
                    label=lbl,
                    center=np.array([cx, cy, cz], dtype=np.float32),
                    size=sz,
                    heading=float(rng.uniform(-math.pi, math.pi)),
                )
            )
            obj_id += 1
            if is_obs:
                gx = int(round((cx - min_x) / self.resolution))
                gy = int(round((cy - min_y) / self.resolution))
                rx = max(1, int(round(0.45 * sz[0] / self.resolution)))
                ry = max(1, int(round(0.45 * sz[1] / self.resolution)))
                occ[max(1, gy - ry) : min(h - 1, gy + ry + 1), max(1, gx - rx) : min(w - 1, gx + rx + 1)] = 1

        # Re-clear real trajectories just in case
        for tpts in trajs.values():
            for px, py in tpts:
                gx = int(round((float(px) - min_x) / self.resolution))
                gy = int(round((float(py) - min_y) / self.resolution))
                if 1 <= gy < h - 1 and 1 <= gx < w - 1:
                    occ[gy, gx] = 0

        start_yaw = float(rng.uniform(-math.pi, math.pi))
        return CMUScene(
            name=scene_name,
            is_real_mesh=False,
            objects=objects,
            origin_xy=np.array([min_x, min_y], dtype=np.float32),
            resolution=self.resolution,
            occupancy_grid=occ,
            start_pose=np.array([0.0, 0.0, start_yaw], dtype=np.float32),
            expert_trajectories=trajs,
            raw_questions=raw_q,
        )

    def build_tasks(
        self,
        scenes: Dict[str, CMUScene],
        tasks_per_scene: int = 12,
        seed: int = 123,
    ) -> List[NavTask]:
        """Create grounded object-reference and instruction-following navigation tasks across all scenes."""
        rng = np.random.default_rng(seed)
        all_tasks: List[NavTask] = []

        for scene_name, scene in sorted(scenes.items()):
            objs = scene.objects
            if len(objs) < 3:
                continue

            # 1) Ground real PLY instruction-following trajectories from questions.json
            inst_qs = scene.raw_questions.get("instruction_following", [])
            for idx, q_key in enumerate(("trajectory_q4", "trajectory_q5")):
                if q_key in scene.expert_trajectories and idx < len(inst_qs):
                    tpts = scene.expert_trajectories[q_key]
                    # Subsample waypoints along real PLY trajectory + final goal
                    mid_pt = scene.nearest_free_world(tpts[len(tpts) // 2])
                    end_pt = scene.nearest_free_world(tpts[-1])
                    lbls = _extract_candidate_labels(inst_qs[idx]) or ["object"]
                    all_tasks.append(
                        NavTask(
                            task_id=f"{scene_name}_real_{q_tag(q_key)}",
                            scene_name=scene_name,
                            query=inst_qs[idx],
                            query_type="instruction_following",
                            start_pose=scene.start_pose.copy(),
                            waypoints=[mid_pt, end_pt],
                            target_labels=lbls,
                            is_real_mesh=scene.is_real_mesh,
                        )
                    )

            # 2) Grounded relational object-reference & multi-waypoint tasks inside scene
            by_label: Dict[str, List[SceneObject]] = {}
            for o in objs:
                by_label.setdefault(o.label, []).append(o)

            for k in range(tasks_per_scene):
                if k % 2 == 0:
                    # Object-reference with spatial relation ("closest to" or "farthest from")
                    tgt = objs[int(rng.integers(0, len(objs)))]
                    cands = by_label[tgt.label]
                    ref = objs[int(rng.integers(0, len(objs)))]
                    if ref.obj_id == tgt.obj_id and len(objs) > 1:
                        ref = objs[(objs.index(tgt) + 1) % len(objs)]
                    if len(cands) > 1:
                        use_closest = bool(rng.integers(0, 2))
                        dists = [float(np.linalg.norm(c.center[:2] - ref.center[:2])) for c in cands]
                        chosen_idx = int(np.argmin(dists) if use_closest else np.argmax(dists))
                        tgt = cands[chosen_idx]
                        rel_phrase = "closest to" if use_closest else "farthest from"
                        query = f"Find the {tgt.label} {rel_phrase} the {ref.label}."
                    else:
                        query = f"Find the {tgt.label} near the {ref.label}."
                    wp = scene.nearest_free_world(tgt.center[:2])
                    start_xy = scene.nearest_free_world(scene.start_pose[:2])
                    if np.linalg.norm(wp - start_xy) < 1.0:
                        # Pick a different start pose for meaningful navigation distance
                        free_cells = np.argwhere(scene.occupancy_grid == 0)
                        if len(free_cells) > 0:
                            pick = free_cells[int(rng.integers(0, len(free_cells)))]
                            start_xy = scene.grid_to_world(int(pick[0]), int(pick[1]))
                    start_yaw = float(rng.uniform(-math.pi, math.pi))
                    all_tasks.append(
                        NavTask(
                            task_id=f"{scene_name}_obj_{k}",
                            scene_name=scene_name,
                            query=query,
                            query_type="object_reference",
                            start_pose=np.array([start_xy[0], start_xy[1], start_yaw], dtype=np.float32),
                            waypoints=[wp],
                            target_labels=[tgt.label, ref.label],
                            target_obj_ids=[tgt.obj_id],
                            is_real_mesh=scene.is_real_mesh,
                        )
                    )
                else:
                    # Multi-waypoint instruction-following task
                    o1 = objs[int(rng.integers(0, len(objs)))]
                    o2 = objs[int(rng.integers(0, len(objs)))]
                    if o2.obj_id == o1.obj_id:
                        o2 = objs[(objs.index(o1) + 1) % len(objs)]
                    wp1 = scene.nearest_free_world(o1.center[:2])
                    wp2 = scene.nearest_free_world(o2.center[:2])
                    query = f"Go near the {o1.label} and then stop at the {o2.label}."
                    start_xy = scene.nearest_free_world(scene.start_pose[:2])
                    start_yaw = float(rng.uniform(-math.pi, math.pi))
                    all_tasks.append(
                        NavTask(
                            task_id=f"{scene_name}_inst_{k}",
                            scene_name=scene_name,
                            query=query,
                            query_type="instruction_following",
                            start_pose=np.array([start_xy[0], start_xy[1], start_yaw], dtype=np.float32),
                            waypoints=[wp1, wp2],
                            target_labels=[o1.label, o2.label],
                            target_obj_ids=[o1.obj_id, o2.obj_id],
                            is_real_mesh=scene.is_real_mesh,
                        )
                    )
        return all_tasks


def q_tag(name: str) -> str:
    return name.replace("trajectory_", "")


def astar_plan(scene: CMUScene, start_xy: np.ndarray, goal_xy: np.ndarray) -> List[np.ndarray]:
    """8-connected A* path planner on the scene occupancy grid with safety clearance cost."""
    start_g = scene.world_to_grid(scene.nearest_free_world(start_xy, max_radius_m=1.5))
    goal_g = scene.world_to_grid(scene.nearest_free_world(goal_xy, max_radius_m=1.5))
    occ = scene.occupancy_grid
    h, w = occ.shape

    def heuristic(a: Tuple[int, int], b: Tuple[int, int]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    # Precompute light obstacle-clearance penalty so expert prefers safe corridors
    neighbors = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, 1.414),
        (-1, 1, 1.414),
        (1, -1, 1.414),
        (1, 1, 1.414),
    ]

    open_heap: List[Tuple[float, Tuple[int, int]]] = [(heuristic(start_g, goal_g), start_g)]
    came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
    g_score: Dict[Tuple[int, int], float] = {start_g: 0.0}
    closed = set()

    while open_heap:
        _, cur = heapq.heappop(open_heap)
        if cur == goal_g:
            path = [scene.grid_to_world(*cur)]
            while cur in came_from:
                cur = came_from[cur]
                path.append(scene.grid_to_world(*cur))
            path.reverse()
            return path
        if cur in closed:
            continue
        closed.add(cur)

        cy, cx = cur
        for dy, dx, step_c in neighbors:
            ny, nx = cy + dy, cx + dx
            if not (0 <= ny < h and 0 <= nx < w):
                continue
            if occ[ny, nx] != 0:
                continue
            # Extra penalty when adjacent to an occupied cell
            adj_occ = 0
            for oy, ox in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ay, ax = ny + oy, nx + ox
                if not (0 <= ay < h and 0 <= ax < w) or occ[ay, ax] != 0:
                    adj_occ += 1
            tentative = g_score[cur] + step_c + 0.15 * adj_occ
            nxt = (ny, nx)
            if tentative < g_score.get(nxt, float("inf")):
                came_from[nxt] = cur
                g_score[nxt] = tentative
                heapq.heappush(open_heap, (tentative + heuristic(nxt, goal_g), nxt))

    # Fallback direct line if disconnected
    return [np.asarray(start_xy, dtype=np.float32), np.asarray(goal_xy, dtype=np.float32)]


class NavigationEnv:
    """Kinematic 2D/3D indoor navigation environment with 36-ray LiDAR and egocentric BEV observations."""

    NUM_RAYS = 36
    LIDAR_MAX_RANGE = 8.0
    BEV_SIZE = 24
    BEV_RES = 0.25  # 6m x 6m local window
    MAX_STEP_M = 0.35
    MAX_DYAW = 0.55

    def __init__(self, scene: CMUScene, max_steps: int = 90):
        self.scene = scene
        self.max_steps = max_steps
        self.pose = scene.start_pose.copy()
        self.step_count = 0
        self.collisions = 0
        self.path_length = 0.0
        self.visited_grid = np.zeros_like(scene.occupancy_grid, dtype=np.float32)
        self.discovered_free = np.zeros_like(scene.occupancy_grid, dtype=np.uint8)
        self.discovered_occ = np.zeros_like(scene.occupancy_grid, dtype=np.uint8)
        self._task: Optional[NavTask] = None
        self._wp_idx = 0

    def reset(self, task: NavTask) -> Dict[str, np.ndarray]:
        self._task = task
        self._wp_idx = 0
        start_xy = self.scene.nearest_free_world(task.start_pose[:2])
        self.pose = np.array([start_xy[0], start_xy[1], float(task.start_pose[2])], dtype=np.float32)
        self.step_count = 0
        self.collisions = 0
        self.path_length = 0.0
        self.visited_grid.fill(0.0)
        self.discovered_free.fill(0)
        self.discovered_occ.fill(0)
        return self.observe()

    def current_goal(self) -> np.ndarray:
        assert self._task is not None
        idx = min(self._wp_idx, len(self._task.waypoints) - 1)
        return self._task.waypoints[idx]

    def step(self, action_local: np.ndarray) -> Tuple[Dict[str, np.ndarray], bool, Dict]:
        """Apply robot-frame action [dx_local, dy_local, dyaw]."""
        act = np.asarray(action_local, dtype=np.float32)
        dx_l, dy_l, dyaw = float(act[0]), float(act[1]), float(act[2])
        norm = math.hypot(dx_l, dy_l)
        if norm > self.MAX_STEP_M:
            scale = self.MAX_STEP_M / (norm + 1e-8)
            dx_l *= scale
            dy_l *= scale
        dyaw = max(-self.MAX_DYAW, min(self.MAX_DYAW, dyaw))

        yaw = float(self.pose[2])
        c, s = math.cos(yaw), math.sin(yaw)
        wx = float(self.pose[0]) + c * dx_l - s * dy_l
        wy = float(self.pose[1]) + s * dx_l + c * dy_l
        new_xy = np.array([wx, wy], dtype=np.float32)

        collided = not self.scene.is_free_world(new_xy, radius_m=0.14)
        if collided:
            self.collisions += 1
            # Slide/stay put and only apply small rotation
            self.pose[2] = _wrap_angle(yaw + 0.5 * dyaw)
        else:
            step_dist = float(np.linalg.norm(new_xy - self.pose[:2]))
            self.path_length += step_dist
            self.pose[0] = new_xy[0]
            self.pose[1] = new_xy[1]
            self.pose[2] = _wrap_angle(yaw + dyaw)

        self.step_count += 1
        gy, gx = self.scene.world_to_grid(self.pose[:2])
        self.visited_grid[gy, gx] = 1.0

        # Check waypoint progression
        assert self._task is not None
        goal = self.current_goal()
        dist_to_wp = float(np.linalg.norm(self.pose[:2] - goal))
        if dist_to_wp <= 0.65 and self._wp_idx < len(self._task.waypoints) - 1:
            self._wp_idx += 1
            goal = self.current_goal()
            dist_to_wp = float(np.linalg.norm(self.pose[:2] - goal))

        reached_final = (
            self._wp_idx == len(self._task.waypoints) - 1 and dist_to_wp <= 0.70
        )
        done = reached_final or self.step_count >= self.max_steps
        obs = self.observe()
        info = {
            "collided": collided,
            "reached": reached_final,
            "dist_to_goal": dist_to_wp,
            "wp_idx": self._wp_idx,
            "num_wps": len(self._task.waypoints),
        }
        return obs, done, info

    def cast_lidar(self) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized 36-ray 360-degree LiDAR scan updating discovered occupancy."""
        rx, ry, ryaw = float(self.pose[0]), float(self.pose[1]), float(self.pose[2])
        step_m = self.scene.resolution * 0.65
        h, w = self.scene.occupancy_grid.shape

        angles = ryaw + (2.0 * math.pi / self.NUM_RAYS) * np.arange(self.NUM_RAYS, dtype=np.float32)
        ca = np.cos(angles)[:, None]  # (36, 1)
        sa = np.sin(angles)[:, None]
        rs = np.arange(step_m, self.LIDAR_MAX_RANGE + 1e-5, step_m, dtype=np.float32)[None, :]  # (1, R)

        px = rx + rs * ca
        py = ry + rs * sa
        gx = np.rint((px - float(self.scene.origin_xy[0])) / self.scene.resolution).astype(np.int32)
        gy = np.rint((py - float(self.scene.origin_xy[1])) / self.scene.resolution).astype(np.int32)

        in_bounds = (gy >= 0) & (gy < h) & (gx >= 0) & (gx < w)
        gy_safe = np.clip(gy, 0, h - 1)
        gx_safe = np.clip(gx, 0, w - 1)
        occ_vals = self.scene.occupancy_grid[gy_safe, gx_safe]
        hit_mask = (~in_bounds) | (occ_vals != 0)

        any_hit = np.any(hit_mask, axis=1)
        first_idx = np.argmax(hit_mask, axis=1)
        num_steps = rs.shape[1]

        ranges = np.where(any_hit, rs[0, first_idx], self.LIDAR_MAX_RANGE).astype(np.float32)
        ray_idx = np.arange(self.NUM_RAYS)
        hit_pts = np.stack(
            [
                np.where(any_hit, px[ray_idx, first_idx], rx + self.LIDAR_MAX_RANGE * ca[:, 0]),
                np.where(any_hit, py[ray_idx, first_idx], ry + self.LIDAR_MAX_RANGE * sa[:, 0]),
            ],
            axis=1,
        ).astype(np.float32)

        # Mark discovered free & occupied cells in batch
        col_indices = np.arange(num_steps)[None, :]
        limit = np.where(any_hit, first_idx, num_steps)[:, None]
        free_mask = (col_indices < limit) & in_bounds
        if np.any(free_mask):
            self.discovered_free[gy_safe[free_mask], gx_safe[free_mask]] = 1

        occ_hit_rays = any_hit & in_bounds[ray_idx, first_idx]
        if np.any(occ_hit_rays):
            r_sel = ray_idx[occ_hit_rays]
            c_sel = first_idx[occ_hit_rays]
            self.discovered_occ[gy_safe[r_sel, c_sel], gx_safe[r_sel, c_sel]] = 1

        return (ranges / self.LIDAR_MAX_RANGE).astype(np.float32), hit_pts

    def visible_objects(self, max_range: float = 6.5) -> List[Tuple[SceneObject, float, float]]:
        """Return scene objects within sensor range & line-of-sight: (obj, dist_m, rel_bearing)."""
        rx, ry, ryaw = float(self.pose[0]), float(self.pose[1]), float(self.pose[2])
        visible: List[Tuple[SceneObject, float, float]] = []
        for obj in self.scene.objects:
            dx = float(obj.center[0]) - rx
            dy = float(obj.center[1]) - ry
            dist = math.hypot(dx, dy)
            if dist > max_range:
                continue
            if self._has_line_of_sight(self.pose[:2], obj.center[:2]):
                bearing = _wrap_angle(math.atan2(dy, dx) - ryaw)
                visible.append((obj, dist, bearing))
        return visible

    def _has_line_of_sight(self, p0: np.ndarray, p1: np.ndarray) -> bool:
        d = float(np.linalg.norm(p1 - p0))
        if d < 0.35:
            return True
        steps = max(2, int(d / (self.scene.resolution * 0.8)))
        for s in range(1, steps):
            t = s / steps
            pt = p0 * (1.0 - t) + p1 * t
            gy, gx = self.scene.world_to_grid(pt)
            if self.scene.occupancy_grid[gy, gx] != 0:
                # Allow seeing an obstacle object itself right at the endpoint
                if s >= steps - 2:
                    return True
                return False
        return True

    def build_egocentric_bev(self, goal_heatmap_world: Optional[np.ndarray] = None) -> np.ndarray:
        """Construct (4, 24, 24) egocentric BEV grid: [free, occ, visited, goal_heatmap]."""
        s = self.BEV_SIZE
        bev = np.zeros((4, s, s), dtype=np.float32)
        rx, ry, ryaw = float(self.pose[0]), float(self.pose[1]), float(self.pose[2])
        cy, s_y = math.cos(ryaw), math.sin(ryaw)
        half = (s - 1) / 2.0
        h, w = self.scene.occupancy_grid.shape

        coords = (np.arange(s, dtype=np.float32) - half) * self.BEV_RES
        lx = coords[None, :]  # (1, s)
        ly = coords[:, None]  # (s, 1)
        wx = rx + cy * lx - s_y * ly
        wy = ry + s_y * lx + cy * ly
        gx = np.rint((wx - float(self.scene.origin_xy[0])) / self.scene.resolution).astype(np.int32)
        gy = np.rint((wy - float(self.scene.origin_xy[1])) / self.scene.resolution).astype(np.int32)
        valid = (gy >= 0) & (gy < h) & (gx >= 0) & (gx < w)
        vy, vx = np.where(valid)
        gy_v, gx_v = gy[vy, vx], gx[vy, vx]
        bev[0, vy, vx] = self.discovered_free[gy_v, gx_v]
        bev[1, vy, vx] = self.discovered_occ[gy_v, gx_v]
        bev[2, vy, vx] = self.visited_grid[gy_v, gx_v]
        if goal_heatmap_world is not None:
            bev[3, vy, vx] = goal_heatmap_world[gy_v, gx_v]
        return bev

    def observe(self, goal_heatmap_world: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        lidar_norm, _ = self.cast_lidar()
        bev = self.build_egocentric_bev(goal_heatmap_world)
        return {
            "pose": self.pose.copy(),
            "lidar": lidar_norm,
            "bev": bev,
        }


def compute_expert_action(pose: np.ndarray, target_xy: np.ndarray) -> np.ndarray:
    """Compute robot-frame action [dx_local, dy_local, dyaw] toward a target world coordinate."""
    dx = float(target_xy[0]) - float(pose[0])
    dy = float(target_xy[1]) - float(pose[1])
    dist = math.hypot(dx, dy)
    yaw = float(pose[2])
    desired_yaw = math.atan2(dy, dx) if dist > 1e-4 else yaw
    dyaw = max(-NavigationEnv.MAX_DYAW, min(NavigationEnv.MAX_DYAW, _wrap_angle(desired_yaw - yaw)))

    c, s = math.cos(-yaw), math.sin(-yaw)
    dx_l = c * dx - s * dy
    dy_l = s * dx + c * dy
    step_cap = min(NavigationEnv.MAX_STEP_M, dist)
    if dist > 1e-6:
        scale = step_cap / dist
        dx_l *= scale
        dy_l *= scale
    return np.array([dx_l, dy_l, dyaw], dtype=np.float32)


def _wrap_angle(ang: float) -> float:
    return (ang + math.pi) % (2.0 * math.pi) - math.pi
