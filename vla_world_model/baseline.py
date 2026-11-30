"""Faithful baseline representing the original CMU-VLA-Challenge COCO-80 + heuristic pipeline."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from vla_world_model.scene_env import NavigationEnv, SceneObject, compute_expert_action

# Exact subset of indoor labels in the COCO 80-class vocabulary used by off-the-shelf YOLOv8n.
COCO_80_INDOOR_CLASSES = {
    "chair",
    "sofa",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "bottle",
    "cup",
    "bowl",
}


class OriginalCOCOHeuristicBaseline:
    """Models the original YOLOv8n (COCO-80) + LiDAR median depth + greedy waypoint baseline.

    Limitations captured faithfully from `object_detection.py`, `paired_detect_and_depth.py`, and `dummyVLM.cpp`:
      1. Closed-set COCO-80 object detection misses indoor targets like `pillow`, `cabinet`, `tv cabinet`,
         `ottoman`, `nightstand`, `kettle`, `stool`, `lamp`, `picture`, `window`, `door`, `bench`, etc.
      2. No learned spatial-relation model or 3D semantic fusion; greedy string match + nearest match.
      3. No learned dynamics/world model or collision-aware action chunking; simple greedy step + bounce recovery.
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.detected_coco_objects: Dict[int, SceneObject] = {}
        self.frontier_target: Optional[np.ndarray] = None
        self.stagnation_steps = 0
        self.last_pose: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.detected_coco_objects.clear()
        self.frontier_target = None
        self.stagnation_steps = 0
        self.last_pose = None

    def _coco_detectable(self, label: str) -> bool:
        lbl = label.lower().strip()
        if lbl in COCO_80_INDOOR_CLASSES:
            return True
        if lbl == "books":
            return True
        if lbl == "refridgerator":
            return True
        if lbl == "tv remote":
            return True
        return False

    def ground_query_coco_only(self, query: str) -> Optional[np.ndarray]:
        q = query.lower()
        matches: List[SceneObject] = []
        for obj in self.detected_coco_objects.values():
            if obj.label in q or (obj.label == "books" and "book" in q):
                matches.append(obj)
        if not matches:
            return None
        # Original pipeline has no spatial relation graph, so pick first/nearest match
        return matches[0].center[:2].copy()

    def act(self, env: NavigationEnv, query: str, wp_idx: int = 0) -> Tuple[np.ndarray, Dict]:
        # Observe only COCO-80 detectable objects with noisy angular-window depth
        for obj, dist, _ in env.visible_objects(max_range=5.5):
            if self._coco_detectable(obj.label):
                self.detected_coco_objects[obj.obj_id] = obj

        goal_xy = self.ground_query_coco_only(query)

        if self.last_pose is not None and float(np.linalg.norm(env.pose[:2] - self.last_pose)) < 0.06:
            self.stagnation_steps += 1
        else:
            self.stagnation_steps = 0
        self.last_pose = env.pose[:2].copy()

        # Simple backup + turn recovery from dummyVLM.cpp when stuck
        if self.stagnation_steps >= 2:
            self.stagnation_steps = 0
            return np.array([-0.20, 0.0, 0.55], dtype=np.float32), {"grounded_goal": goal_xy}

        if goal_xy is None:
            lidar, hit_pts = env.cast_lidar()
            if self.frontier_target is None or float(np.linalg.norm(env.pose[:2] - self.frontier_target)) < 0.6:
                ray_idx = int(self.rng.integers(0, len(lidar)))
                self.frontier_target = 0.55 * env.pose[:2] + 0.45 * hit_pts[ray_idx]
            target = self.frontier_target
        else:
            target = goal_xy

        act = compute_expert_action(env.pose, target)
        return act, {"grounded_goal": goal_xy}
