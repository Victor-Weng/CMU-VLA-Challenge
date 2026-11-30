"""Open-vocabulary 3D semantic map and contrastive text-object grounding encoder."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from vla_world_model.scene_env import CMUScene, SceneObject


# Synonym & paraphrase pairs for contrastive open-vocabulary indoor grounding.
INDOOR_SYNONYM_GROUPS: List[List[str]] = [
    ["sofa", "couch", "settee", "loveseat"],
    ["chair", "armchair", "seat", "desk chair", "black chair", "blue chair"],
    ["deck chair", "lounge chair", "patio chair"],
    ["potted plant", "plant", "houseplant", "flower pot", "fern"],
    ["vase", "flower vase", "ceramic vase", "urn"],
    ["cabinet", "cupboard", "storage cabinet", "sideboard"],
    ["tv cabinet", "tv stand", "media console", "entertainment center"],
    ["table", "desk", "worktable"],
    ["coffee table", "tea table", "center table"],
    ["dining table", "kitchen table"],
    ["round table", "circular table"],
    ["bedside table", "nightstand", "night table"],
    ["dressing table", "vanity table", "vanity"],
    ["pillow", "cushion", "throw pillow", "red pillow", "black pillow"],
    ["sofa pillows", "couch cushions", "sofa cushions"],
    ["lamp", "table lamp", "desk lamp", "floor lamp"],
    ["ceiling lamp", "chandelier", "overhead light"],
    ["picture", "painting", "framed picture", "wall art", "framed records"],
    ["calligraphy paintings", "scroll painting", "wall calligraphy"],
    ["window", "glass window", "window frame"],
    ["door", "doorway", "door frame", "exit"],
    ["trash can", "garbage bin", "waste basket", "bin"],
    ["fridge", "refrigerator", "refridgerator", "icebox"],
    ["tv", "television", "flatscreen"],
    ["computer monitor", "monitor", "display screen"],
    ["stool", "footstool", "bar stool"],
    ["ottoman", "pouf", "footrest"],
    ["bookcase", "bookshelf", "shelf", "display ledge"],
    ["curtain", "drape", "window curtain"],
    ["kettle", "teapot", "water kettle"],
    ["cup", "mug", "paper cup", "coffee cup"],
    ["bowl", "dish", "plate"],
    ["bottle", "beer bottle", "glass bottle"],
    ["book", "books", "magazine", "folder"],
    ["clock", "wall clock", "desk clock"],
    ["speaker", "audio speaker", "loudspeaker"],
    ["bench", "wooden bench"],
    ["bed", "mattress", "king bed"],
    ["fireplace", "hearth", "mantel"],
    ["guitar", "acoustic guitar"],
    ["easel", "painting easel"],
    ["lantern", "paper lantern"],
    ["folding screen", "room divider", "paravent"],
    ["whiteboard", "dry erase board"],
    ["projector screen", "projection screen"],
    ["water cooler", "water dispenser"],
    ["microwave", "microwave oven"],
    ["mirror", "wall mirror"],
    ["pyramid candle holder", "candle holder", "ball candle holder"],
    ["crystal ball decoration", "sphere decoration", "globe ornament"],
    ["fossil decoration", "stone decoration", "bird decoration", "trophy decoration"],
    ["hookah", "water pipe"],
    ["tray", "serving tray"],
]


def _char_ngrams(text: str, min_n: int = 3, max_n: int = 4) -> List[str]:
    clean = re.sub(r"[^a-z0-9 ]+", " ", text.lower()).strip()
    tokens = clean.split()
    feats: List[str] = []
    for tok in tokens:
        feats.append(f"w:{tok}")
        padded = f"<{tok}>"
        for n in range(min_n, max_n + 1):
            if len(padded) >= n:
                for i in range(len(padded) - n + 1):
                    feats.append(f"c:{padded[i:i+n]}")
    return feats or ["w:<unk>"]


def hash_ngrams(text: str, num_buckets: int = 2048) -> torch.Tensor:
    """Hash character n-grams & words into a sparse normalized bag-of-ngrams vector."""
    vec = np.zeros((num_buckets,), dtype=np.float32)
    for feat in _char_ngrams(text):
        # Deterministic FNV-1a 32-bit hash (invariant across Python processes)
        h = 2166136261
        for ch in feat.encode("utf-8"):
            h ^= ch
            h = (h * 16777619) & 0xFFFFFFFF
        vec[h % num_buckets] += 1.0
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return torch.from_numpy(vec)


class SubwordSemanticEncoder(nn.Module):
    """Lightweight trainable open-vocabulary encoder mapping text/labels to L2-normalized 64-d embeddings."""

    def __init__(self, num_buckets: int = 2048, embed_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.num_buckets = num_buckets
        self.embed_dim = embed_dim
        self.net = nn.Sequential(
            nn.Linear(num_buckets, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self._cache: Dict[str, torch.Tensor] = {}

    def forward(self, hashed_inputs: torch.Tensor) -> torch.Tensor:
        emb = self.net(hashed_inputs)
        return F.normalize(emb, dim=-1)

    @torch.no_grad()
    def encode_texts(self, texts: Sequence[str], device: Optional[torch.device] = None) -> torch.Tensor:
        self.eval()
        if device is None:
            device = next(self.parameters()).device
        missing = [t for t in texts if t not in self._cache]
        if missing:
            batch = torch.stack([hash_ngrams(t, self.num_buckets) for t in missing], dim=0).to(device)
            embs = self.forward(batch).cpu()
            for t, e in zip(missing, embs):
                self._cache[t] = e
        return torch.stack([self._cache[t] for t in texts], dim=0).to(device)

    def clear_cache(self) -> None:
        self._cache.clear()


def train_contrastive_semantic_encoder(
    epochs: int = 60,
    lr: float = 3e-3,
    seed: int = 42,
    device: str = "cpu",
) -> Tuple[SubwordSemanticEncoder, Dict[str, float]]:
    """Train SubwordSemanticEncoder with InfoNCE on indoor object synonyms & spatial phrases."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    enc = SubwordSemanticEncoder().to(device)
    opt = torch.optim.AdamW(enc.parameters(), lr=lr, weight_decay=1e-4)

    # Build positive pairs from synonym groups + noisy spatial context paraphrases
    anchors: List[str] = []
    positives: List[str] = []
    prefixes = ["", "the ", "a ", "find the ", "red ", "small ", "wooden "]
    for grp in INDOOR_SYNONYM_GROUPS:
        for i in range(len(grp)):
            for j in range(len(grp)):
                anchors.append(grp[i])
                positives.append(grp[j])
                p = prefixes[int(rng.integers(0, len(prefixes)))]
                anchors.append(f"{p}{grp[i]}".strip())
                positives.append(grp[j])

    a_vecs = torch.stack([hash_ngrams(t) for t in anchors], dim=0).to(device)
    p_vecs = torch.stack([hash_ngrams(t) for t in positives], dim=0).to(device)

    n = len(anchors)
    batch_size = min(128, n)
    temp = 0.08
    last_loss = 0.0

    enc.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        epoch_loss = 0.0
        steps = 0
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            if len(idx) < 4:
                continue
            za = enc(a_vecs[idx])
            zp = enc(p_vecs[idx])
            logits = (za @ zp.T) / temp
            labels = torch.arange(len(idx), device=device)
            loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += float(loss.item())
            steps += 1
        last_loss = epoch_loss / max(1, steps)

    enc.clear_cache()
    enc.eval()
    return enc, {"contrastive_final_loss": float(last_loss)}


@dataclass
class FusedObjectNode:
    """3D semantic map node fused across multiple sensor observations."""

    node_id: int
    label: str
    center: np.ndarray  # (3,)
    embedding: np.ndarray  # (D,) L2-normalized
    observations: int = 1


class OpenVocabSemanticMap3D:
    """Pose-aligned incremental 3D open-vocabulary semantic map + spatial relation grounder."""

    def __init__(
        self,
        scene: CMUScene,
        encoder: SubwordSemanticEncoder,
        merge_radius_m: float = 0.45,
        ema_alpha: float = 0.35,
    ):
        self.scene = scene
        self.encoder = encoder
        self.merge_radius_m = merge_radius_m
        self.ema_alpha = ema_alpha
        self.nodes: List[FusedObjectNode] = []
        self._next_id = 0
        self._heatmap_cache: Dict[Tuple[int, int, float], np.ndarray] = {}

    def reset(self) -> None:
        self.nodes.clear()
        self._next_id = 0
        self._heatmap_cache.clear()

    def update_from_observations(
        self,
        observed_objects: Sequence[Tuple[SceneObject, float, float]],
        robot_pose: np.ndarray,
        noise_std_m: float = 0.06,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        """Project observed (object, dist, bearing) into 3D world frame and EMA-fuse into map nodes."""
        if not observed_objects:
            return
        labels = [obj.label for obj, _, _ in observed_objects]
        embs = self.encoder.encode_texts(labels).detach().cpu().numpy()

        rx, ry, ryaw = float(robot_pose[0]), float(robot_pose[1]), float(robot_pose[2])
        for (obj, dist, bearing), emb in zip(observed_objects, embs):
            ang = ryaw + bearing
            jitter = rng.normal(0.0, noise_std_m, size=2) if rng is not None else np.zeros(2)
            wx = rx + dist * math.cos(ang) + float(jitter[0])
            wy = ry + dist * math.sin(ang) + float(jitter[1])
            wz = float(obj.center[2])
            meas_xyz = np.array([wx, wy, wz], dtype=np.float32)

            # Match existing node by Euclidean proximity + semantic cosine similarity
            best_node = None
            best_d = self.merge_radius_m
            for node in self.nodes:
                d = float(np.linalg.norm(node.center[:2] - meas_xyz[:2]))
                sim = float(np.dot(node.embedding, emb))
                if d < best_d and sim > 0.72:
                    best_d = d
                    best_node = node

            if best_node is not None:
                a = self.ema_alpha
                best_node.center = ((1.0 - a) * best_node.center + a * meas_xyz).astype(np.float32)
                fused_emb = (1.0 - a) * best_node.embedding + a * emb
                nrm = float(np.linalg.norm(fused_emb))
                if nrm > 1e-6:
                    best_node.embedding = (fused_emb / nrm).astype(np.float32)
                best_node.observations += 1
            else:
                self.nodes.append(
                    FusedObjectNode(
                        node_id=self._next_id,
                        label=obj.label,
                        center=meas_xyz,
                        embedding=emb.astype(np.float32),
                        observations=1,
                    )
                )
                self._next_id += 1

    def ground_query(self, query: str) -> Tuple[Optional[FusedObjectNode], float, List[np.ndarray]]:
        """Ground natural-language spatial query against the 3D semantic map.

        Returns (best_target_node, confidence, ordered_waypoint_candidates).
        """
        if not self.nodes:
            return None, 0.0, []

        clauses = _parse_query_clauses(query)
        node_embs = np.stack([n.embedding for n in self.nodes], axis=0)  # (N, D)
        waypoints: List[np.ndarray] = []
        best_primary: Optional[FusedObjectNode] = None
        best_conf = 0.0

        for clause in clauses:
            tgt_text = clause["target"]
            ref_text = clause.get("ref")
            relation = clause.get("relation")

            t_emb = self.encoder.encode_texts([tgt_text])[0].detach().cpu().numpy()
            tgt_sims = node_embs @ t_emb  # (N,)

            if ref_text:
                r_emb = self.encoder.encode_texts([ref_text])[0].detach().cpu().numpy()
                ref_sims = node_embs @ r_emb
                top_ref_thresh = float(ref_sims.max()) - 0.08
                ref_indices = [i for i in range(len(self.nodes)) if float(ref_sims[i]) >= top_ref_thresh]
                ref_positions = np.stack([self.nodes[i].center[:2] for i in ref_indices], axis=0)
                node_xy = np.stack([n.center[:2] for n in self.nodes], axis=0)
                dists = np.linalg.norm(node_xy[:, None, :] - ref_positions[None, :, :], axis=-1).min(axis=1)
                max_d = max(float(dists.max()), 1.0)
                if relation == "farthest":
                    spatial_bonus = 0.25 * (dists / max_d)
                else:
                    spatial_bonus = 0.25 * (1.0 - dists / max_d)
                self_mask = np.zeros_like(tgt_sims)
                for ri in ref_indices:
                    if float(tgt_sims[ri]) < 0.85:
                        self_mask[ri] = -0.5
                scores = tgt_sims + spatial_bonus + self_mask
            else:
                scores = tgt_sims

            best_idx = int(np.argmax(scores))
            chosen = self.nodes[best_idx]
            conf = float(max(0.0, min(1.0, tgt_sims[best_idx])))
            wp = self.scene.nearest_free_world(chosen.center[:2])
            waypoints.append(wp)
            if best_primary is None:
                best_primary = chosen
                best_conf = conf

        return best_primary, best_conf, waypoints

    def render_goal_heatmap(self, goal_xy: Optional[np.ndarray], sigma_m: float = 0.75) -> np.ndarray:
        """Render cached Gaussian belief heatmap (H, W) over world grid centered at current grounded goal."""
        h, w = self.scene.occupancy_grid.shape
        if goal_xy is None:
            return np.zeros((h, w), dtype=np.float32)
        gy, gx = self.scene.world_to_grid(goal_xy)
        key = (gy, gx, round(float(sigma_m), 3))
        if key in self._heatmap_cache:
            return self._heatmap_cache[key]
        sigma_cells = max(1.0, sigma_m / self.scene.resolution)
        ys = np.arange(h, dtype=np.float32)[:, None]
        xs = np.arange(w, dtype=np.float32)[None, :]
        d2 = (ys - gy) ** 2 + (xs - gx) ** 2
        heatmap = np.exp(-0.5 * d2 / (sigma_cells ** 2)).astype(np.float32)
        self._heatmap_cache[key] = heatmap
        return heatmap


def _parse_query_clauses(query: str) -> List[Dict[str, Optional[str]]]:
    """Extract ordered (target, relation, reference) clauses from navigation queries."""
    q = query.lower().strip().rstrip(".")
    # Split multi-step instructions ("... then ...", "... and stop at ...", "... and then ...")
    parts = re.split(r"\b(?:and then|then|and stop at|stop at)\b", q)
    clauses: List[Dict[str, Optional[str]]] = []

    for part in parts:
        p = part.strip(" ,.")
        if not p:
            continue
        relation = None
        ref = None
        tgt = p

        for rel_kw, rel_type in [
            ("closest to", "closest"),
            ("nearest to", "closest"),
            ("farthest from", "farthest"),
            ("furthest from", "farthest"),
            ("near", "closest"),
            ("next to", "closest"),
            ("on", "closest"),
            ("above", "closest"),
            ("under", "closest"),
        ]:
            m = re.search(rf"\b{re.escape(rel_kw)}\b", p)
            if m:
                left = p[: m.start()].strip()
                right = p[m.end() :].strip()
                if left and right:
                    tgt = left
                    ref = right
                    relation = rel_type
                    break

        tgt = _strip_nav_boilerplate(tgt)
        if ref is not None:
            ref = _strip_nav_boilerplate(ref)
        if tgt:
            clauses.append({"target": tgt, "relation": relation, "ref": ref})

    return clauses or [{"target": _strip_nav_boilerplate(q), "relation": None, "ref": None}]


def _strip_nav_boilerplate(text: str) -> str:
    s = re.sub(
        r"\b(find|go to|go near|take the path|avoid the path|the|a|an|that is|with|it|first)\b",
        " ",
        text,
    )
    return re.sub(r"\s+", " ", s).strip()
