"""End-to-end training and 4-way controlled benchmark for CMU-VLA-Challenge World Model + Diffusion VLA."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from vla_world_model.baseline import COCO_80_INDOOR_CLASSES, OriginalCOCOHeuristicBaseline
from vla_world_model.scene_env import (
    CMUScene,
    NavTask,
    NavigationEnv,
    SceneLoader,
    astar_plan,
    compute_expert_action,
)
from vla_world_model.semantic_map import (
    OpenVocabSemanticMap3D,
    SubwordSemanticEncoder,
    train_contrastive_semantic_encoder,
)
from vla_world_model.vla_policy import ActionChunkDiffusionPolicy, GuidedVLAAgent
from vla_world_model.world_model import NavRSSM


TEST_SCENES = {"livingroom_1", "office_1", "studio"}


def _goal_rel_np(pose: np.ndarray, goal_xy: Optional[np.ndarray]) -> np.ndarray:
    if goal_xy is None:
        return np.zeros(3, dtype=np.float32)
    dx = float(goal_xy[0]) - float(pose[0])
    dy = float(goal_xy[1]) - float(pose[1])
    dist = math.hypot(dx, dy)
    yaw = float(pose[2])
    c, s = math.cos(-yaw), math.sin(-yaw)
    lx = (c * dx - s * dy) / 6.0
    ly = (s * dx + c * dy) / 6.0
    return np.array([max(-1.0, min(1.0, lx)), max(-1.0, min(1.0, ly)), min(1.0, dist / 8.0)], dtype=np.float32)


def _compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels > 0.5]
    neg = scores[labels <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Exact pairwise Mann-Whitney U statistic
    wins = (pos[:, None] > neg[None, :]).astype(np.float64) + 0.5 * (pos[:, None] == neg[None, :]).astype(np.float64)
    return float(wins.mean())


def collect_demonstration_data(
    scenes: Dict[str, CMUScene],
    tasks: List[NavTask],
    encoder: SubwordSemanticEncoder,
    horizon: int = 8,
    seq_len: int = 12,
    seed: int = 42,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Generate expert A* chunks (for Diffusion Policy) and mixed-noise rollouts (for RSSM World Model)."""
    rng = np.random.default_rng(seed)

    # Policy samples
    p_bev, p_lidar, p_lang, p_goal, p_chunk = [], [], [], [], []
    # World-model sequences
    w_bev, w_lidar, w_lang, w_goal, w_act, w_prog, w_col = [], [], [], [], [], [], []

    unique_queries = sorted({t.query for t in tasks})
    q_embs_map: Dict[str, np.ndarray] = {}
    embs = encoder.encode_texts(unique_queries).detach().cpu().numpy()
    for q, e in zip(unique_queries, embs):
        q_embs_map[q] = e

    for task in tasks:
        scene = scenes[task.scene_name]
        env = NavigationEnv(scene, max_steps=80)
        sem_map = OpenVocabSemanticMap3D(scene, encoder)

        # Pass A: Clean A* expert trajectory
        obs = env.reset(task)
        sem_map.reset()
        ep_bevs, ep_lidars, ep_goals, ep_acts = [], [], [], []

        for wp_idx, wp in enumerate(task.waypoints):
            path = astar_plan(scene, env.pose[:2], wp)
            path_idx = 0
            for _ in range(45):
                while path_idx < len(path) - 1 and float(np.linalg.norm(env.pose[:2] - path[path_idx])) < 0.45:
                    path_idx += 1
                sub_target = path[path_idx]
                act = compute_expert_action(env.pose, sub_target)
                g_hm = sem_map.render_goal_heatmap(wp)
                cur_obs = env.observe(goal_heatmap_world=g_hm)
                ep_bevs.append(cur_obs["bev"])
                ep_lidars.append(cur_obs["lidar"])
                ep_goals.append(_goal_rel_np(cur_obs["pose"], wp))
                ep_acts.append(act)

                _, done, _ = env.step(act)
                if float(np.linalg.norm(env.pose[:2] - wp)) <= 0.65 or done:
                    break

        lang_vec = q_embs_map[task.query]
        if len(ep_acts) >= horizon:
            acts_arr = np.asarray(ep_acts, dtype=np.float32)
            for t in range(len(ep_acts) - horizon + 1):
                p_bev.append(ep_bevs[t])
                p_lidar.append(ep_lidars[t])
                p_lang.append(lang_vec)
                p_goal.append(ep_goals[t])
                p_chunk.append(acts_arr[t : t + horizon])

        # Pass B: Mixed-noise + obstacle-probing exploration rollouts so RSSM learns progress AND collisions
        occ_cells = np.argwhere(scene.occupancy_grid != 0)
        free_cells = np.argwhere(scene.occupancy_grid == 0)
        for rollout_mode in ("low_noise", "high_noise", "obstacle_probe"):
            env.reset(task)
            sem_map.reset()
            if rollout_mode == "obstacle_probe" and len(free_cells) > 0:
                pick = free_cells[int(rng.integers(0, len(free_cells)))]
                px, py = scene.grid_to_world(int(pick[0]), int(pick[1]))
                env.pose = np.array([px, py, float(rng.uniform(-math.pi, math.pi))], dtype=np.float32)

            s_bevs, s_lidars, s_goals, s_acts, s_progs, s_cols = [], [], [], [], [], []
            wp = task.waypoints[0]
            path = astar_plan(scene, env.pose[:2], wp)
            path_idx = 0
            for step_i in range(seq_len):
                while path_idx < len(path) - 1 and float(np.linalg.norm(env.pose[:2] - path[path_idx])) < 0.45:
                    path_idx += 1
                sub_target = path[path_idx]
                expert_act = compute_expert_action(env.pose, sub_target)
                g_hm = sem_map.render_goal_heatmap(wp)
                cur_obs = env.observe(goal_heatmap_world=g_hm)

                if rollout_mode == "obstacle_probe":
                    # Alternate steering toward nearest LiDAR obstacle (to trigger real collisions) and turning away
                    min_ray = int(np.argmin(cur_obs["lidar"]))
                    rel_ang = (2.0 * math.pi * min_ray / NavigationEnv.NUM_RAYS)
                    if step_i % 2 == 0:
                        noisy_act = np.array(
                            [0.32 * math.cos(rel_ang), 0.32 * math.sin(rel_ang), float(rng.uniform(-0.35, 0.35))],
                            dtype=np.float32,
                        )
                    else:
                        noisy_act = np.array(
                            [-0.25 * math.cos(rel_ang), -0.25 * math.sin(rel_ang), float(rng.uniform(-0.5, 0.5))],
                            dtype=np.float32,
                        )
                elif rollout_mode == "high_noise":
                    noisy_act = expert_act + rng.normal(0.0, 0.35, size=3).astype(np.float32) * np.array(
                        [0.35, 0.35, 0.65], dtype=np.float32
                    )
                else:
                    noisy_act = expert_act + rng.normal(0.0, 0.08, size=3).astype(np.float32) * np.array(
                        [0.25, 0.25, 0.4], dtype=np.float32
                    )

                d_before = float(np.linalg.norm(env.pose[:2] - wp))
                _, _, info = env.step(noisy_act)
                d_after = float(np.linalg.norm(env.pose[:2] - wp))

                s_bevs.append(cur_obs["bev"])
                s_lidars.append(cur_obs["lidar"])
                s_goals.append(_goal_rel_np(cur_obs["pose"], wp))
                s_acts.append(noisy_act)
                s_progs.append(float(d_before - d_after))
                s_cols.append(1.0 if info["collided"] else 0.0)

            w_bev.append(np.asarray(s_bevs, dtype=np.float32))
            w_lidar.append(np.asarray(s_lidars, dtype=np.float32))
            w_lang.append(lang_vec)
            w_goal.append(np.asarray(s_goals, dtype=np.float32))
            w_act.append(np.asarray(s_acts, dtype=np.float32))
            w_prog.append(np.asarray(s_progs, dtype=np.float32))
            w_col.append(np.asarray(s_cols, dtype=np.float32))

    policy_data = {
        "bev": torch.from_numpy(np.asarray(p_bev, dtype=np.float32)),
        "lidar": torch.from_numpy(np.asarray(p_lidar, dtype=np.float32)),
        "lang": torch.from_numpy(np.asarray(p_lang, dtype=np.float32)),
        "goal_rel": torch.from_numpy(np.asarray(p_goal, dtype=np.float32)),
        "chunks": torch.from_numpy(np.asarray(p_chunk, dtype=np.float32)),
    }
    wm_data = {
        "bev": torch.from_numpy(np.asarray(w_bev, dtype=np.float32)),
        "lidar": torch.from_numpy(np.asarray(w_lidar, dtype=np.float32)),
        "lang": torch.from_numpy(np.asarray(w_lang, dtype=np.float32)),
        "goal_rel": torch.from_numpy(np.asarray(w_goal, dtype=np.float32)),
        "act": torch.from_numpy(np.asarray(w_act, dtype=np.float32)),
        "prog": torch.from_numpy(np.asarray(w_prog, dtype=np.float32)),
        "col": torch.from_numpy(np.asarray(w_col, dtype=np.float32)),
    }
    return policy_data, wm_data


def train_world_model(
    wm_data: Dict[str, torch.Tensor],
    epochs: int,
    batch_size: int,
    lr: float = 2.0e-3,
    device: str = "cpu",
    seed: int = 42,
) -> Tuple[NavRSSM, List[float]]:
    torch.manual_seed(seed)
    model = NavRSSM().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    n = wm_data["bev"].shape[0]
    history: List[float] = []

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        ep_loss = 0.0
        steps = 0
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            loss, _ = model.compute_sequence_loss(
                wm_data["bev"][idx].to(device),
                wm_data["lidar"][idx].to(device),
                wm_data["lang"][idx].to(device),
                wm_data["goal_rel"][idx].to(device),
                wm_data["act"][idx].to(device),
                wm_data["prog"][idx].to(device),
                wm_data["col"][idx].to(device),
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ep_loss += float(loss.item())
            steps += 1
        sched.step()
        history.append(ep_loss / max(1, steps))
    model.eval()
    return model, history


def train_diffusion_policy(
    policy_data: Dict[str, torch.Tensor],
    epochs: int,
    batch_size: int,
    lr: float = 2.0e-3,
    device: str = "cpu",
    seed: int = 42,
) -> Tuple[ActionChunkDiffusionPolicy, List[float]]:
    torch.manual_seed(seed)
    policy = ActionChunkDiffusionPolicy().to(device)
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    n = policy_data["bev"].shape[0]
    history: List[float] = []

    policy.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        ep_loss = 0.0
        steps = 0
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            loss = policy.compute_loss(
                policy_data["bev"][idx].to(device),
                policy_data["lidar"][idx].to(device),
                policy_data["lang"][idx].to(device),
                policy_data["goal_rel"][idx].to(device),
                policy_data["chunks"][idx].to(device),
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
            opt.step()
            ep_loss += float(loss.item())
            steps += 1
        sched.step()
        history.append(ep_loss / max(1, steps))
    policy.eval()
    return policy, history


@torch.no_grad()
def evaluate_world_model_rollouts(
    model: NavRSSM,
    wm_test: Dict[str, torch.Tensor],
    device: str = "cpu",
) -> Dict[str, float]:
    """Measure open-loop multi-step progress RMSE and collision prediction AUROC on unseen scenes."""
    model.eval()
    bev = wm_test["bev"].to(device)
    lidar = wm_test["lidar"].to(device)
    lang = wm_test["lang"].to(device)
    goal_rel = wm_test["goal_rel"].to(device)
    act = wm_test["act"].to(device)
    prog = wm_test["prog"]
    col = wm_test["col"]

    bsz, seq_len = bev.shape[:2]
    h, z = model.init_state(bsz, torch.device(device))
    # Condition on first 3 context steps, then imagine remaining steps open-loop
    ctx_steps = 3
    prev_act = torch.zeros(bsz, model.act_dim, device=device)
    for t in range(ctx_steps):
        obs_emb = model.encoder(bev[:, t], lidar[:, t], lang, goal_rel[:, t])
        out = model.observe_step(h, z, prev_act, obs_emb)
        h, z = out["h"], out["z"]
        prev_act = act[:, t]

    horizon = seq_len - ctx_steps
    pred_prog, pred_col = model.imagine_horizon(h, z, act[:, ctx_steps:], deterministic=True)
    gt_prog = prog[:, ctx_steps:].cpu().numpy().reshape(-1)
    gt_col = col[:, ctx_steps:].cpu().numpy().reshape(-1)
    pr_prog = pred_prog.cpu().numpy().reshape(-1)
    pr_col = pred_col.cpu().numpy().reshape(-1)

    rmse = float(np.sqrt(np.mean((pr_prog - gt_prog) ** 2)))
    auroc = _compute_auroc(pr_col, gt_col)
    return {
        "open_loop_horizon": int(horizon),
        "progress_rmse_m": rmse,
        "collision_auroc": auroc,
        "test_collision_rate": float(gt_col.mean()),
    }


def evaluate_open_vocab_grounding(
    scenes: Dict[str, CMUScene],
    tasks: List[NavTask],
    encoder: SubwordSemanticEncoder,
) -> Dict[str, float]:
    """Compare Open-Vocab 3D Map vs COCO-80 closed-set grounding on object-reference queries."""
    obj_tasks = [t for t in tasks if t.query_type == "object_reference" and t.target_obj_ids]
    ov_hits = 0
    coco_hits = 0

    for task in obj_tasks:
        scene = scenes[task.scene_name]
        # Build full-scene map from observations along an exploration scan
        sem_map = OpenVocabSemanticMap3D(scene, encoder)
        obs_tuples = [(o, float(np.linalg.norm(o.center[:2])), 0.0) for o in scene.objects]
        # Give directly in world coords around origin=0,yaw=0
        sem_map.update_from_observations(
            [(o, math.hypot(float(o.center[0]), float(o.center[1])), math.atan2(float(o.center[1]), float(o.center[0]))) for o in scene.objects],
            np.zeros(3, dtype=np.float32),
            noise_std_m=0.0,
        )
        node, _, _ = sem_map.ground_query(task.query)
        target_obj = next(o for o in scene.objects if o.obj_id == task.target_obj_ids[0])
        if node is not None and float(np.linalg.norm(node.center[:2] - target_obj.center[:2])) <= 0.60:
            ov_hits += 1

        # COCO-80 baseline: only sees COCO classes and picks first label match without relation scoring
        coco_cands = [
            o for o in scene.objects
            if (o.label in COCO_80_INDOOR_CLASSES or o.label in {"books", "refridgerator", "tv remote"})
            and o.label in task.query.lower()
        ]
        if coco_cands and coco_cands[0].obj_id == target_obj.obj_id:
            coco_hits += 1

    n = max(1, len(obj_tasks))
    return {
        "num_object_ref_tasks": len(obj_tasks),
        "coco80_top1_acc": float(coco_hits / n),
        "open_vocab_3d_top1_acc": float(ov_hits / n),
    }


def _shortest_path_length(scene: CMUScene, start_xy: np.ndarray, waypoints: List[np.ndarray]) -> float:
    cur = start_xy
    total = 0.0
    for wp in waypoints:
        path = astar_plan(scene, cur, wp)
        for i in range(1, len(path)):
            total += float(np.linalg.norm(path[i] - path[i - 1]))
        cur = wp
    return max(0.25, total)


def evaluate_navigation_method(
    method_name: str,
    scenes: Dict[str, CMUScene],
    tasks: List[NavTask],
    encoder: SubwordSemanticEncoder,
    policy: Optional[ActionChunkDiffusionPolicy] = None,
    world_model: Optional[NavRSSM] = None,
    seed: int = 99,
) -> Dict[str, float]:
    """Run closed-loop navigation evaluation across a set of held-out NavTasks."""
    rng = np.random.default_rng(seed)
    successes = []
    spls = []
    collisions = []
    final_dists = []
    latencies_ms = []
    real_mesh_successes = []

    for task in tasks:
        scene = scenes[task.scene_name]
        env = NavigationEnv(scene, max_steps=85)
        env.reset(task)
        opt_len = _shortest_path_length(scene, env.pose[:2], task.waypoints)

        if method_name == "original_coco_heuristic":
            agent = OriginalCOCOHeuristicBaseline(seed=seed)
            agent.reset()
        elif method_name == "open_vocab_astar":
            sem_map = OpenVocabSemanticMap3D(scene, encoder)
            sem_map.reset()
        elif method_name == "vla_diffusion_only":
            assert policy is not None
            sem_map = OpenVocabSemanticMap3D(scene, encoder)
            agent = GuidedVLAAgent(
                sem_map, policy, world_model=None, use_world_model_mpc=False, replan_interval=2, ddim_steps=6
            )
            agent.reset()
        elif method_name == "vla_diffusion_rssm_mpc":
            assert policy is not None and world_model is not None
            sem_map = OpenVocabSemanticMap3D(scene, encoder)
            agent = GuidedVLAAgent(
                sem_map, policy, world_model=world_model, use_world_model_mpc=True, num_candidates=6, replan_interval=2, ddim_steps=6
            )
            agent.reset()
        else:
            raise ValueError(f"Unknown method: {method_name}")

        reached = False
        wp_idx_tracker = 0
        cached_path: List[np.ndarray] = []
        cached_goal: Optional[np.ndarray] = None
        sticky_frontier: Optional[np.ndarray] = None
        frontier_steps = 0
        for step_i in range(env.max_steps):
            t0 = time.perf_counter()
            if method_name == "original_coco_heuristic":
                act, _ = agent.act(env, task.query, wp_idx=env._wp_idx)
            elif method_name == "open_vocab_astar":
                sem_map.update_from_observations(env.visible_objects(6.5), env.pose, noise_std_m=0.05, rng=rng)
                _, conf, wps = sem_map.ground_query(task.query)
                if wps and conf >= 0.42:
                    goal_xy = wps[min(env._wp_idx, len(wps) - 1)]
                    sticky_frontier = None
                else:
                    if sticky_frontier is not None and float(np.linalg.norm(env.pose[:2] - sticky_frontier)) > 0.85 and frontier_steps < 8:
                        frontier_steps += 1
                    else:
                        frontier_steps = 0
                        ys, xs = np.where((env.discovered_free == 1) & (env.visited_grid < 0.5))
                        if len(xs) > 0:
                            pts = np.stack([scene.origin_xy[0] + xs * scene.resolution, scene.origin_xy[1] + ys * scene.resolution], axis=1)
                            dists = np.linalg.norm(pts - env.pose[:2], axis=1)
                            mask = (dists >= 1.5) & (dists <= 6.0)
                            if np.any(mask):
                                sticky_frontier = pts[mask][int(np.argmax(dists[mask]))].astype(np.float32)
                            else:
                                lidar, hit_pts = env.cast_lidar()
                                sticky_frontier = scene.nearest_free_world(0.5 * (env.pose[:2] + hit_pts[int(np.argmax(lidar))]))
                        else:
                            lidar, hit_pts = env.cast_lidar()
                            sticky_frontier = scene.nearest_free_world(0.5 * (env.pose[:2] + hit_pts[int(np.argmax(lidar))]))
                    goal_xy = sticky_frontier
                if cached_goal is None or step_i % 5 == 0 or float(np.linalg.norm(goal_xy - cached_goal)) > 0.4:
                    cached_path = astar_plan(scene, env.pose[:2], goal_xy)
                    cached_goal = goal_xy.copy()
                while len(cached_path) > 2 and float(np.linalg.norm(env.pose[:2] - cached_path[0])) < 0.45:
                    cached_path.pop(0)
                sub = cached_path[min(1, len(cached_path) - 1)]
                act = compute_expert_action(env.pose, sub)
            else:
                act, _ = agent.act(env, task.query, wp_idx=env._wp_idx, rng=rng)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            _, done, info = env.step(act)
            wp_idx_tracker = info["wp_idx"]
            if info["reached"]:
                reached = True
                break
            if done:
                break

        final_goal = task.waypoints[-1]
        final_d = float(np.linalg.norm(env.pose[:2] - final_goal))
        # Also allow success if close to final waypoint after visiting earlier ones
        if not reached and wp_idx_tracker == len(task.waypoints) - 1 and final_d <= 0.75:
            reached = True

        spl = (opt_len / max(opt_len, env.path_length)) if reached else 0.0
        successes.append(1.0 if reached else 0.0)
        spls.append(spl)
        collisions.append(float(env.collisions))
        final_dists.append(final_d)
        if task.is_real_mesh:
            real_mesh_successes.append(1.0 if reached else 0.0)

    return {
        "method": method_name,
        "num_episodes": len(tasks),
        "success_rate": float(np.mean(successes)),
        "spl": float(np.mean(spls)),
        "mean_collisions": float(np.mean(collisions)),
        "mean_final_dist_m": float(np.mean(final_dists)),
        "livingroom1_real_mesh_sr": float(np.mean(real_mesh_successes)) if real_mesh_successes else 0.0,
        "mean_latency_ms": float(np.mean(latencies_ms)),
    }


def save_benchmark_plot(summary: Dict, out_path: Path) -> None:
    methods = [m["method"] for m in summary["navigation_benchmark"]]
    short_names = [
        "Original\nCOCO+Heur.",
        "OpenVocab\n3D + A*",
        "Diffusion\nVLA Only",
        "Diffusion VLA\n+ RSSM MPC",
    ]
    sr = [m["success_rate"] * 100.0 for m in summary["navigation_benchmark"]]
    spl = [m["spl"] * 100.0 for m in summary["navigation_benchmark"]]
    cols = [m["mean_collisions"] for m in summary["navigation_benchmark"]]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    colors = ["#94a3b8", "#38bdf8", "#818cf8", "#10b981"]

    x = np.arange(len(methods))
    axes[0].bar(x - 0.18, sr, width=0.35, label="Success Rate (%)", color=colors)
    axes[0].bar(x + 0.18, spl, width=0.35, label="SPL (%)", color=colors, alpha=0.55, hatch="//")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names, fontsize=8.5)
    axes[0].set_ylim(0, 105)
    axes[0].set_title("Unseen Scenes: Success Rate & SPL")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x, cols, color=colors)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_names, fontsize=8.5)
    axes[1].set_title("Mean Collisions / Episode (Lower Better)")
    axes[1].grid(axis="y", alpha=0.25)

    wm_loss = summary["training"]["rssm_loss_history"]
    dp_loss = summary["training"]["diffusion_loss_history"]
    axes[2].plot(wm_loss, label="NavRSSM World Model Loss", color="#10b981", linewidth=2)
    axes[2].plot(dp_loss, label="Diffusion Policy Loss", color="#6366f1", linewidth=2)
    axes[2].set_xlabel("Epoch")
    axes[2].set_title("Training Convergence")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.25)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & benchmark CMU-VLA World Model + Diffusion VLA")
    parser.add_argument("--preset", choices=["local", "colab"], default="local")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_start = time.perf_counter()
    if args.preset == "colab":
        tasks_per_scene, wm_epochs, dp_epochs, batch_size = 18, 45, 50, 64
    else:
        tasks_per_scene, wm_epochs, dp_epochs, batch_size = 6, 18, 28, 64

    loader = SceneLoader()
    scenes = loader.load_all_scenes(seed=args.seed)
    all_tasks = loader.build_tasks(scenes, tasks_per_scene=tasks_per_scene, seed=args.seed)

    train_tasks = [t for t in all_tasks if t.scene_name not in TEST_SCENES]
    test_tasks = [t for t in all_tasks if t.scene_name in TEST_SCENES]
    print(f"Loaded {len(scenes)} CMU scenes | train_tasks={len(train_tasks)} | held_out_test_tasks={len(test_tasks)}", flush=True)

    # 1. Train contrastive open-vocabulary semantic encoder
    encoder, enc_stats = train_contrastive_semantic_encoder(epochs=60, seed=args.seed, device=args.device)
    grounding_stats = evaluate_open_vocab_grounding(scenes, test_tasks, encoder)
    print("Open-Vocab Grounding:", grounding_stats, flush=True)

    # 2. Collect expert + noisy exploration datasets
    policy_train, wm_train = collect_demonstration_data(scenes, train_tasks, encoder, seed=args.seed)
    _, wm_test = collect_demonstration_data(scenes, test_tasks, encoder, seed=args.seed + 1)
    print(f"Collected policy samples={len(policy_train['bev'])} | world_model train_seqs={len(wm_train['bev'])}", flush=True)

    # 3. Train NavRSSM World Model & evaluate open-loop rollout accuracy
    world_model, wm_hist = train_world_model(
        wm_train, epochs=wm_epochs, batch_size=batch_size, device=args.device, seed=args.seed
    )
    wm_eval = evaluate_world_model_rollouts(world_model, wm_test, device=args.device)
    print("NavRSSM Held-Out Evaluation:", wm_eval, flush=True)

    # 4. Train Action-Chunk Diffusion Policy
    policy, dp_hist = train_diffusion_policy(
        policy_train, epochs=dp_epochs, batch_size=batch_size, device=args.device, seed=args.seed
    )
    print(f"Diffusion Policy final loss: {dp_hist[-1]:.4f}", flush=True)

    # 5. Run 4-way controlled navigation benchmark on unseen test scenes
    methods = [
        "original_coco_heuristic",
        "open_vocab_astar",
        "vla_diffusion_only",
        "vla_diffusion_rssm_mpc",
    ]
    nav_results = []
    for m in methods:
        res = evaluate_navigation_method(m, scenes, test_tasks, encoder, policy=policy, world_model=world_model, seed=args.seed)
        nav_results.append(res)
        print(res, flush=True)

    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "encoder": encoder.state_dict(),
            "world_model": world_model.state_dict(),
            "policy": policy.state_dict(),
        },
        results_dir / "vla_checkpoint.pt",
    )

    summary = {
        "preset": args.preset,
        "device": args.device,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "num_scenes": len(scenes),
        "held_out_test_scenes": sorted(TEST_SCENES),
        "num_train_tasks": len(train_tasks),
        "num_test_tasks": len(test_tasks),
        "grounding": grounding_stats,
        "world_model_eval": wm_eval,
        "training": {
            "contrastive_final_loss": enc_stats["contrastive_final_loss"],
            "rssm_loss_history": [round(x, 4) for x in wm_hist],
            "diffusion_loss_history": [round(x, 4) for x in dp_hist],
            "policy_train_samples": int(len(policy_train["bev"])),
            "wm_train_sequences": int(len(wm_train["bev"])),
        },
        "navigation_benchmark": nav_results,
    }
    with open(results_dir / "benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    save_benchmark_plot(summary, results_dir / "vla_benchmark.png")
    print(f"Saved results to {results_dir} in {summary['elapsed_sec']}s")


if __name__ == "__main__":
    main()
