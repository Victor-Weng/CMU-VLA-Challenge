"""Conditional Action-Chunking Diffusion Policy (DDPM/DDIM) + World-Model-Guided VLA Agent."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from vla_world_model.scene_env import NavigationEnv
from vla_world_model.semantic_map import OpenVocabSemanticMap3D
from vla_world_model.world_model import NavObsEncoder, NavRSSM, WorldModelMPC


class SinusoidalTimestepEmbed(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(0, half, dtype=torch.float32, device=t.device) / max(1, half)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
        return self.mlp(emb)


class TemporalFiLMBlock(nn.Module):
    """1D temporal residual block with FiLM conditioning on observation + diffusion timestep."""

    def __init__(self, channels: int, cond_dim: int):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(4, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(4, channels)
        self.film = nn.Linear(cond_dim, 2 * channels)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale_shift = self.film(cond).unsqueeze(-1)
        scale, shift = torch.chunk(scale_shift, 2, dim=1)
        h = F.gelu(self.norm1(self.conv1(x)))
        h = h * (1.0 + scale) + shift
        h = F.gelu(self.norm2(self.conv2(h)))
        return x + h


class ActionChunkDiffusionPolicy(nn.Module):
    """DDPM/DDIM Diffusion Policy predicting continuous (H, 3) robot action chunks."""

    def __init__(
        self,
        horizon: int = 8,
        act_dim: int = 3,
        lang_dim: int = 64,
        obs_dim: int = 128,
        model_channels: int = 64,
        num_train_steps: int = 16,
    ):
        super().__init__()
        self.horizon = horizon
        self.act_dim = act_dim
        self.num_train_steps = num_train_steps

        self.obs_encoder = NavObsEncoder(lang_dim=lang_dim, feat_dim=obs_dim)
        self.time_embed = SinusoidalTimestepEmbed(64)
        cond_dim = obs_dim + 64

        self.in_proj = nn.Conv1d(act_dim, model_channels, kernel_size=1)
        self.blocks = nn.ModuleList(
            [
                TemporalFiLMBlock(model_channels, cond_dim),
                TemporalFiLMBlock(model_channels, cond_dim),
                TemporalFiLMBlock(model_channels, cond_dim),
            ]
        )
        self.out_proj = nn.Conv1d(model_channels, act_dim, kernel_size=1)

        betas = torch.linspace(1e-3, 0.08, num_train_steps, dtype=torch.float32)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

    @staticmethod
    def normalize_action(act: torch.Tensor) -> torch.Tensor:
        scale = torch.tensor(
            [NavigationEnv.MAX_STEP_M, NavigationEnv.MAX_STEP_M, NavigationEnv.MAX_DYAW],
            device=act.device,
            dtype=act.dtype,
        )
        return act / scale

    @staticmethod
    def denormalize_action(act_norm: torch.Tensor) -> torch.Tensor:
        scale = torch.tensor(
            [NavigationEnv.MAX_STEP_M, NavigationEnv.MAX_STEP_M, NavigationEnv.MAX_DYAW],
            device=act_norm.device,
            dtype=act_norm.dtype,
        )
        return torch.clamp(act_norm, -1.2, 1.2) * scale

    def predict_x0(
        self,
        noisy_chunk: torch.Tensor,  # (B, H, 3)
        t: torch.Tensor,            # (B,)
        cond_emb: torch.Tensor,     # (B, obs_dim)
    ) -> torch.Tensor:
        t_emb = self.time_embed(t)
        cond = torch.cat([cond_emb, t_emb], dim=-1)
        x = noisy_chunk.transpose(1, 2)  # (B, 3, H)
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h, cond)
        return self.out_proj(h).transpose(1, 2)  # (B, H, 3)

    def compute_loss(
        self,
        bev: torch.Tensor,          # (B, 4, 24, 24)
        lidar: torch.Tensor,        # (B, 36)
        lang_emb: torch.Tensor,     # (B, 64)
        goal_rel: torch.Tensor,     # (B, 3)
        target_chunks: torch.Tensor,# (B, H, 3) unnormalized
    ) -> torch.Tensor:
        bsz = bev.shape[0]
        device = bev.device
        x0 = self.normalize_action(target_chunks)
        t = torch.randint(0, self.num_train_steps, (bsz,), device=device, dtype=torch.long)
        noise = torch.randn_like(x0)

        a_t = self.sqrt_alphas_cumprod[t].view(bsz, 1, 1)
        b_t = self.sqrt_one_minus_alphas_cumprod[t].view(bsz, 1, 1)
        noisy = a_t * x0 + b_t * noise

        cond_emb = self.obs_encoder(bev, lidar, lang_emb, goal_rel)
        pred_x0 = self.predict_x0(noisy, t, cond_emb)
        return F.smooth_l1_loss(pred_x0, x0)

    @torch.no_grad()
    def sample_chunks(
        self,
        bev: torch.Tensor,          # (1, 4, 24, 24)
        lidar: torch.Tensor,        # (1, 36)
        lang_emb: torch.Tensor,     # (1, 64)
        goal_rel: torch.Tensor,     # (1, 3)
        num_samples: int = 6,
        ddim_steps: int = 6,
        noise_scale: float = 1.0,
    ) -> torch.Tensor:
        """Fast DDIM sampling from unit Gaussian prior using x0-prediction."""
        self.eval()
        device = bev.device
        cond_single = self.obs_encoder(bev, lidar, lang_emb, goal_rel)
        cond = cond_single.expand(num_samples, -1)

        eff_scale = max(0.35, float(noise_scale))
        x = torch.randn(num_samples, self.horizon, self.act_dim, device=device) * eff_scale
        step_indices = torch.linspace(self.num_train_steps - 1, 0, ddim_steps, device=device).long()

        for idx in range(len(step_indices)):
            t_cur = int(step_indices[idx].item())
            t_prev = int(step_indices[idx + 1].item()) if idx + 1 < len(step_indices) else -1
            t_tensor = torch.full((num_samples,), t_cur, device=device, dtype=torch.long)

            x0_pred = torch.clamp(self.predict_x0(x, t_tensor, cond), -1.2, 1.2)
            alpha_cur = self.alphas_cumprod[t_cur]
            eps = (x - torch.sqrt(alpha_cur) * x0_pred) / torch.sqrt(1.0 - alpha_cur + 1e-6)

            if t_prev < 0:
                x = x0_pred
            else:
                alpha_prev = self.alphas_cumprod[t_prev]
                x = torch.sqrt(alpha_prev) * x0_pred + torch.sqrt(1.0 - alpha_prev) * eps

        return self.denormalize_action(x)


class GuidedVLAAgent:
    """Closed-loop VLA agent: Open-Vocab 3D Map + Action-Chunk Diffusion Policy + RSSM World Model MPC."""

    def __init__(
        self,
        semantic_map: OpenVocabSemanticMap3D,
        policy: ActionChunkDiffusionPolicy,
        world_model: Optional[NavRSSM] = None,
        use_world_model_mpc: bool = True,
        num_candidates: int = 6,
        replan_interval: int = 2,
        ddim_steps: int = 6,
        device: str = "cpu",
    ):
        self.semantic_map = semantic_map
        self.policy = policy
        self.world_model = world_model
        self.mpc = WorldModelMPC(world_model) if world_model is not None else None
        self.use_world_model_mpc = use_world_model_mpc and (world_model is not None)
        self.num_candidates = num_candidates
        self.replan_interval = replan_interval
        self.ddim_steps = ddim_steps
        self.device = torch.device(device)

        self._rssm_h: Optional[torch.Tensor] = None
        self._rssm_z: Optional[torch.Tensor] = None
        self._prev_act: Optional[torch.Tensor] = None
        self._active_chunk: Optional[np.ndarray] = None
        self._chunk_step = 0
        self._sticky_frontier: Optional[np.ndarray] = None
        self._frontier_steps = 0

    def reset(self) -> None:
        self.semantic_map.reset()
        if self.world_model is not None:
            self._rssm_h, self._rssm_z = self.world_model.init_state(1, self.device)
        self._prev_act = torch.zeros(1, 3, device=self.device)
        self._active_chunk = None
        self._chunk_step = 0
        self._sticky_frontier = None
        self._frontier_steps = 0

    def _compute_goal_rel(self, pose: np.ndarray, goal_xy: Optional[np.ndarray]) -> np.ndarray:
        if goal_xy is None:
            return np.array([0.0, 0.0, 0.0], dtype=np.float32)
        dx = float(goal_xy[0]) - float(pose[0])
        dy = float(goal_xy[1]) - float(pose[1])
        dist = math.hypot(dx, dy)
        yaw = float(pose[2])
        c, s = math.cos(-yaw), math.sin(-yaw)
        lx = (c * dx - s * dy) / 6.0
        ly = (s * dx + c * dy) / 6.0
        return np.array([max(-1.0, min(1.0, lx)), max(-1.0, min(1.0, ly)), min(1.0, dist / 8.0)], dtype=np.float32)

    @torch.no_grad()
    def act(
        self,
        env: NavigationEnv,
        query: str,
        wp_idx: int = 0,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, Dict]:
        # 1. Update 3D Open-Vocab Semantic Map from current visible objects
        vis = env.visible_objects(max_range=6.5)
        self.semantic_map.update_from_observations(vis, env.pose, noise_std_m=0.05, rng=rng)

        # 2. Ground natural language query against 3D semantic map
        _, conf, grounded_wps = self.semantic_map.ground_query(query)
        goal_xy: Optional[np.ndarray] = None
        if grounded_wps and conf >= 0.42:
            goal_xy = grounded_wps[min(wp_idx, len(grounded_wps) - 1)]
        else:
            # Frontier exploration target when queried object hasn't been mapped yet
            goal_xy = self._pick_frontier_goal(env)

        goal_heatmap = self.semantic_map.render_goal_heatmap(goal_xy)
        obs = env.observe(goal_heatmap_world=goal_heatmap)
        goal_rel = self._compute_goal_rel(obs["pose"], goal_xy)

        bev_t = torch.from_numpy(obs["bev"]).unsqueeze(0).to(self.device)
        lidar_t = torch.from_numpy(obs["lidar"]).unsqueeze(0).to(self.device)
        lang_t = self.semantic_map.encoder.encode_texts([query], device=self.device)
        goal_t = torch.from_numpy(goal_rel).unsqueeze(0).to(self.device)

        # 3. Update RSSM latent belief state
        if self.world_model is not None:
            assert self._rssm_h is not None and self._rssm_z is not None and self._prev_act is not None
            obs_emb = self.world_model.encoder(bev_t, lidar_t, lang_t, goal_t)
            step_out = self.world_model.observe_step(self._rssm_h, self._rssm_z, self._prev_act, obs_emb)
            self._rssm_h, self._rssm_z = step_out["h"], step_out["z"]

        # 4. Replan action chunk via Diffusion Policy (+ optional RSSM MPC reranking)
        if self._active_chunk is None or self._chunk_step >= self.replan_interval:
            k = self.num_candidates if self.use_world_model_mpc else 1
            chunks = self.policy.sample_chunks(
                bev_t,
                lidar_t,
                lang_t,
                goal_t,
                num_samples=k,
                ddim_steps=self.ddim_steps,
                noise_scale=1.0 if k > 1 else 0.4,
            )
            if self.use_world_model_mpc and self.mpc is not None:
                assert self._rssm_h is not None and self._rssm_z is not None
                # Also append deterministic safe-turn perturbations so MPC can escape tight corners
                extra = self._build_evasive_candidates(chunks[0:1])
                all_cands = torch.cat([chunks, extra], dim=0)
                best_chunk, mpc_info = self.mpc.select_best_chunk(self._rssm_h, self._rssm_z, all_cands)
                self._active_chunk = best_chunk.detach().cpu().numpy()
            else:
                mpc_info = {}
                self._active_chunk = chunks[0].detach().cpu().numpy()
            self._chunk_step = 0
        else:
            mpc_info = {}

        act = self._active_chunk[self._chunk_step]
        self._chunk_step += 1
        if self.world_model is not None:
            self._prev_act = torch.from_numpy(act).unsqueeze(0).to(self.device)

        return act, {
            "grounded_goal": goal_xy,
            "grounding_conf": conf,
            "mpc_info": mpc_info,
        }

    def _build_evasive_candidates(self, base_chunk: torch.Tensor) -> torch.Tensor:
        """Generate left/right obstacle-avoidance trajectory perturbations around base diffusion chunk."""
        h = base_chunk.shape[1]
        cands = []
        for dyaw_bias, dy_bias in [(0.42, 0.14), (-0.42, -0.14), (0.25, 0.08), (-0.25, -0.08)]:
            c = base_chunk.clone()
            c[:, : min(4, h), 1] = torch.clamp(c[:, : min(4, h), 1] + dy_bias, -NavigationEnv.MAX_STEP_M, NavigationEnv.MAX_STEP_M)
            c[:, : min(4, h), 2] = torch.clamp(c[:, : min(4, h), 2] + dyaw_bias, -NavigationEnv.MAX_DYAW, NavigationEnv.MAX_DYAW)
            cands.append(c)
        return torch.cat(cands, dim=0)

    def _pick_frontier_goal(self, env: NavigationEnv) -> np.ndarray:
        """Sticky frontier exploration: maintain a distant unvisited free waypoint until reached or timed out."""
        if self._sticky_frontier is not None:
            dist = float(np.linalg.norm(env.pose[:2] - self._sticky_frontier))
            if dist > 0.85 and self._frontier_steps < 8:
                self._frontier_steps += 1
                return self._sticky_frontier

        self._frontier_steps = 0
        free = env.discovered_free
        ys, xs = np.where((free == 1) & (env.visited_grid < 0.5))
        if len(xs) > 0:
            pts = np.stack(
                [
                    env.scene.origin_xy[0] + xs * env.scene.resolution,
                    env.scene.origin_xy[1] + ys * env.scene.resolution,
                ],
                axis=1,
            )
            dists = np.linalg.norm(pts - env.pose[:2], axis=1)
            mask = (dists >= 1.5) & (dists <= 6.0)
            if np.any(mask):
                cand_pts = pts[mask]
                cand_dists = dists[mask]
                best = cand_pts[int(np.argmax(cand_dists))].astype(np.float32)
                self._sticky_frontier = best
                return best

        lidar, hit_pts = env.cast_lidar()
        best_ray = int(np.argmax(lidar))
        self._sticky_frontier = env.scene.nearest_free_world(0.5 * (env.pose[:2] + hit_pts[best_ray]))
        return self._sticky_frontier
