"""Action-conditioned Latent RSSM World Model and Latent MPC Reranker for safe VLA navigation."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class NavObsEncoder(nn.Module):
    """Encodes egocentric (4, 24, 24) BEV + 36-ray LiDAR + 64-d language + 3-d goal vector."""

    def __init__(self, lang_dim: int = 64, feat_dim: int = 128):
        super().__init__()
        self.bev_conv = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=3, stride=2, padding=1),   # -> (16, 12, 12)
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # -> (32, 6, 6)
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),  # -> (32, 3, 3)
            nn.GELU(),
            nn.Flatten(),
        )
        self.lidar_mlp = nn.Sequential(
            nn.Linear(36, 48),
            nn.GELU(),
        )
        self.goal_lang_mlp = nn.Sequential(
            nn.Linear(lang_dim + 3, 48),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(32 * 3 * 3 + 48 + 48, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.GELU(),
        )

    def forward(
        self,
        bev: torch.Tensor,
        lidar: torch.Tensor,
        lang_emb: torch.Tensor,
        goal_rel: torch.Tensor,
    ) -> torch.Tensor:
        b = self.bev_conv(bev)
        l = self.lidar_mlp(lidar)
        g = self.goal_lang_mlp(torch.cat([lang_emb, goal_rel], dim=-1))
        return self.fuse(torch.cat([b, l, g], dim=-1))


class NavRSSM(nn.Module):
    """Action-conditioned Recurrent State-Space Model (GRU deterministic + Gaussian latent state).

    Learns latent dynamics z_{t+1}, h_{t+1} = f(z_t, h_t, a_t) and predicts:
      - step goal progress (signed distance reduction in meters)
      - step collision probability
      - latent observation consistency
    """

    def __init__(
        self,
        lang_dim: int = 64,
        obs_dim: int = 128,
        deter_dim: int = 128,
        stoch_dim: int = 32,
        act_dim: int = 3,
    ):
        super().__init__()
        self.deter_dim = deter_dim
        self.stoch_dim = stoch_dim
        self.act_dim = act_dim
        self.state_dim = deter_dim + stoch_dim

        self.encoder = NavObsEncoder(lang_dim=lang_dim, feat_dim=obs_dim)
        self.act_in = nn.Sequential(
            nn.Linear(stoch_dim + act_dim, deter_dim),
            nn.GELU(),
        )
        self.gru = nn.GRUCell(deter_dim, deter_dim)

        # Prior p(z_t | h_t)
        self.prior_net = nn.Sequential(
            nn.Linear(deter_dim, 96),
            nn.GELU(),
            nn.Linear(96, 2 * stoch_dim),
        )
        # Posterior q(z_t | h_t, e_t)
        self.post_net = nn.Sequential(
            nn.Linear(deter_dim + obs_dim, 96),
            nn.GELU(),
            nn.Linear(96, 2 * stoch_dim),
        )

        # Latent heads
        self.obs_decoder = nn.Sequential(
            nn.Linear(self.state_dim, 128),
            nn.GELU(),
            nn.Linear(128, obs_dim),
        )
        self.progress_head = nn.Sequential(
            nn.Linear(self.state_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.collision_head = nn.Sequential(
            nn.Linear(self.state_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def init_state(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.zeros(batch_size, self.deter_dim, device=device),
            torch.zeros(batch_size, self.stoch_dim, device=device),
        )

    def _split_dist(self, stats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean, raw_std = torch.chunk(stats, 2, dim=-1)
        std = F.softplus(raw_std) + 0.05
        return mean, std

    def observe_step(
        self,
        prev_h: torch.Tensor,
        prev_z: torch.Tensor,
        prev_act: torch.Tensor,
        obs_emb: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        x = self.act_in(torch.cat([prev_z, prev_act], dim=-1))
        h = self.gru(x, prev_h)
        prior_mean, prior_std = self._split_dist(self.prior_net(h))
        post_mean, post_std = self._split_dist(self.post_net(torch.cat([h, obs_emb], dim=-1)))
        eps = torch.randn_like(post_std)
        z = post_mean + eps * post_std
        return {
            "h": h,
            "z": z,
            "prior_mean": prior_mean,
            "prior_std": prior_std,
            "post_mean": post_mean,
            "post_std": post_std,
        }

    def imagine_step(
        self,
        prev_h: torch.Tensor,
        prev_z: torch.Tensor,
        act: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.act_in(torch.cat([prev_z, act], dim=-1))
        h = self.gru(x, prev_h)
        prior_mean, prior_std = self._split_dist(self.prior_net(h))
        if deterministic:
            z = prior_mean
        else:
            z = prior_mean + torch.randn_like(prior_std) * prior_std
        return h, z

    def imagine_horizon(
        self,
        start_h: torch.Tensor,
        start_z: torch.Tensor,
        action_chunks: torch.Tensor,
        deterministic: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Roll out candidate action chunks (B, H, 3) purely in latent space.

        Returns (pred_progress: (B, H), pred_collision_prob: (B, H)).
        """
        h, z = start_h, start_z
        horizon = action_chunks.shape[1]
        progs = []
        cols = []
        for t in range(horizon):
            h, z = self.imagine_step(h, z, action_chunks[:, t], deterministic=deterministic)
            feat = torch.cat([h, z], dim=-1)
            progs.append(self.progress_head(feat).squeeze(-1))
            cols.append(torch.sigmoid(self.collision_head(feat).squeeze(-1)))
        return torch.stack(progs, dim=1), torch.stack(cols, dim=1)

    def compute_sequence_loss(
        self,
        bev_seq: torch.Tensor,       # (B, T, 4, 24, 24)
        lidar_seq: torch.Tensor,     # (B, T, 36)
        lang_emb: torch.Tensor,      # (B, 64)
        goal_rel_seq: torch.Tensor,  # (B, T, 3)
        act_seq: torch.Tensor,       # (B, T, 3) action applied AFTER obs t -> produces obs t+1
        prog_seq: torch.Tensor,      # (B, T) progress achieved by act_seq[:, t]
        col_seq: torch.Tensor,       # (B, T) collision indicator {0,1} for act_seq[:, t]
        kl_weight: float = 0.25,
        free_nats: float = 0.5,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        bsz, seq_len = bev_seq.shape[:2]
        device = bev_seq.device

        # Encode all timesteps in parallel
        flat_bev = bev_seq.reshape(bsz * seq_len, *bev_seq.shape[2:])
        flat_lidar = lidar_seq.reshape(bsz * seq_len, -1)
        flat_lang = lang_emb.unsqueeze(1).expand(bsz, seq_len, -1).reshape(bsz * seq_len, -1)
        flat_goal = goal_rel_seq.reshape(bsz * seq_len, -1)
        obs_embs = self.encoder(flat_bev, flat_lidar, flat_lang, flat_goal).reshape(bsz, seq_len, -1)

        h, z = self.init_state(bsz, device)
        prev_act = torch.zeros(bsz, self.act_dim, device=device)

        rec_losses = []
        prog_losses = []
        col_losses = []
        kl_losses = []

        # Observe posterior states across sequence
        post_states_h = []
        post_states_z = []
        for t in range(seq_len):
            step_out = self.observe_step(h, z, prev_act, obs_embs[:, t])
            h, z = step_out["h"], step_out["z"]
            post_states_h.append(h)
            post_states_z.append(z)
            feat = torch.cat([h, z], dim=-1)

            pred_obs = self.obs_decoder(feat)
            rec_losses.append(F.mse_loss(pred_obs, obs_embs[:, t].detach()))

            # KL balancing (DreamerV3 style: 80% prior toward posterior, 20% posterior toward prior)
            kl_prior = _gaussian_kl(
                step_out["post_mean"].detach(),
                step_out["post_std"].detach(),
                step_out["prior_mean"],
                step_out["prior_std"],
            )
            kl_post = _gaussian_kl(
                step_out["post_mean"],
                step_out["post_std"],
                step_out["prior_mean"].detach(),
                step_out["prior_std"].detach(),
            )
            kl_bal = 0.8 * kl_prior + 0.2 * kl_post
            kl_bal = torch.clamp(kl_bal.mean(), min=free_nats)
            kl_losses.append(kl_bal)

            prev_act = act_seq[:, t]

        # Multi-step open-loop dynamics rollout loss: from each state t, imagine next step(s) with act_t
        mean_col = float(col_seq[:, :-1].mean().item())
        pos_w = torch.tensor([min(6.0, max(1.0, (1.0 - mean_col) / (mean_col + 1e-4)))], device=device)
        for t in range(seq_len - 1):
            ih, iz = self.imagine_step(post_states_h[t], post_states_z[t], act_seq[:, t], deterministic=False)
            ifeat = torch.cat([ih, iz], dim=-1)
            pred_prog = self.progress_head(ifeat).squeeze(-1)
            pred_col_logit = self.collision_head(ifeat).squeeze(-1)
            prog_losses.append(F.smooth_l1_loss(pred_prog, prog_seq[:, t]))
            col_losses.append(F.binary_cross_entropy_with_logits(pred_col_logit, col_seq[:, t], pos_weight=pos_w))
            # Latent state alignment with actual posterior at t+1
            target_feat = torch.cat([post_states_h[t + 1], post_states_z[t + 1]], dim=-1).detach()
            rec_losses.append(0.5 * F.mse_loss(ifeat, target_feat))

        loss_rec = torch.stack(rec_losses).mean()
        loss_prog = torch.stack(prog_losses).mean()
        loss_col = torch.stack(col_losses).mean()
        loss_kl = torch.stack(kl_losses).mean()
        total = loss_rec + 2.0 * loss_prog + 1.5 * loss_col + kl_weight * loss_kl

        return total, {
            "total_loss": float(total.item()),
            "rec_loss": float(loss_rec.item()),
            "prog_loss": float(loss_prog.item()),
            "col_loss": float(loss_col.item()),
            "kl_loss": float(loss_kl.item()),
        }


def _gaussian_kl(
    mu1: torch.Tensor, std1: torch.Tensor, mu2: torch.Tensor, std2: torch.Tensor
) -> torch.Tensor:
    var1 = std1.pow(2)
    var2 = std2.pow(2)
    kl = torch.log(std2 / std1) + (var1 + (mu1 - mu2).pow(2)) / (2.0 * var2) - 0.5
    return kl.sum(dim=-1)


class WorldModelMPC:
    """Reranks candidate multimodal action chunks using NavRSSM latent imagination rollouts."""

    def __init__(
        self,
        world_model: NavRSSM,
        gamma: float = 0.92,
        w_progress: float = 2.5,
        w_collision: float = 2.0,
    ):
        self.world_model = world_model
        self.gamma = gamma
        self.w_progress = w_progress
        self.w_collision = w_collision

    @torch.no_grad()
    def select_best_chunk(
        self,
        h: torch.Tensor,              # (1, D_h)
        z: torch.Tensor,              # (1, D_z)
        candidate_chunks: torch.Tensor,  # (K, H, 3)
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        self.world_model.eval()
        k, horizon, _ = candidate_chunks.shape
        h_rep = h.expand(k, -1)
        z_rep = z.expand(k, -1)
        pred_prog, pred_col = self.world_model.imagine_horizon(h_rep, z_rep, candidate_chunks, deterministic=True)
        discounts = torch.tensor([self.gamma ** t for t in range(horizon)], device=candidate_chunks.device).unsqueeze(0)
        scores = (discounts * (self.w_progress * pred_prog - self.w_collision * pred_col)).sum(dim=1)
        best_idx = int(torch.argmax(scores).item())
        return candidate_chunks[best_idx], {
            "best_score": float(scores[best_idx].item()),
            "best_pred_col_max": float(pred_col[best_idx].max().item()),
            "mean_pred_col_max": float(pred_col.max(dim=1).values.mean().item()),
        }
