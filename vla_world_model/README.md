# CMU-VLA World Model + Open-Vocabulary Diffusion VLA

This module upgrades `CMU-VLA-Challenge` from a closed-set COCO YOLOv8n + Mistral text-API heuristic pipeline into a learned **Open-Vocabulary 3D Semantic Mapping + Action-Conditioned Latent World Model (NavRSSM) + Action-Chunking Diffusion VLA Policy** system with a drop-in ROS Noetic bridge (`ros_bridge_node.py`).

## Architecture

1. **Open-Vocabulary 3D Semantic Map (`semantic_map.py`)**
   - Contrastively trained subword semantic encoder (`SubwordSemanticEncoder`, or optional `open_clip` via Colab scaling) mapping arbitrary indoor descriptions (`ottoman`, `nightstand`, `potted plant`, `folding screen`, `kettle`, `bedside table`) into an $L_2$-normalized embedding space.
   - Pose-aligned EMA 3D object fusion + spatial relation parser (`closest to`, `farthest from`, multi-waypoint `then / stop at`) projecting grounded belief heatmaps onto the robot's egocentric BEV frame.
2. **Action-Conditioned Latent World Model (`world_model.py`)**
   - `NavRSSM`: Recurrent State-Space Model (GRU deterministic state + Gaussian stochastic latent with DreamerV3-style KL balancing and free bits) conditioned on `(BEV_4x24x24, LiDAR_36, lang_emb, goal_rel)`.
   - Predicts 8-step open-loop goal progress and collision probabilities for latent Model Predictive Control (`WorldModelMPC`).
3. **Action-Chunking Diffusion VLA Policy (`vla_policy.py`)**
   - `ActionChunkDiffusionPolicy`: Conditional DDPM/DDIM 1D Temporal FiLM denoiser generating multimodal 8-step continuous robot motion chunks `[dx, dy, dyaw]`.
   - `GuidedVLAAgent`: Samples multimodal action chunks via 10-step DDIM and reranks them through `NavRSSM` latent imagination rollouts to avoid collisions and maximize goal progress.
4. **ROS Noetic Bridge (`ros_bridge_node.py`)**
   - Subscribes to `/state_estimation`, `/registered_scan`, `/traversable_area`, and `/challenge_question`, and publishes `/way_point_with_heading` and `/numerical_response`.

## Quickstart

```bash
# Run unit tests
pytest vla_world_model/tests -v

# Run local CPU training + 4-way controlled benchmark
python -m vla_world_model.train_and_eval --preset local

# Scale up on Colab GPU
python -m vla_world_model.colab_train
```

Outputs are saved to `vla_world_model/results/benchmark_summary.json` and `vla_world_model/results/vla_benchmark.png`.
