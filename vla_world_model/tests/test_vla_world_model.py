"""Unit and integration tests for vla_world_model package."""

from __future__ import annotations

import numpy as np
import torch

from vla_world_model.baseline import OriginalCOCOHeuristicBaseline
from vla_world_model.ros_bridge_node import CMUVLAROSBridge
from vla_world_model.scene_env import NavigationEnv, SceneLoader, astar_plan
from vla_world_model.semantic_map import OpenVocabSemanticMap3D, SubwordSemanticEncoder, train_contrastive_semantic_encoder
from vla_world_model.vla_policy import ActionChunkDiffusionPolicy, GuidedVLAAgent
from vla_world_model.world_model import NavRSSM, WorldModelMPC


def test_scene_loader_real_livingroom_and_all_scenes():
    loader = SceneLoader()
    scenes = loader.load_all_scenes(seed=7)
    assert len(scenes) == 15
    assert scenes["livingroom_1"].is_real_mesh is True
    assert len(scenes["livingroom_1"].objects) > 50
    assert "trajectory_q4" in scenes["livingroom_1"].expert_trajectories
    tasks = loader.build_tasks(scenes, tasks_per_scene=4, seed=7)
    assert len(tasks) >= 60


def test_navigation_env_lidar_bev_and_astar():
    loader = SceneLoader()
    scenes = loader.load_all_scenes(seed=7)
    scene = scenes["livingroom_1"]
    tasks = [t for t in loader.build_tasks({"livingroom_1": scene}, tasks_per_scene=4) if t.waypoints]
    env = NavigationEnv(scene)
    obs = env.reset(tasks[0])
    assert obs["lidar"].shape == (36,)
    assert obs["bev"].shape == (4, 24, 24)
    path = astar_plan(scene, env.pose[:2], tasks[0].waypoints[0])
    assert len(path) >= 2
    next_obs, done, info = env.step(np.array([0.1, 0.0, 0.1], dtype=np.float32))
    assert next_obs["bev"].shape == (4, 24, 24)
    assert isinstance(done, bool)
    assert "collided" in info


def test_open_vocab_semantic_map_spatial_grounding():
    enc, stats = train_contrastive_semantic_encoder(epochs=20, seed=42)
    assert np.isfinite(stats["contrastive_final_loss"])
    loader = SceneLoader()
    scene = loader.load_all_scenes(seed=7)["livingroom_1"]
    sem_map = OpenVocabSemanticMap3D(scene, enc)
    sem_map.update_from_observations(
        [(o, float(np.linalg.norm(o.center[:2])), float(np.arctan2(o.center[1], o.center[0]))) for o in scene.objects],
        np.zeros(3, dtype=np.float32),
    )
    node, conf, wps = sem_map.ground_query("Find the pillow on the sofa closest to the window.")
    assert node is not None
    assert conf > 0.3
    assert len(wps) == 1


def test_nav_rssm_and_diffusion_policy_shapes_and_losses():
    wm = NavRSSM()
    b, t = 4, 6
    bev = torch.rand(b, t, 4, 24, 24)
    lidar = torch.rand(b, t, 36)
    lang = torch.rand(b, 64)
    goal = torch.rand(b, t, 3)
    act = torch.randn(b, t, 3) * 0.2
    prog = torch.randn(b, t) * 0.1
    col = torch.randint(0, 2, (b, t)).float()

    loss, metrics = wm.compute_sequence_loss(bev, lidar, lang, goal, act, prog, col)
    assert torch.isfinite(loss)
    assert metrics["rec_loss"] >= 0.0

    policy = ActionChunkDiffusionPolicy(horizon=8)
    dp_loss = policy.compute_loss(bev[:, 0], lidar[:, 0], lang, goal[:, 0], torch.randn(b, 8, 3) * 0.2)
    assert torch.isfinite(dp_loss)
    samples = policy.sample_chunks(bev[:1, 0], lidar[:1, 0], lang[:1], goal[:1, 0], num_samples=4, ddim_steps=5)
    assert samples.shape == (4, 8, 3)

    mpc = WorldModelMPC(wm)
    h, z = wm.init_state(1, torch.device("cpu"))
    best, info = mpc.select_best_chunk(h, z, samples)
    assert best.shape == (8, 3)
    assert "best_score" in info


def test_guided_agent_baseline_and_ros_bridge():
    loader = SceneLoader()
    scene = loader.load_all_scenes(seed=7)["livingroom_1"]
    task = loader.build_tasks({"livingroom_1": scene}, tasks_per_scene=2)[0]
    env = NavigationEnv(scene)
    env.reset(task)

    enc = SubwordSemanticEncoder()
    sem_map = OpenVocabSemanticMap3D(scene, enc)
    policy = ActionChunkDiffusionPolicy()
    wm = NavRSSM()
    agent = GuidedVLAAgent(sem_map, policy, wm, use_world_model_mpc=True, num_candidates=3)
    agent.reset()
    act, info = agent.act(env, task.query)
    assert act.shape == (3,)
    assert "grounding_conf" in info

    base = OriginalCOCOHeuristicBaseline()
    base.reset()
    b_act, _ = base.act(env, task.query)
    assert b_act.shape == (3,)

    bridge = CMUVLAROSBridge()
    bridge.update_odometry(0.0, 0.0, 0.0)
    bridge.ingest_open_vocab_detections([("ottoman", 1.5, 0.5, 0.3)])
    bridge.current_question = "Find the ottoman"
    wp = bridge.step_waypoint()
    assert wp.shape == (3,)
    assert bridge.answer_numerical_query("How many ottomans?") >= 1
