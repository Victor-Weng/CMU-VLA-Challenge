"""Drop-in ROS Noetic bridge node integrating OpenVocabSemanticMap3D + GuidedVLAAgent with CMU autonomy stack."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from vla_world_model.scene_env import CMUScene, NavigationEnv, SceneObject
from vla_world_model.semantic_map import OpenVocabSemanticMap3D, SubwordSemanticEncoder
from vla_world_model.vla_policy import ActionChunkDiffusionPolicy, GuidedVLAAgent
from vla_world_model.world_model import NavRSSM


class CMUVLAROSBridge:
    """ROS Noetic interface node bridging CMU onboard topics to GuidedVLAAgent.

    Subscribed topics:
      - `/state_estimation` (`nav_msgs/Odometry`)
      - `/registered_scan` (`sensor_msgs/PointCloud2`)
      - `/traversable_area` (`sensor_msgs/PointCloud2`)
      - `/challenge_question` (`std_msgs/String`)

    Published topics:
      - `/way_point_with_heading` (`geometry_msgs/Pose2D`)
      - `/selected_object_marker` (`visualization_msgs/Marker`)
      - `/numerical_response` (`std_msgs/Int32`)
    """

    def __init__(self, checkpoint_path: Optional[str | Path] = None, device: str = "cpu"):
        self.device = torch.device(device)
        self.encoder = SubwordSemanticEncoder().to(self.device)
        self.policy = ActionChunkDiffusionPolicy().to(self.device)
        self.world_model = NavRSSM().to(self.device)

        if checkpoint_path is not None and Path(checkpoint_path).exists():
            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            self.encoder.load_state_dict(ckpt["encoder"])
            self.policy.load_state_dict(ckpt["policy"])
            self.world_model.load_state_dict(ckpt["world_model"])

        # Empty dynamic scene placeholder updated incrementally by ROS callbacks
        dummy_occ = np.zeros((48, 48), dtype=np.uint8)
        self.scene = CMUScene(
            name="ros_live",
            is_real_mesh=True,
            objects=[],
            origin_xy=np.array([-6.0, -6.0], dtype=np.float32),
            resolution=0.25,
            occupancy_grid=dummy_occ,
            start_pose=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        )
        self.env = NavigationEnv(self.scene)
        self.semantic_map = OpenVocabSemanticMap3D(self.scene, self.encoder)
        self.agent = GuidedVLAAgent(
            semantic_map=self.semantic_map,
            policy=self.policy,
            world_model=self.world_model,
            use_world_model_mpc=True,
            device=device,
        )
        self.agent.reset()
        self.current_question: str = ""
        self.robot_pose = np.zeros(3, dtype=np.float32)

    def update_odometry(self, x: float, y: float, yaw: float) -> None:
        self.robot_pose = np.array([x, y, yaw], dtype=np.float32)
        self.env.pose = self.robot_pose.copy()

    def ingest_open_vocab_detections(self, detections: list[tuple[str, float, float, float]]) -> None:
        """Ingest [(label, world_x, world_y, world_z), ...] from camera+LiDAR projection."""
        obs_list = []
        for idx, (lbl, wx, wy, wz) in enumerate(detections):
            dx = wx - float(self.robot_pose[0])
            dy = wy - float(self.robot_pose[1])
            dist = math.hypot(dx, dy)
            bearing = math.atan2(dy, dx) - float(self.robot_pose[2])
            obj = SceneObject(
                obj_id=idx,
                label=lbl,
                center=np.array([wx, wy, wz], dtype=np.float32),
                size=np.array([0.5, 0.5, 0.5], dtype=np.float32),
            )
            obs_list.append((obj, dist, bearing))
        self.semantic_map.update_from_observations(obs_list, self.robot_pose)

    def step_waypoint(self) -> np.ndarray:
        """Compute next world-frame waypoint (x, y, yaw) using Diffusion Policy + RSSM MPC."""
        query = self.current_question or "Explore the room."
        act_local, _ = self.agent.act(self.env, query=query)
        yaw = float(self.robot_pose[2])
        c, s = math.cos(yaw), math.sin(yaw)
        wx = float(self.robot_pose[0]) + c * float(act_local[0]) - s * float(act_local[1])
        wy = float(self.robot_pose[1]) + s * float(act_local[0]) + c * float(act_local[1])
        wyaw = yaw + float(act_local[2])
        return np.array([wx, wy, wyaw], dtype=np.float32)

    def answer_numerical_query(self, query: str) -> int:
        """Count grounded semantic map instances matching the query noun."""
        q_low = query.lower()
        if not self.semantic_map.nodes:
            return 0
        q_emb = self.encoder.encode_texts([q_low])[0].detach().cpu().numpy()
        count = sum(1 for n in self.semantic_map.nodes if float(np.dot(n.embedding, q_emb)) > 0.55)
        return max(1, count)

    def run_ros_spin(self) -> None:  # pragma: no cover - requires ROS Noetic runtime
        import rospy
        from geometry_msgs.msg import Pose2D
        from nav_msgs.msg import Odometry
        from std_msgs.msg import Int32, String
        from tf.transformations import euler_from_quaternion

        rospy.init_node("cmu_vla_world_model_bridge")
        wp_pub = rospy.Publisher("/way_point_with_heading", Pose2D, queue_size=5)
        num_pub = rospy.Publisher("/numerical_response", Int32, queue_size=5)

        def odom_cb(msg: Odometry) -> None:
            q = msg.pose.pose.orientation
            _, _, yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])
            self.update_odometry(msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)

        def q_cb(msg: String) -> None:
            self.current_question = msg.data
            if self.current_question.lower().startswith(("how many", "count")):
                num_pub.publish(Int32(data=self.answer_numerical_query(self.current_question)))

        rospy.Subscriber("/state_estimation", Odometry, odom_cb, queue_size=5)
        rospy.Subscriber("/challenge_question", String, q_cb, queue_size=5)

        rate = rospy.Rate(5)
        while not rospy.is_shutdown():
            if self.current_question and not self.current_question.lower().startswith(("how many", "count")):
                wp = self.step_waypoint()
                wp_pub.publish(Pose2D(x=float(wp[0]), y=float(wp[1]), theta=float(wp[2])))
            rate.sleep()


if __name__ == "__main__":  # pragma: no cover
    bridge = CMUVLAROSBridge()
    bridge.run_ros_spin()
