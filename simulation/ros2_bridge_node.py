"""
ROS2 Bridge Node — CBF Controller ↔ PX4/Gazebo
================================================

Bridges the CLF-CBF-QP controller to a ROS2 UAV simulation or hardware
platform. Designed for PX4 SITL with Gazebo but compatible with any
ROS2-based UAV stack.

ROS2 Topic Structure
--------------------
Subscriptions:
  /drone/odometry          (nav_msgs/Odometry)    — UAV state
  /drone/obstacles         (custom/ObstacleArray) — detected obstacles
  /drone/goal              (geometry_msgs/Point)  — target position

Publications:
  /drone/cmd_accel         (geometry_msgs/Accel)  — acceleration command
  /drone/controller_diag   (custom/Diag)          — theory metrics

Parameters:
  ~controller_type         (str, default: "adaptive_qp")
  ~goal_x/y/z              (float)                — goal position
  ~delta_max               (float, default: 0.4)
  ~safe_margin             (float, default: 0.25)

Usage:
  ros2 run drone_cbf ros2_bridge_node --ros-args -p goal_x:=7.0

Dependencies:
  - rclpy, nav_msgs, geometry_msgs
  - Custom messages: cbf_interfaces (Obstacle, ObstacleArray, Diag)
"""

import numpy as np

try:
    import rclpy
    from rclpy.node import Node
    from nav_msgs.msg import Odometry
    from geometry_msgs.msg import Point, Accel, Vector3
    HAS_ROS2 = True
except ImportError:
    HAS_ROS2 = False


class CBFControllerNode(Node):
    """ROS2 node wrapping the CLF-CBF-QP controller."""

    def __init__(self):
        if not HAS_ROS2:
            raise ImportError("ROS2 (rclpy) not installed.")

        super().__init__("cbf_controller_node")

        # Parameters
        self.declare_parameter("controller_type", "adaptive_qp")
        self.declare_parameter("goal_x", 7.0)
        self.declare_parameter("goal_y", 0.0)
        self.declare_parameter("goal_z", 0.0)
        self.declare_parameter("delta_max", 0.4)
        self.declare_parameter("safe_margin", 0.25)

        # Goal
        gx = self.get_parameter("goal_x").value
        gy = self.get_parameter("goal_y").value
        gz = self.get_parameter("goal_z").value
        self.goal = np.array([gx, gy, gz])

        # Controller
        ctrl_type = self.get_parameter("controller_type").value
        self._controller = self._create_controller(ctrl_type)

        # State
        self._latest_state = np.zeros(6)
        self._obstacles = []

        # Subscriptions
        self._odom_sub = self.create_subscription(
            Odometry, "/drone/odometry", self._odom_callback, 10
        )
        self._goal_sub = self.create_subscription(
            Point, "/drone/goal", self._goal_callback, 10
        )

        # Publications
        self._accel_pub = self.create_publisher(
            Accel, "/drone/cmd_accel", 10
        )

        # Control timer (50 Hz)
        self._timer = self.create_timer(0.02, self._control_loop)

        self.get_logger().info(
            f"CBF Controller Node started (type={ctrl_type}, goal={self.goal})"
        )

    def _create_controller(self, ctrl_type):
        """Factory for controller creation."""
        dm = self.get_parameter("delta_max").value
        sm = self.get_parameter("safe_margin").value

        if ctrl_type == "adaptive_qp":
            from controllers.adaptive_qp_wrapper import AdaptiveQPController
            return AdaptiveQPController(
                goal=self.goal, delta_max=dm, safe_margin=sm,
                k_p=1.0, k_d=2.0, k_circ=3.0,
            )
        elif ctrl_type == "baseline_qp":
            from controllers.baseline_qp_wrapper import BaselineQPController
            return BaselineQPController(
                goal=self.goal, safe_margin=sm, k_p=1.0, k_d=2.0,
            )
        elif ctrl_type == "mpc":
            from controllers.mpc_controller import MPCController
            return MPCController(
                goal=self.goal, safe_margin=sm, use_waypoints=True,
            )
        else:
            raise ValueError(f"Unknown controller type: {ctrl_type}")

    def _odom_callback(self, msg):
        p = msg.pose.pose.position
        v = msg.twist.twist.linear
        self._latest_state = np.array([p.x, p.y, p.z, v.x, v.y, v.z])

    def _goal_callback(self, msg):
        self.goal = np.array([msg.x, msg.y, msg.z])
        self._controller.goal = self.goal

    def _control_loop(self):
        """Main control loop — called at 50 Hz."""
        if np.all(self._latest_state == 0):
            return  # No state received yet

        # Compute control
        u, metrics = self._controller.compute_control(
            self._latest_state, self._obstacles
        )

        # Publish acceleration command
        accel_msg = Accel()
        accel_msg.linear = Vector3(x=float(u[0]), y=float(u[1]), z=float(u[2]))
        self._accel_pub.publish(accel_msg)


def main():
    if not HAS_ROS2:
        print("ROS2 not installed. This is a template for ROS2 integration.")
        return

    rclpy.init()
    node = CBFControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
