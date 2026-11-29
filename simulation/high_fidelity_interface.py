"""
High-Fidelity Simulation Interface
====================================

Design for integrating the CLF-CBF-QP controller with high-fidelity
UAV simulators (AirSim, Gazebo). This module provides the interface
abstraction layer — the actual simulator connection requires the
respective SDK to be installed.

Architecture
------------
    Controller (this project)  ←→  SimInterface  ←→  Simulator (AirSim/Gazebo)

The SimInterface abstracts away simulator-specific details, allowing
the same controller code to run on:
    - Low-fidelity: Pure Python double-integrator (for rapid prototyping)
    - High-fidelity: AirSim/Unreal Engine (for photorealistic validation)
    - High-fidelity: Gazebo + PX4 (for hardware-in-the-loop)

Usage (conceptual)
------------------
    from simulation.high_fidelity_interface import create_sim_interface

    sim = create_sim_interface("airsim")  # or "gazebo" or "python"
    controller = AdaptiveQPController(goal=...)

    while not done:
        x = sim.get_state()           # 6D state from simulator
        obstacles = sim.get_obstacles()  # detected obstacles
        u, _ = controller.compute_control(x, obstacles)
        sim.send_control(u)           # acceleration/thrust command
"""

from abc import ABC, abstractmethod
import numpy as np


class SimInterface(ABC):
    """
    Abstract interface for high-fidelity UAV simulation.

    Implementations: AirSimInterface, GazeboInterface, PythonInterface.
    """

    @abstractmethod
    def connect(self):
        """Establish connection to the simulator."""
        ...

    @abstractmethod
    def get_state(self):
        """
        Get current UAV state.

        Returns
        -------
        x : np.ndarray, shape (6,)
            [px, py, pz, vx, vy, vz] in world frame.
        """
        ...

    @abstractmethod
    def send_control(self, u):
        """
        Send control command to UAV.

        Parameters
        ----------
        u : np.ndarray, shape (3,)
            Acceleration command [ax, ay, az] in world frame.
        """
        ...

    @abstractmethod
    def get_obstacles(self):
        """
        Get detected obstacle positions and radii.

        Returns
        -------
        obstacles : list of dict
            [{"pos": np.array([x,y,z]), "radius": float}, ...]
        """
        ...

    @abstractmethod
    def reset(self):
        """Reset simulation to initial state."""
        ...

    @abstractmethod
    def disconnect(self):
        """Clean disconnect from simulator."""
        ...


class PythonSimInterface(SimInterface):
    """
    Pure Python double-integrator simulation (existing low-fidelity).

    This is the DEFAULT interface used for rapid prototyping and
    algorithm development. The same controller code works with
    AirSimInterface or GazeboInterface without modification.
    """

    def __init__(self, dynamics, environment):
        self.dynamics = dynamics
        self.env = environment

    def connect(self):
        pass

    def get_state(self):
        return self.env.get_observation()

    def send_control(self, u):
        self.env.step(u)

    def get_obstacles(self):
        return self.env.get_obstacles()

    def reset(self):
        return self.env.reset()

    def disconnect(self):
        pass


class AirSimInterface(SimInterface):
    """
    AirSim/Unreal Engine high-fidelity interface.

    Requires: pip install airsim (Microsoft AirSim Python API)

    Maps our acceleration command to AirSim's moveByVelocity or
    moveByAngleThrottle API.

    NOTE: This is an interface DESIGN. Actual instantiation requires
    AirSim to be installed and an Unreal environment to be running.
    """

    def __init__(self, drone_name="Drone1", control_mode="acceleration"):
        self.drone_name = drone_name
        self.control_mode = control_mode
        self._client = None
        self._connected = False

    def connect(self):
        """
        Connect to AirSim.

        Requires AirSim executable running with API enabled.
        """
        try:
            import airsim
            self._client = airsim.MultirotorClient()
            self._client.confirmConnection()
            self._client.enableApiControl(True, self.drone_name)
            self._client.armDisarm(True, self.drone_name)
            self._connected = True
            print(f"[AirSim] Connected to drone: {self.drone_name}")
        except ImportError:
            raise ImportError(
                "AirSim not installed. Install with: pip install airsim\n"
                "Or use PythonSimInterface for low-fidelity simulation."
            )
        except Exception as e:
            raise ConnectionError(f"Failed to connect to AirSim: {e}")

    def get_state(self):
        if not self._connected:
            raise RuntimeError("AirSim not connected. Call connect() first.")

        state = self._client.getMultirotorState(self.drone_name)
        pos = state.kinematics_estimated.position
        vel = state.kinematics_estimated.linear_velocity

        return np.array([
            pos.x_val, pos.y_val, pos.z_val,
            vel.x_val, vel.y_val, vel.z_val,
        ])

    def send_control(self, u):
        """
        Send acceleration command.

        AirSim's moveByVelocity doesn't directly accept acceleration.
        We integrate acceleration to velocity and use velocity control,
        or use moveByAngleThrottle for direct thrust control.
        """
        if not self._connected:
            raise RuntimeError("AirSim not connected.")

        if self.control_mode == "velocity":
            # Integrate acceleration → velocity change
            # Requires tracking current velocity target
            dt = 0.05
            # Simplified: direct velocity command
            v_current = self.get_state()[3:6]
            v_target = v_current + u * dt
            self._client.moveByVelocityAsync(
                v_target[0], v_target[1], v_target[2],
                0.1,  # duration
                vehicle_name=self.drone_name,
            )

    def get_obstacles(self):
        """
        Get obstacles from AirSim environment.

        In a real setup, this would use AirSim's built-in sensors
        (lidar, depth camera) or a pre-loaded obstacle map.
        """
        # Placeholder: return empty (use pre-loaded map)
        return []

    def reset(self):
        if self._connected:
            self._client.reset()
            # Re-arm after reset
            self._client.enableApiControl(True, self.drone_name)
            self._client.armDisarm(True, self.drone_name)

    def disconnect(self):
        if self._connected:
            self._client.armDisarm(False, self.drone_name)
            self._client.enableApiControl(False, self.drone_name)
            self._connected = False


class GazeboInterface(SimInterface):
    """
    Gazebo + PX4/ROS2 high-fidelity interface.

    Requires: ROS2 with Gazebo and PX4 SITL.

    Uses ROS2 topics to communicate with the simulated UAV:
        - Subscribe: /drone/odometry for state
        - Publish: /drone/cmd_accel for acceleration command
    """

    def __init__(self, drone_ns="/drone0"):
        self.drone_ns = drone_ns
        self._node = None
        self._connected = False
        self._latest_state = np.zeros(6)

    def connect(self):
        try:
            import rclpy
            from rclpy.node import Node
            from nav_msgs.msg import Odometry
            from geometry_msgs.msg import Accel

            rclpy.init()
            self._node = Node("cbf_controller_node")

            # State subscriber
            def odom_callback(msg):
                p = msg.pose.pose.position
                v = msg.twist.twist.linear
                self._latest_state = np.array([p.x, p.y, p.z, v.x, v.y, v.z])

            self._node.create_subscription(
                Odometry, f"{self.drone_ns}/odometry", odom_callback, 10
            )

            # Control publisher
            self._accel_pub = self._node.create_publisher(
                Accel, f"{self.drone_ns}/cmd_accel", 10
            )

            self._connected = True
            print(f"[Gazebo] Connected to drone: {self.drone_ns}")
        except ImportError:
            raise ImportError(
                "ROS2 (rclpy) not installed. "
                "Use PythonSimInterface for low-fidelity simulation."
            )

    def get_state(self):
        if not self._connected:
            raise RuntimeError("Gazebo not connected.")
        # Spin once to get latest message
        import rclpy
        rclpy.spin_once(self._node, timeout_sec=0.01)
        return self._latest_state.copy()

    def send_control(self, u):
        if not self._connected:
            raise RuntimeError("Gazebo not connected.")
        from geometry_msgs.msg import Accel, Vector3
        msg = Accel()
        msg.linear = Vector3(x=u[0], y=u[1], z=u[2])
        self._accel_pub.publish(msg)

    def get_obstacles(self):
        return []  # Would use Gazebo model states or a pre-loaded map

    def reset(self):
        pass  # Would use ROS2 service to reset simulation

    def disconnect(self):
        if self._connected:
            self._node.destroy_node()
            import rclpy
            rclpy.shutdown()
            self._connected = False


# ==============================================================================
# Factory
# ==============================================================================

def create_sim_interface(sim_type, **kwargs):
    """
    Factory function for simulation interface.

    Parameters
    ----------
    sim_type : str — "python", "airsim", or "gazebo".
    **kwargs — Passed to the interface constructor.

    Returns
    -------
    SimInterface instance.
    """
    if sim_type == "python":
        return PythonSimInterface(**kwargs)
    elif sim_type == "airsim":
        return AirSimInterface(**kwargs)
    elif sim_type == "gazebo":
        return GazeboInterface(**kwargs)
    else:
        raise ValueError(f"Unknown sim_type '{sim_type}'. "
                         f"Use 'python', 'airsim', or 'gazebo'.")
