"""ROS 2 Humble launch file for CleanBot S1 (robot_state_publisher + slam_toolbox + Nav2).

Launches inside WSL2 Ubuntu-22.04 with dedicated ROS_DOMAIN_ID=47 for Nav2/SLAM
(relay/bridge uses ROS_DOMAIN_ID=46; strictly isolated from go2-inspection 44/45).

Usage inside WSL2:
    ROS_DOMAIN_ID=47 ros2 launch tools/ros/cleanbot_nav2.launch.py
    ROS_DOMAIN_ID=47 ros2 launch tools/ros/cleanbot_nav2.launch.py mode:=slam
    ROS_DOMAIN_ID=47 ros2 launch tools/ros/cleanbot_nav2.launch.py launch_relay:=true
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

CLEANBOT_BRIDGE_DOMAIN_ID = 46
CLEANBOT_NAV2_DOMAIN_ID = 47
FORBIDDEN_GO2_DOMAINS = frozenset({44, 45})


def resolve_cleanbot_paths() -> dict[str, Path]:
    """Return canonical paths to CleanBot S1 URDF, Nav2 YAML, SLAM YAML, and relay script."""
    return {
        "root": ROOT,
        "urdf": ROOT / "robots" / "cleanbot_s1.urdf",
        "nav2_yaml": HERE / "cleanbot_nav2.yaml",
        "slam_yaml": HERE / "cleanbot_slam.yaml",
        "fastdds_xml": HERE / "cleanbot_fastdds_udp.xml",
        "relay_py": HERE / "wsl_cleanbot_relay.py",
    }


def _validate_domain_id(domain_str: str | None) -> int:
    domain = int(domain_str) if (domain_str and domain_str.strip().isdigit()) else CLEANBOT_NAV2_DOMAIN_ID
    if domain in FORBIDDEN_GO2_DOMAINS:
        raise ValueError(
            f"ROS_DOMAIN_ID={domain} collides with go2-inspection (44/45). "
            f"Use ROS_DOMAIN_ID={CLEANBOT_NAV2_DOMAIN_ID} for CleanBot Nav2/SLAM "
            f"(and {CLEANBOT_BRIDGE_DOMAIN_ID} for bridge/relay)."
        )
    return domain


def _build_nodes(context: Any) -> list[Any]:
    from launch.actions import ExecuteProcess, RegisterEventHandler, Shutdown
    from launch.event_handlers import OnProcessExit
    from launch.substitutions import LaunchConfiguration
    from launch_ros.actions import Node

    _validate_domain_id(os.environ.get("ROS_DOMAIN_ID"))

    mode = (LaunchConfiguration("mode").perform(context) or "nav2").strip().lower()
    use_sim_time_raw = (LaunchConfiguration("use_sim_time").perform(context) or "false").strip().lower()
    use_sim_time = use_sim_time_raw in ("1", "true", "yes", "on")
    use_slam_raw = (LaunchConfiguration("use_slam").perform(context) or "true").strip().lower()
    use_slam = use_slam_raw in ("1", "true", "yes", "on")
    launch_relay_raw = (LaunchConfiguration("launch_relay").perform(context) or "false").strip().lower()
    launch_relay = launch_relay_raw in ("1", "true", "yes", "on")
    map_yaml = (LaunchConfiguration("map").perform(context) or "").strip()

    paths = resolve_cleanbot_paths()
    urdf_path = paths["urdf"]
    nav2_yaml = str(paths["nav2_yaml"])
    slam_yaml = str(paths["slam_yaml"])

    if not urdf_path.is_file():
        raise FileNotFoundError(f"CleanBot S1 URDF not found: {urdf_path}")

    robot_description = urdf_path.read_text(encoding="utf-8")
    sim_param = {"use_sim_time": use_sim_time}

    nodes: list[Any] = [
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name="robot_state_publisher",
            output="screen",
            parameters=[sim_param, {"robot_description": robot_description}],
        ),
    ]

    if launch_relay:
        nodes.append(
            ExecuteProcess(
                cmd=[
                    sys.executable,
                    str(paths["relay_py"]),
                    "--nav2-domain",
                    str(CLEANBOT_NAV2_DOMAIN_ID),
                    "--bridge-domain",
                    str(CLEANBOT_BRIDGE_DOMAIN_ID),
                ],
                output="screen",
            )
        )

    if mode == "slam" or use_slam:
        nodes.append(
            Node(
                package="slam_toolbox",
                executable="async_slam_toolbox_node",
                name="slam_toolbox",
                output="screen",
                parameters=[slam_yaml, sim_param],
            )
        )

    if mode == "nav2":
        lifecycle_nodes: list[str] = []
        if (not use_slam) and map_yaml:
            nodes.append(
                Node(
                    package="nav2_map_server",
                    executable="map_server",
                    name="map_server",
                    output="screen",
                    parameters=[sim_param, {"yaml_filename": str(Path(map_yaml).resolve())}],
                )
            )
            nodes.append(
                Node(
                    package="nav2_amcl",
                    executable="amcl",
                    name="amcl",
                    output="screen",
                    parameters=[nav2_yaml, sim_param],
                )
            )
            lifecycle_nodes.extend(["map_server", "amcl"])

        nodes.extend(
            [
                Node(
                    package="nav2_controller",
                    executable="controller_server",
                    name="controller_server",
                    output="screen",
                    parameters=[nav2_yaml, sim_param],
                    remappings=[("cmd_vel", "cmd_vel_nav")],
                ),
                Node(
                    package="nav2_smoother",
                    executable="smoother_server",
                    name="smoother_server",
                    output="screen",
                    parameters=[nav2_yaml, sim_param],
                ),
                Node(
                    package="nav2_planner",
                    executable="planner_server",
                    name="planner_server",
                    output="screen",
                    parameters=[nav2_yaml, sim_param],
                ),
                Node(
                    package="nav2_behaviors",
                    executable="behavior_server",
                    name="behavior_server",
                    output="screen",
                    parameters=[nav2_yaml, sim_param],
                ),
                Node(
                    package="nav2_bt_navigator",
                    executable="bt_navigator",
                    name="bt_navigator",
                    output="screen",
                    parameters=[nav2_yaml, sim_param],
                ),
                Node(
                    package="nav2_waypoint_follower",
                    executable="waypoint_follower",
                    name="waypoint_follower",
                    output="screen",
                    parameters=[nav2_yaml, sim_param],
                ),
                Node(
                    package="nav2_velocity_smoother",
                    executable="velocity_smoother",
                    name="velocity_smoother",
                    output="screen",
                    parameters=[nav2_yaml, sim_param],
                    remappings=[
                        ("cmd_vel", "cmd_vel_nav"),
                        ("cmd_vel_smoothed", "/cmd_vel"),
                    ],
                ),
            ]
        )
        lifecycle_nodes.extend(
            [
                "controller_server",
                "smoother_server",
                "planner_server",
                "behavior_server",
                "bt_navigator",
                "waypoint_follower",
                "velocity_smoother",
            ]
        )
        nodes.append(
            Node(
                package="nav2_lifecycle_manager",
                executable="lifecycle_manager",
                name="lifecycle_manager_navigation",
                output="screen",
                parameters=[
                    sim_param,
                    {
                        "autostart": True,
                        "node_names": lifecycle_nodes,
                        "bond_timeout": 4.0,
                    },
                ],
            )
        )
    elif mode != "slam":
        raise ValueError(f"Unsupported mode {mode!r}; expected 'nav2' or 'slam'")

    handlers = [
        RegisterEventHandler(
            OnProcessExit(
                target_action=nodes[0],
                on_exit=[Shutdown(reason="robot_state_publisher exited")],
            )
        )
    ]
    return [*handlers, *nodes]


def generate_launch_description() -> Any:
    from launch import LaunchDescription
    from launch.actions import DeclareLaunchArgument, OpaqueFunction

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "mode",
                default_value="nav2",
                choices=["nav2", "slam"],
                description="Launch full Nav2+SLAM stack ('nav2') or mapping only ('slam')",
            ),
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="false",
                description="Use /clock simulation time (default false for live UDP relay)",
            ),
            DeclareLaunchArgument(
                "use_slam",
                default_value="true",
                description="Run online async slam_toolbox alongside Nav2 (set false with map:=...)",
            ),
            DeclareLaunchArgument(
                "map",
                default_value="",
                description="Optional static map YAML path when use_slam:=false",
            ),
            DeclareLaunchArgument(
                "launch_relay",
                default_value="false",
                description="Also spawn wsl_cleanbot_relay.py from this launch file",
            ),
            OpaqueFunction(function=_build_nodes),
        ]
    )
