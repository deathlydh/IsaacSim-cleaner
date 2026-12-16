# CleanBot S1 — WSL2 ROS 2 Humble Nav2 & SLAM Setup Guide

This directory contains the complete ROS 2 Humble navigation and SLAM stack for **CleanBot S1**,
designed to run inside **WSL2 Ubuntu-22.04** and connect cleanly to the Windows SCADA / Isaac Sim
backend over UDP/JSON (`adapters/ros2_nav2_bridge.py`).

## 1. Dedicated Ports & ROS Domain Isolation

| Component | Setting | Notes |
| :--- | :--- | :--- |
| Bridge / Relay Domain | `ROS_DOMAIN_ID=46` | Isolated from `go2-inspection` (`42–45`) |
| Nav2 / SLAM Domain | `ROS_DOMAIN_ID=47` | Isolated from `go2-inspection` (`42–45`) |
| Windows → WSL2 UDP | `127.0.0.1:19610` | 90-ray LiDAR scan, odometry, goal, crowd metadata |
| WSL2 → Windows UDP | `127.0.0.1:19611` | `cmd_vel` (`vx`, `wz`), `nav2_status`, `planner_path`, heartbeat |
| FastDDS Profile | `tools/ros/cleanbot_fastdds_udp.xml` | Forces UDPv4 transport for WSL2 DDS reliability |

## 2. One-Time Installation inside WSL2 Ubuntu-22.04

Install ROS 2 Humble Desktop (or Base) plus the required Nav2, SLAM, and URDF packages:

```bash
sudo apt update
sudo apt install -y \
  ros-humble-navigation2 \
  ros-humble-nav2-bringup \
  ros-humble-slam-toolbox \
  ros-humble-robot-state-publisher \
  ros-humble-rmw-fastrtps-cpp
```

Verify installation from the repository root inside WSL2:

```bash
cd /mnt/d/IsaacSim-cleaner
bash tools/ros/cleanbot_nav2.sh check
```

## 3. Running CleanBot S1 with WSL2 Nav2

### Option A: 1-Click Windows Launch
Double-click `Cleaner_Nav2_WSL_Start.bat` in the repository root. It starts the WSL2 ROS 2 Humble
stack (`tools/ros/cleanbot_nav2.sh all`) in a separate console window and launches the SCADA
backend with `--nav-engine ros2_nav2` (`CLEANBOT_NAV_ENGINE=ros2_nav2`).

### Option B: Manual Two-Terminal Launch
1. In **WSL2 Ubuntu-22.04**:
   ```bash
   cd /mnt/d/IsaacSim-cleaner
   bash tools/ros/cleanbot_nav2.sh all
   ```
2. In **Windows PowerShell**:
   ```powershell
   python launcher.py --auto-isaac --nav-engine ros2_nav2 --restart-existing
   ```

> **Graceful Fallback:** If WSL2 or the ROS 2 relay is offline or stopped at any time,
> `Ros2Nav2Bridge` automatically falls back to the built-in Python A* planner without interrupting
> the mission or SCADA UI.

## 4. Topics & TF Tree (`robots/cleanbot_s1.urdf`)

- **TF tree:** `map -> odom -> base_footprint -> base_link -> perception_deck -> (lidar_link, front_cam_link, left_cam_link, right_cam_link, floor_cam_link, imu_link)`,
  plus 4 continuous wheel joints (`front_left_wheel`, `front_right_wheel`, `rear_left_wheel`, `rear_right_wheel`)
  and `cleaning_attachment -> (auger_link, chute_link [-75..+75 deg])`.
- **Topics:**
  - `/perception/scan` (`sensor_msgs/LaserScan`, 90 rays, 0.25–20.0 m)
  - `/base/odom` (`nav_msgs/Odometry`)
  - `/goal_pose` (`geometry_msgs/PoseStamped`)
  - `/cmd_vel` and `/base/cmd_vel` (`geometry_msgs/Twist`)
  - `/plan` (`nav_msgs/Path`)

## 5. Troubleshooting

- **`$'\r': command not found` when running `cleanbot_nav2.sh`:** Ensure `tools/ros/cleanbot_nav2.sh`
  has Unix LF (`\n`) line endings (never CRLF). Run `sed -i 's/\r$//' tools/ros/cleanbot_nav2.sh`.
- **WSL2 UDP packets not reaching Windows (NAT mode):** `Ros2Nav2Bridge` binds `0.0.0.0` by
  default and automatically discovers the running WSL2 `eth0` IPv4 (via `wsl --list --running`
  + `hostname -I`) whenever Windows NAT mode does not forward `127.0.0.1` UDP. You can also
  pin the target host explicitly with `CLEANBOT_NAV2_HOST=<wsl_ip>` or enable
  `networkingMode=mirrored` in `%USERPROFILE%\.wslconfig` (Windows 11).
  Note that `wsl_cleanbot_relay.py` replies directly to the incoming packet source IP and
  `reply_port`, which supports both NAT and mirrored WSL2 networking.
- **FastDDS shared-memory errors in WSL2:** Always keep `FASTRTPS_DEFAULT_PROFILES_FILE` pointing
  to `tools/ros/cleanbot_fastdds_udp.xml` (automatically configured by `cleanbot_nav2.sh`).
- **Port or domain conflict with `go2-inspection`:** `cleanbot_nav2.sh` rejects `ROS_DOMAIN_ID=44`
  and `45` and defaults to `46` (bridge) and `47` (Nav2/SLAM).
