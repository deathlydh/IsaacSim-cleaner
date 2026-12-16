#!/usr/bin/env bash
# CleanBot S1 — WSL2 Ubuntu-22.04 ROS 2 Humble Nav2 & SLAM Launcher
# Strict ROS_DOMAIN_ID isolation (NO overlap with go2-inspection 44/45):
#   - Bridge / Relay domain: ROS_DOMAIN_ID=46 (CLEANBOT_BRIDGE_DOMAIN_ID)
#   - Nav2 / SLAM domain:    ROS_DOMAIN_ID=47 (CLEANBOT_NAV2_DOMAIN_ID)
#
# Usage (from WSL2 Ubuntu-22.04):
#   bash tools/ros/cleanbot_nav2.sh all          # Start UDP relay + Nav2 + SLAM + robot_state_publisher
#   bash tools/ros/cleanbot_nav2.sh nav2         # Start Nav2 + SLAM only (ROS_DOMAIN_ID=47)
#   bash tools/ros/cleanbot_nav2.sh slam         # Start SLAM mapping only (ROS_DOMAIN_ID=47)
#   bash tools/ros/cleanbot_nav2.sh relay        # Start Windows<->WSL2 UDP relay only (bridge domain 46)
#   bash tools/ros/cleanbot_nav2.sh check        # Verify ROS 2 Humble, Nav2, SLAM, URDF & XML profiles
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

export CLEANBOT_BRIDGE_DOMAIN_ID="${CLEANBOT_BRIDGE_DOMAIN_ID:-46}"
export CLEANBOT_NAV2_DOMAIN_ID="${CLEANBOT_NAV2_DOMAIN_ID:-47}"
export CLEANBOT_UDP_LISTEN_PORT="${CLEANBOT_UDP_LISTEN_PORT:-19610}"
export CLEANBOT_UDP_REPLY_PORT="${CLEANBOT_UDP_REPLY_PORT:-19611}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-$REPO_ROOT/tools/ros/cleanbot_fastdds_udp.xml}"

for dom in "$CLEANBOT_BRIDGE_DOMAIN_ID" "$CLEANBOT_NAV2_DOMAIN_ID"; do
    if [[ "$dom" == "44" || "$dom" == "45" ]]; then
        echo "[ERROR] ROS_DOMAIN_ID=$dom collides with go2-inspection (44/45). Use 46 (bridge) and 47 (nav2)." >&2
        exit 2
    fi
done

if [[ ! -f /opt/ros/humble/setup.bash ]]; then
    echo "[ERROR] ROS 2 Humble not found at /opt/ros/humble/setup.bash." >&2
    echo "        See tools/ros/README_WSL_NAV2.md for installation steps." >&2
    exit 1
fi

# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash

CMD="${1:-all}"
if [[ $# -gt 0 ]]; then
    shift
fi

case "$CMD" in
    all)
        echo "[CleanBot S1] Starting WSL2 ROS 2 Humble stack..."
        echo "  Bridge domain : ROS_DOMAIN_ID=${CLEANBOT_BRIDGE_DOMAIN_ID}"
        echo "  Nav2/SLAM     : ROS_DOMAIN_ID=${CLEANBOT_NAV2_DOMAIN_ID}"
        echo "  UDP Relay     : listen :${CLEANBOT_UDP_LISTEN_PORT} -> reply :${CLEANBOT_UDP_REPLY_PORT}"
        echo "  FastDDS XML   : ${FASTRTPS_DEFAULT_PROFILES_FILE}"

        RELAY_PID=""
        cleanup() {
            if [[ -n "$RELAY_PID" ]] && kill -0 "$RELAY_PID" 2>/dev/null; then
                kill "$RELAY_PID" 2>/dev/null || true
                wait "$RELAY_PID" 2>/dev/null || true
            fi
        }
        trap cleanup EXIT INT TERM

        ROS_DOMAIN_ID="$CLEANBOT_NAV2_DOMAIN_ID" python3 "$REPO_ROOT/tools/ros/wsl_cleanbot_relay.py" \
            --listen-port "$CLEANBOT_UDP_LISTEN_PORT" \
            --reply-port "$CLEANBOT_UDP_REPLY_PORT" \
            --bridge-domain "$CLEANBOT_BRIDGE_DOMAIN_ID" \
            --nav2-domain "$CLEANBOT_NAV2_DOMAIN_ID" &
        RELAY_PID=$!

        export ROS_DOMAIN_ID="$CLEANBOT_NAV2_DOMAIN_ID"
        flock --nonblock --no-fork "/tmp/cleanbot-nav2-${ROS_DOMAIN_ID}.lock" \
            ros2 launch "$REPO_ROOT/tools/ros/cleanbot_nav2.launch.py" mode:=nav2 "$@"
        ;;
    nav2)
        export ROS_DOMAIN_ID="$CLEANBOT_NAV2_DOMAIN_ID"
        exec flock --nonblock --no-fork "/tmp/cleanbot-nav2-${ROS_DOMAIN_ID}.lock" \
            ros2 launch "$REPO_ROOT/tools/ros/cleanbot_nav2.launch.py" mode:=nav2 "$@"
        ;;
    slam)
        export ROS_DOMAIN_ID="$CLEANBOT_NAV2_DOMAIN_ID"
        exec flock --nonblock --no-fork "/tmp/cleanbot-nav2-${ROS_DOMAIN_ID}.lock" \
            ros2 launch "$REPO_ROOT/tools/ros/cleanbot_nav2.launch.py" mode:=slam "$@"
        ;;
    relay)
        export ROS_DOMAIN_ID="$CLEANBOT_BRIDGE_DOMAIN_ID"
        exec python3 "$REPO_ROOT/tools/ros/wsl_cleanbot_relay.py" \
            --listen-port "$CLEANBOT_UDP_LISTEN_PORT" \
            --reply-port "$CLEANBOT_UDP_REPLY_PORT" \
            --bridge-domain "$CLEANBOT_BRIDGE_DOMAIN_ID" \
            --nav2-domain "$CLEANBOT_NAV2_DOMAIN_ID" \
            "$@"
        ;;
    check)
        echo "[CleanBot S1] Checking ROS 2 Humble environment..."
        echo "  ROS_DISTRO=$ROS_DISTRO"
        echo "  CLEANBOT_BRIDGE_DOMAIN_ID=$CLEANBOT_BRIDGE_DOMAIN_ID"
        echo "  CLEANBOT_NAV2_DOMAIN_ID=$CLEANBOT_NAV2_DOMAIN_ID"
        echo "  FASTRTPS_DEFAULT_PROFILES_FILE=$FASTRTPS_DEFAULT_PROFILES_FILE"
        for pkg in robot_state_publisher slam_toolbox nav2_bringup nav2_controller nav2_planner; do
            if ros2 pkg prefix "$pkg" >/dev/null 2>&1; then
                echo "  [OK] package: $pkg"
            else
                echo "  [MISSING] package: $pkg" >&2
                exit 1
            fi
        done
        for f in robots/cleanbot_s1.urdf tools/ros/cleanbot_nav2.yaml tools/ros/cleanbot_slam.yaml tools/ros/cleanbot_fastdds_udp.xml; do
            if [[ -f "$REPO_ROOT/$f" ]]; then
                echo "  [OK] file: $f"
            else
                echo "  [MISSING] file: $f" >&2
                exit 1
            fi
        done
        echo "[CleanBot S1] WSL2 ROS 2 Humble check PASSED."
        ;;
    *)
        echo "Usage: cleanbot_nav2.sh {all|nav2|slam|relay|check} [launch_args...]" >&2
        exit 2
        ;;
esac
