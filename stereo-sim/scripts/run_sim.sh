#!/usr/bin/env bash
#
# Start the stereo-camera quadcopter demo inside the fcs-demo container:
#
#   1. builds the fcs_stereo ROS 2 package (into ~/stereo_ws, outside the mounted repo)
#   2. Gazebo Harmonic server with the textured walled world (headless, EGL rendering)
#   3. Micro XRCE-DDS agent (PX4 <-> ROS 2)
#   4. PX4 SITL, attached to the x500_stereo quadcopter already in the world
#   5. ROS 2: camera bridge, stereo_depth (OpenCV SGBM) and web teleop (UI on port 8080)
#
# Usage: run_sim.sh [--gui] [--port N]
#   --gui     also open the Gazebo GUI (needs a working X11 DISPLAY)
#   --port N  web UI port inside the container (default 8080)
#
# Ctrl-C stops everything. Logs are in /tmp/stereo-sim/.

set -euo pipefail

SIM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PX4_DIR="${PX4_DIR:-$HOME/PX4-Autopilot}"
PX4_BUILD="$PX4_DIR/build/px4_sitl_default"
WS_DIR="${STEREO_WS:-$HOME/stereo_ws}"
LOG_DIR=/tmp/stereo-sim
WORLD=stereo_walls
MODEL_NAME=x500_stereo_0
GUI=0
PORT=8080

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gui) GUI=1 ;;
    --port) PORT="$2"; shift ;;
    -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
  shift
done

log() { printf '\033[1;36m[stereo-sim]\033[0m %s\n' "$*"; }
die() { printf '\033[1;31m[stereo-sim] %s\033[0m\n' "$*" >&2; exit 1; }

mkdir -p "$LOG_DIR"
export PYTHONDONTWRITEBYTECODE=1   # don't write __pycache__ into the mounted repo
export STEREO_SIM_ROOT_PID=$$      # root of the process tree shown in the web UI's Processes view

# ROS setup scripts reference unset variables, so relax -u while sourcing.
set +u
# shellcheck disable=SC1091
source /opt/ros/jazzy/setup.bash
# shellcheck disable=SC1091
source "$HOME/ros2_ws/install/setup.bash"
set -u

# Leftovers from a previous run in the same container would clash.
pkill -f "gz sim" 2>/dev/null || true
pkill -f "MicroXRCEAgent" 2>/dev/null || true
pkill -x px4 2>/dev/null || true
sleep 1

PIDS=()
cleanup() {
  trap - EXIT INT TERM
  log "Shutting down..."
  for pid in "${PIDS[@]}"; do kill "$pid" 2>/dev/null || true; done
  pkill -f "gz sim" 2>/dev/null || true
  pkill -x px4 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# ---------------------------------------------------------------- 1. ROS 2 package
log "Building ROS 2 package fcs_stereo -> $WS_DIR"
mkdir -p "$WS_DIR"
(
  cd "$WS_DIR"
  colcon build --symlink-install --base-paths "$SIM_DIR/ros2" \
    --event-handlers console_cohesion- >"$LOG_DIR/colcon.log" 2>&1
) || { cat "$LOG_DIR/colcon.log"; die "colcon build failed"; }
set +u
# shellcheck disable=SC1091
source "$WS_DIR/install/setup.bash"
set -u

# ---------------------------------------------------------------- 2. Gazebo
# PX4's Gazebo environment: model/world paths, PX4 gz plugins, server config.
export GZ_SIM_RESOURCE_PATH="${GZ_SIM_RESOURCE_PATH:-}" GZ_SIM_SYSTEM_PLUGIN_PATH="${GZ_SIM_SYSTEM_PLUGIN_PATH:-}"
# shellcheck disable=SC1091
source "$PX4_BUILD/rootfs/gz_env.sh"
export GZ_SIM_RESOURCE_PATH="$SIM_DIR/models:$SIM_DIR/worlds:$GZ_SIM_RESOURCE_PATH"

if [[ ! -f "$SIM_DIR/worlds/$WORLD.sdf" ]]; then
  log "Generating world and textures"
  python3 "$SIM_DIR/scripts/generate_world.py"
fi
log "Starting Gazebo (world: $WORLD, headless rendering)"
gz sim -r -s --headless-rendering -v 2 "$SIM_DIR/worlds/$WORLD.sdf" >"$LOG_DIR/gazebo.log" 2>&1 &
PIDS+=($!)

for _ in $(seq 1 60); do
  if gz service -i --service "/world/$WORLD/scene/info" 2>/dev/null | grep -q "Service providers"; then
    break
  fi
  sleep 1
done
gz service -i --service "/world/$WORLD/scene/info" 2>/dev/null | grep -q "Service providers" \
  || { tail -n 30 "$LOG_DIR/gazebo.log"; die "Gazebo did not start (see $LOG_DIR/gazebo.log)"; }

if [[ $GUI == 1 ]]; then
  if [[ -n "${DISPLAY:-}" ]]; then
    log "Starting Gazebo GUI on $DISPLAY"
    gz sim -g >"$LOG_DIR/gazebo-gui.log" 2>&1 &
    PIDS+=($!)
  else
    log "--gui given but DISPLAY is not set; skipping the Gazebo GUI"
  fi
fi

# ---------------------------------------------------------------- 3. XRCE-DDS agent
log "Starting Micro XRCE-DDS agent (udp 8888)"
MicroXRCEAgent udp4 -p 8888 >"$LOG_DIR/xrce-agent.log" 2>&1 &
PIDS+=($!)

# ---------------------------------------------------------------- 4. PX4 SITL
# 4001 = gz_x500 airframe. PX4 attaches to the model spawned by the world file.
# Without RC or a ground station: no RC input expected, no RC/datalink-loss
# failsafes. NAV_DLL_ACT is re-applied below because the multicopter defaults
# override the PX4_PARAM_ value.
log "Starting PX4 SITL (airframe 4001 gz_x500, model $MODEL_NAME)"
(
  cd "$PX4_BUILD"
  PX4_GZ_STANDALONE=1 \
  PX4_SYS_AUTOSTART=4001 \
  PX4_GZ_WORLD="$WORLD" \
  PX4_GZ_MODEL_NAME="$MODEL_NAME" \
  PX4_PARAM_COM_RC_IN_MODE=4 \
  PX4_PARAM_COM_RCL_EXCEPT=4 \
  PX4_PARAM_NAV_RCL_ACT=0 \
  exec ./bin/px4 -d >"$LOG_DIR/px4.log" 2>&1
) &
PIDS+=($!)

for _ in $(seq 1 60); do
  grep -q "Startup script returned successfully" "$LOG_DIR/px4.log" 2>/dev/null && break
  sleep 1
done
grep -q "Startup script returned successfully" "$LOG_DIR/px4.log" \
  || { tail -n 30 "$LOG_DIR/px4.log"; die "PX4 did not start (see $LOG_DIR/px4.log)"; }
"$PX4_BUILD/bin/px4-param" set NAV_DLL_ACT 0 >/dev/null
log "PX4 is up"

# ---------------------------------------------------------------- 5. ROS 2 nodes
log "Starting ROS 2 nodes: camera bridge, stereo depth, SLAM, path planner, obstacle avoidance, web UI"
log "  >>> Open http://localhost:$PORT in a browser on the host <<<"
ros2 launch fcs_stereo fcs_stereo.launch.py http_port:="$PORT" &
PIDS+=($!)

# Exit (and clean up everything) as soon as any component dies.
set +e
wait -n "${PIDS[@]}"
log "A component exited; logs are in $LOG_DIR"
