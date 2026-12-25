#!/bin/bash
# Steer the RexROV in Gazebo from the browser. See README.md for the docker command.
# usage: play.sh [ekf|ukf|particles]
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
echo "Starting Gazebo. This takes about a minute ..."
source /opt/ros/lyrical/setup.bash
source /opt/posim_ws/install/setup.bash
colcon --log-base /tmp/ws/log build --base-paths "$root/ros" \
  --build-base /tmp/ws/build --install-base /tmp/ws/install > /tmp/build.log
source /tmp/ws/install/setup.bash
export PYTHONPATH=$root/src:$PYTHONPATH PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1

model=/tmp/rexrov.sdf
python3 "$here/make_model.py" \
  "$(ros2 pkg prefix --share posim_robot_models)/description/rexrov/model.sdf" > $model
ros2 launch posim_demos posim_robot.launch.py world_file:="$here/flat_seabed.world" \
  world_name:=flat_seabed namespace:=rexrov model_file:=$model \
  headless:=true gui:=false paused:=false z:=-0.3 > /tmp/posim.log 2>&1 &
python3 "$here/gnss_bridge.py" &
trap 'pkill -9 -f gz-sim-main; kill $(jobs -p) 2> /dev/null' EXIT
trap exit INT TERM
python3 "$here/play.py" $model "$@" &
wait $!
