#!/bin/bash
# Records the demo dive. Runs inside the POSIM container, see README.md.
# usage: record.sh <output directory>
set -m  # so that the background jobs can be stopped with Ctrl+C signals
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-dive}
model=/tmp/rexrov.sdf
python3 "$here/make_model.py" \
  "$(ros2 pkg prefix --share posim_robot_models)/description/rexrov/model.sdf" > $model

ros2 launch posim_demos posim_robot.launch.py world_file:="$here/flat_seabed.world" \
  world_name:=flat_seabed namespace:=rexrov model_file:=$model \
  headless:=true gui:=false paused:=false z:=-0.3 > /tmp/posim.log 2>&1 &
launch=$!
python3 "$here/gnss_bridge.py" &
gnss=$!
m=/model/rexrov
ros2 bag record -o "$out" --topics $m/imu $m/dvl/velocity $m/sea_pressure $m/magnetometer $m/fix $m/odometry \
  > /tmp/bag.log 2>&1 &
bag=$!
python3 "$here/pilot.py" $model
kill -INT $bag $gnss; wait $bag
kill -INT $launch; sleep 5
pkill -9 -f gz-sim-main  # it does not always stop with the launch file
true
