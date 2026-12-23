#!/bin/bash
# Records a new dive in POSIM and evaluates it. See README.md for the docker command.
set -e
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=${1:-/tmp/dive}
source /opt/ros/lyrical/setup.bash
source /opt/posim_ws/install/setup.bash
colcon --log-base /tmp/ws/log build --base-paths "$root/ros" \
  --build-base /tmp/ws/build --install-base /tmp/ws/install
source /tmp/ws/install/setup.bash
export PYTHONPATH=$root/src:$PYTHONPATH PYTHONWARNINGS=ignore
"$here/record.sh" "$out"
for filter in ekf ukf; do python3 "$here/rexrov.py" "$out" $filter; done
