# undrift_ros

[undrift](../../README.md) as a ROS 2 node. Tested with Jazzy and Lyrical.

```python
#!/usr/bin/env python3
from undrift import GPS, IMU, LocalFrame, NoSideSlip, Robot, Start, Wheels
from undrift_ros import run

rover = Robot(
    IMU("/imu", at="tf"),
    GPS("/fix", at="tf", frame=LocalFrame()),
    Wheels("/wheel/odometry", at=(0, 0, 0)),
    NoSideSlip(at=(0, 0, 0)),
)

run(rover, start=Start(yaw_deg=90, yaw_std_deg=10), filter="ekf")
```

`at="tf"` takes the mounting position from TF, by the frame in the header of the first message.
`at=(x, y, z)` gives it by hand.

| | |
|---|---|
| Publishes | `/undrift/odometry` (`nav_msgs/Odometry`) and the transform `map` → `base_link` |
| Options of `run` | `world_frame`, `base_frame`, `publish_tf`, `name` |
| Replay a bag | `undrift_ros.replay(robot, "path/to/bag", start)` returns the track |

## Message types

They are looked up on the running system, so there is nothing to configure.

| Type | For |
|---|---|
| `sensor_msgs/Imu` | `IMU`, or `Compass` for the heading in its orientation |
| `sensor_msgs/NavSatFix` | `GPS` with a `LocalFrame` |
| `sensor_msgs/FluidPressure` | `Pressure` |
| `sensor_msgs/MagneticField` | `Magnetometer` |
| `geometry_msgs/PointStamped` | `GPS` in local metres, `Depth` |
| `geometry_msgs/TwistStamped`, `TwistWithCovarianceStamped`, `nav_msgs/Odometry` | `Wheels`, `DVL` |
| `marine_acoustic_msgs/Dvl`, `posim_interfaces/DVL` | `DVL` |
| `std_msgs/Float64`, `Float64MultiArray` | your own sensor, with the time of arrival |
| `geometry_msgs/Twist`, `TwistStamped`, `WrenchStamped` | the input of [your own motion](../../tutorials/3-motion.md): six values, forward, left, up, then around these axes |

Any other type takes a function:

```python
from undrift_ros import converter


@converter("my_msgs/msg/Altitude")
def altitude(msg, sensor):
    return [msg.altitude], None  # value and covariance, None if unknown
```

## Install

undrift itself is a Python package without ROS:

```
pip install git+https://github.com/arturmiller/undrift
cd ~/ros2_ws/src && git clone https://github.com/arturmiller/undrift
cd .. && colcon build --packages-select undrift_ros
```

For a complete example with a simulated vehicle, see [tutorial 7](../../tutorials/7-gazebo.md).

## Good to know

- The time in the message header counts, so the clocks of the sensors have to agree.
- A covariance of zeros means unknown. The noise of the undrift sensor is used then.
- The position jumps when GPS corrects it. There is no separate smooth `odom` frame yet.
- Every message runs through Python. That suits a few hundred messages per second.
