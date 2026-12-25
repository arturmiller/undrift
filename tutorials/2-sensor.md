# 2. Make a sensor

undrift knows the common sensors: `IMU`, `GPS`, `Wheels`, `DVL`, `Depth`, `Pressure`, `Magnetometer` and `Compass`.
This tutorial adds one it does not know: a radio beacon that tells how far away it is.

## One function is enough

A sensor is a function that says **what it should measure** if the robot is in state `x`. For the distance to a beacon:

```python
import numpy as np

from undrift import GPS, IMU, Robot, sensor, sim

BEACON = np.array([20.0, 5.0, 1.0])  # east, north, up, in metres


@sensor(dim=1, noise=0.1)
def distance(x):
    return np.linalg.norm(x.position - BEACON)
```

`dim` is the number of values it measures, `noise` how much they scatter (standard deviation, here 10 cm). That is
all. undrift derives the rest from your function.

## Try it without hardware

Take a vehicle with only an IMU and GPS, and let the GPS fail for 20 seconds:

```python
truth = sim.rover_drive(60)
start = sim.uncertain_start(truth)


def largest_error(robot):
    """Largest error in metres while there is no GPS."""
    rates = {"/fix": 1, "/beacon": 5, "/other_beacon": 5}  # measurements per second
    gps_works = {"/fix": lambda t, x: not 30 < t < 50}
    messages = sim.record(robot, truth, rates, available=gps_works)
    track = robot.run(messages, start)
    without_gps = (track.t > 30) & (track.t < 50)
    return sim.position_error(track, truth)[without_gps].max()


def vehicle():
    return Robot(IMU("/imu", at=(0.4, 0.0, 0.3)), GPS("/fix", at=(0.6, 0.0, 0.8)))


print(f"IMU and GPS:    {largest_error(vehicle()):.1f} m")

with_beacon = vehicle().add(distance("/beacon"))
print(f"with a beacon:  {largest_error(with_beacon):.1f} m")
```

`distance("/beacon")` makes a sensor that listens to the topic `/beacon`. The result:

```
IMU and GPS:    15.1 m
with a beacon:  3.7 m
```

One distance puts the robot on a circle, but not on a point. A second beacon helps:

```python
OTHER = np.array([-30.0, 60.0, 2.0])


@sensor(dim=1, noise=0.1)
def other_distance(x):
    return np.linalg.norm(x.position - OTHER)


with_two = with_beacon.add(other_distance("/other_beacon"))
print(f"with two:       {largest_error(with_two):.1f} m")
```

```
with two:       0.7 m
```

This is one drive. Others differ, but the order stays the same.

## Look at the equations

```python
print(with_beacon.explain(start))
```

Among others, this prints what undrift has made of your function, with its derivative **H**:

```
distance: /beacon
-----------------
    d = p - BEACON
    h(x) = ‖d‖
    H[p] = dᵀ/‖d‖
    R = 0.1²
```

If this is not what you meant, you have found a mistake before the robot has.

## What a sensor can use

| In `x` | Meaning |
|---|---|
| `x.position` | position of the robot in the world: east, north, up |
| `x.velocity` | velocity in the world |
| `x.rotation` | matrix from the robot to the world. `x.rotation.T @ v` turns a world vector into the robot |
| `x.yaw` | heading in radians, from east to the left |
| `x.angular_velocity` | turn rate of the robot, in the robot |
| `x.position_at(point)` | position of a point on the robot, given as (forward, left, up) |
| `x.velocity_at(point)` | velocity of that point, in the robot |

## Three things that real sensors do

**They are not in the middle of the robot.** Use the point where the sensor is:

```python
ANTENNA = np.array([0.5, 0.0, 1.2])


@sensor(dim=1, noise=0.1)
def distance_of_antenna(x):
    return np.linalg.norm(x.position_at(ANTENNA) - BEACON)
```

**They have errors that stay.** Say how large the error may be, and undrift finds it along the way. Here the
distance may always be too long or too short by about half a metre:

```python
@sensor(dim=1, noise=0.1, learns={"offset": (0.5, 0.0)})
def distance_with_offset(x, offset):
    return np.linalg.norm(x.position - BEACON) + offset[0]
```

The second number says how fast it changes, 0 is never. For errors that come and go use
`fading(0.5, 60)`: about half a metre, and a different one after a minute.

**They measure angles.** 179 and -179 degrees are nearly the same, but their difference is not. So use cosine and
sine, in the function and in the message. This is a camera that sees the beacon to its side:

```python
@sensor(dim=2, noise=0.05)
def direction(x):
    to_beacon = x.rotation.T @ (BEACON - x.position)
    angle = np.arctan2(to_beacon[1], to_beacon[0])
    return np.array([np.cos(angle), np.sin(angle)])
```

## Use it on your robot

Each reading is a message with the time of the measurement, the topic, and the values:

```python
from undrift import Message

message = Message(12.5, "/beacon", [23.4])
```

`robot.run(messages, start)` takes a recording. For a running robot, make an estimator and feed it one by one:

```python
estimator = with_beacon.estimator(start)
for estimate in estimator.process(message):
    print(estimate.t, estimate.x.position)
```

(With an IMU there is one estimate for each IMU reading, so this prints nothing yet.) In ROS 2 publish the value as
`std_msgs/Float64`, or [convert any other type](../ros/undrift_ros/README.md#message-types).

## If it does not work

- `print(track.diagnosis())` shows for each sensor how many readings were left out and how large the errors are.
  Many left out: is the noise larger than you said, or is a sign or an axis wrong?
- `track.events` says if a sensor was ignored for a longer time, and why.
- You do not know the noise? undrift can [find it in a recording](../docs/guide.md#let-undrift-find-the-noise).
- An `if` on the state works, but undrift cannot look into it. It then uses a numeric derivative, which is slower.

**Next:** [Make a filter](3-filter.md), or [steer an underwater vehicle](4-underwater.md)
