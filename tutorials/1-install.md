# 1. Install undrift

You need Python 3.10 or newer. undrift works on Linux, macOS and Windows, and brings only NumPy along.

## Install

In a new folder:

```
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install git+https://github.com/arturmiller/undrift
```

With [uv](https://docs.astral.sh/uv/) it is `uv init`, and then:

```
uv add git+https://github.com/arturmiller/undrift
```

undrift is not on PyPI yet, so `pip install undrift` does not work.

## Find your first robot

Save this as `first.py`. It simulates a rover that drives for a minute, and lets undrift find out where it was.

```python
from undrift import GPS, IMU, NoSideSlip, Robot, Wheels, sim

# The robot: its sensors, and where they are mounted (forward, left, up, in metres)
rover = Robot(
    IMU("/imu", at=(0.4, 0.0, 0.3)),
    GPS("/fix", at=(0.6, 0.0, 0.8)),
    Wheels("/odom", at=(0, 0, 0)),
    NoSideSlip(at=(0, 0, 0)),
)

# A simulated drive: the true path, and what the sensors measure on it
truth = sim.rover_drive(60)
messages = sim.record(rover, truth, rates={"/fix": 1, "/odom": 20})
start = sim.uncertain_start(truth)

track = rover.run(messages, start)

print(track.position[-1])
print(f"Error: {sim.rms(track, truth):.2f} m")
```

Run it with `python first.py`. The last line should be:

```
Error: 0.20 m
```

The simulated GPS alone is off by 1.2 m.

## What just happened

- **`Robot`** is the description. `NoSideSlip` is not a device but knowledge: a rover does not move sideways.
- **`messages`** are the readings, each a `Message(t, topic, value)`. The topic says which sensor it comes from.
  Here they are simulated. With your own data you make this list yourself.
- **`start`** says where the robot begins, and how sure that is: `Start(position=(0, 0, 0), yaw_deg=90)`.
  Yaw is counted from east, to the left.
- **`track`** is the result: `track.t`, `track.position`, `track.yaw` and more for every moment.

If something looks wrong, `print(track.diagnosis())` compares each sensor with what undrift expected of it.

## The examples

The examples, and the vehicle of [tutorial 4](4-underwater.md), are in the repository. With uv:

```
git clone https://github.com/arturmiller/undrift
cd undrift
uv run examples/rover.py
```

This draws the drive of a rover that loses GPS for 40 seconds into `docs/rover_ekf.png`.

## With ROS 2

undrift itself does not need ROS. To use it as a node, see [undrift_ros](../ros/undrift_ros/README.md).

**Next:** [Make a sensor](2-sensor.md)
