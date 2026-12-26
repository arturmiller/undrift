# undrift

**Tell Python which sensors your robot has. Get back where it is.**

![An underwater vehicle in yellow, and in blue where undrift thinks it is. Without the DVL they drift apart, with it they come together again.](docs/underwater.webp)

*Yellow: where the vehicle is. Blue: where undrift thinks it is. In the middle of the film one sensor is
switched off, and later on again. [Steer it yourself](tutorials/4-underwater.md).*

No sensor knows where a robot is. GPS is off by metres and does not work under water or indoors, wheels
slip, and an IMU (acceleration and turn rate) drifts away within seconds. Together they know quite well. undrift combines
them, and all it needs is a list:

```python
from undrift import GPS, IMU, NoSideSlip, Robot, Wheels

rover = Robot(
    IMU("/imu", at=(0.4, 0.0, 0.3)),  # where it is mounted, in metres
    GPS("/fix", at=(0.6, 0.0, 0.8)),
    Wheels("/odom", at=(0, 0, 0)),
    NoSideSlip(at=(0, 0, 0)),
)

track = rover.run(messages, start)  # position, orientation, velocity, and how sure they are
```

- **Any robot, any sensor.** Cars, boats, underwater vehicles. A sensor of your own is a function of one line.
- **No matrices to fill in.** undrift derives the equations and [shows them to you](docs/guide.md#the-equations). It can
  even [find the noise](docs/guide.md#let-undrift-find-the-noise) of your sensors in a recording.
- **It notices trouble.** Outliers, stuck sensors and GPS that jumps are left out, and undrift tells you.
- **Easy to install.** Python and NumPy, nothing else. [ROS 2](ros/undrift_ros/README.md) if you like.

On 42 km of real drives across a campus, a cheap GPS was off by 10 m on average, and undrift by
5 to 6 m. [All results](docs/results.md)

## Install

```
pip install git+https://github.com/arturmiller/undrift
```

## Tutorials

| | |
|---|---|
| [1. Install undrift](tutorials/1-install.md) | and find your first robot, in 5 minutes |
| [2. Sensors](tutorials/2-sensor.md) | the code and the formulas of all ten, and how to make your own |
| [3. Filters](tutorials/3-filter.md) | the code and the formulas of all three, and how to make your own |
| [4. Steer an underwater vehicle](tutorials/4-underwater.md) | with the keyboard, and switch its sensors off |
| [5. Your phone as a robot](tutorials/5-phone.md) | live, with nothing but its browser |
| [6. An underwater world in Gazebo](tutorials/6-gazebo.md) | with ROS 2, and the curves of its sensors in a second window |

## Read more

- **[Papers](papers/README.md)**: the idea behind undrift, and an experiment on real drives. Both are drafts.
- **[Guide](docs/guide.md)**: everything undrift can do, and its [limits](docs/guide.md#known-limits).
- **[Glossary](docs/glossary.md)**: all symbols and terms, from *bias* to *yaw*.

undrift is young. It was tested in simulation and on recordings of one real robot, and
things may still change. Questions and problems are welcome as an
[issue](https://github.com/arturmiller/undrift/issues). MIT license.
