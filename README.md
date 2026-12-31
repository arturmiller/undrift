# undrift

**Tell Python which sensors your robot has. Get back where it is.**

![An underwater vehicle in yellow, and in blue where undrift thinks it is. Without the DVL they drift apart, with it they come together again.](docs/underwater.webp)

*Yellow: where the vehicle is. Blue: where undrift thinks it is. In the middle of the film one sensor is
switched off, and later on again. [Steer it yourself](tutorials/5-underwater.md).*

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

- **Any robot, any sensor.** Cars, boats, underwater vehicles. A sensor of your own is
  [one formula](#a-sensor-of-your-own-is-one-formula).
- **Any motion.** An IMU, or without one [a formula of your own](tutorials/3-motion.md), for example with the commands to
  the motors.
- **Any filter.** EKF, UKF and particles are built in, and [your own](#a-filter-of-your-own-is-a-small-class) is a small class.
- **No matrices to fill in.** undrift derives the equations and
  [shows them to you](docs/guide.md#the-equations).
- **It notices trouble.** Outliers, stuck sensors and GPS that jumps are left out, and undrift tells you.
- **Late messages and constant errors.** A late reading goes where it belongs in time, and the filter can
  estimate errors that stay, such as a bias.
- **Easy to install.** Python and NumPy, nothing else. [ROS 2](ros/undrift_ros/README.md) if you like.

On 42 km of real drives across a campus, a cheap GPS was off by 10 m on average, and undrift by
5 to 6 m. [All results](docs/results.md)

## A sensor of your own is one formula

undrift does not know your sensor? Say what it should measure. This is a radio beacon that tells how far away it is:

```python
import numpy as np

from undrift import Sensor


class Distance(Sensor):
    dim = 1  # one value
    noise = 0.1  # metres

    @staticmethod
    def h(x, at, beacon_w=(20.0, 5.0, 1.0)):
        return np.linalg.norm(x.position_w(at) - beacon_w)


rover.add(Distance("/beacon", at=(0.5, 0.0, 1.2)))
```

That is all. The derivative, the mounting position, late messages, outliers, all filters and ROS 2 work as they do for the
built-in sensors. `print(rover.explain())` shows what undrift has made of it, with the derivative **H**:

```
Distance: /beacon
-----------------
    d = p_w + C_wb r_b - beacon_w
    h(x) = ‖d‖
    H[C_wb] = -dᵀ/‖d‖ [C_wb r_b]×
    H[p_w] = dᵀ/‖d‖
    R = 0.1²
```

## A filter of your own is a small class

A filter never sees a sensor type, so each one works with all sensors. Write `predict` and `expect`, or change only
what you do not like. This EKF trusts a reading less, the more surprising it is:

```python
from undrift import EKF


class Careful(EKF):
    def correct(self, x, P_xx, expected, z, R):
        error = z - expected.z
        surprise = error @ np.linalg.solve(expected.P_zz + R, error) / len(z)  # about 1 is normal
        return super().correct(x, P_xx, expected, z, R * max(1.0, surprise))


track = rover.run(messages, start, filter=Careful())
```

[Tutorial 4](tutorials/4-filter.md#make-your-own) shows when that helps, and what it costs.

## Why not something else?

Others can do parts of this, some of them better. We found none that has all of it:

| | A sensor of your own | A filter of your own | Ready for a robot |
|---|---|---|---|
| **undrift** | one formula in Python | a class in Python | yes, with ROS 2 |
| robot_localization | no, four message types | no | yes, with ROS 2 |
| FusionCore | not documented | no | yes, with ROS 2 |
| fuse | a plugin in C++ | a plugin in C++ | yes, with ROS 2 |
| navlie | one formula in Python | a class in Python | made for prototypes |
| MATLAB `insEKF` | one formula in MATLAB | no, but a motion model | generates C code, paid |

*Ready for a robot* means that it runs live, with real sensors and their messages. undrift is slower than C++ and much
younger than robot_localization. [The whole comparison](docs/comparison.md) has more libraries, sources, and
when to take which.

## Install

```
pip install git+https://github.com/arturmiller/undrift
```

## Tutorials

| | |
|---|---|
| [1. Install undrift](tutorials/1-install.md) | and find your first robot, in 5 minutes |
| [2. Sensors](tutorials/2-sensor.md) | the code and the formulas of all ten, and how to make your own |
| [3. Motion](tutorials/3-motion.md) | what happens between measurements, and how to use what the motors are told |
| [4. Filters](tutorials/4-filter.md) | the code and the formulas of all three, and how to make your own |
| [5. Steer an underwater vehicle](tutorials/5-underwater.md) | with the keyboard, and switch its sensors off |
| [6. Your phone as a robot](tutorials/6-phone.md) | live, with nothing but its browser |
| [7. An underwater world in Gazebo](tutorials/7-gazebo.md) | with ROS 2, and the curves of its sensors in a second window |
| [8. A pig in a pipeline](tutorials/8-pig.md) | find its way afterwards, with GPS only at both ends of 1 km |

## Read more

- **[Guide](docs/guide.md)**: everything undrift can do, and its [limits](docs/guide.md#known-limits).
- **[Coordinate systems](docs/coordinate_systems.md)**: world, robot and sensor, the signs of all angles, and how to convert from NED.
- **[Comparison](docs/comparison.md)**: undrift next to other libraries, and when to take which.
- **[Glossary](docs/glossary.md)**: all symbols and terms, from *bias* to *yaw*.

undrift is young. It was tested in simulation and on recordings of one real robot, and
things may still change. Questions and problems are welcome as an
[issue](https://github.com/arturmiller/undrift/issues). MIT license.
