# undrift and others

What other libraries can do, what only undrift does, and when to take something else. As of December 2026, from their
documentation, papers and code. We have run only robot_localization ourselves, on
[one simulated dive](../examples/rexrov/robot_localization/README.md). Something wrong or out of date? Please open an
[issue](https://github.com/arturmiller/undrift/issues).

- [In short](#in-short)
- [Sensors and filters of your own](#sensors-and-filters-of-your-own)
- [What else undrift does](#what-else-undrift-does)
- [When to take something else](#when-to-take-something-else)

## In short

undrift is not the only library that takes any sensor. It is the only one we found that needs no more than one
formula for it **and** brings what a robot needs in operation: ready sensors with their mounting positions, late
messages, a check for faulty sensors, and ROS 2.

- The usual ROS packages are ready to run, but take a fixed set of sensors, or need a plugin in C++.
- Libraries in which a sensor is just as short, such as navlie, are made for research and prototypes.
- Commercial navigation systems accept finished positions or velocities from outside, but no formula.

## Sensors and filters of your own

| | A sensor of your own | A filter of your own | ROS 2 | License |
|---|---|---|---|---|
| **undrift** | a Python class with one formula, exact derivative | a Python class with two methods | yes | MIT |
| [robot_localization](https://github.com/cra-ros-pkg/robot_localization) | no. It takes [four message types](https://arxiv.org/abs/2307.15236): odometry, IMU, pose, twist | no, EKF or UKF | yes | Apache 2.0 |
| [fuse](https://github.com/locusrobotics/fuse) | a plugin in C++ that makes constraints | the optimizer is a plugin | yes | BSD |
| [FusionCore](https://github.com/manankharwar/fusioncore) | not documented. IMU, wheels, GPS, compass, visual SLAM | no, UKF | yes | Apache 2.0 |
| [Holistic Fusion](https://github.com/leggedrobotics/holistic_fusion) | a class in C++, no derivative by hand | no, factor graph | yes | BSD |
| [MaRS](https://github.com/aau-cns/mars_lib) | three files in C++, with derivative and residual | no | yes | no commercial use |
| [MINS](https://github.com/rpng/MINS) | not documented. IMU, cameras, LiDAR, GNSS, wheels | no | yes | GPL 3 |
| [NavToolkit](https://github.com/is4s/NavToolkit) | a class in [Python](https://is4s.github.io/NavToolkit/tutorial/adding_support_python.html) or C++ that gives z, H and R | yes, they can be swapped | not found | Apache 2.0 |
| [navlie](https://github.com/decargroup/navlie) | a Python class with formula and covariance, numeric derivative | yes | no, but converts two ROS 1 messages | MIT |
| [rednose](https://github.com/commaai/rednose) | equations in SymPy, from which code is generated | no | not found | MIT |
| [MATLAB insEKF](https://www.mathworks.com/help/fusion/ug/design-fusion-filter-for-custom-sensors.html) | a class with one formula, numeric derivative | no, but a motion model | not checked | paid |
| [OxTS Generic Aiding](https://oxfordtechnicalsolutions.github.io/source/longform/overview.html) | only position, velocity, speed, attitude or heading | no | not checked | needs an OxTS device |

[GTSAM](https://gtsam.org), [SymForce](https://github.com/symforce-org/symforce),
[UKF-M](https://arxiv.org/abs/2002.00878), [PyPose](https://github.com/pypose/pypose) and
[FilterPy](https://filterpy.readthedocs.io) are building blocks: good ones, but the localization of a robot is what you
build with them.

A **motion of your own**, for a robot without an IMU, is [one formula](../tutorials/3-motion.md) in undrift, with an exact
derivative. navlie has this too, as a class with formula and covariance and a numeric derivative, and MATLAB
insEKF takes a motion model as well. With an IMU undrift always uses the
IMU as input, there navlie is more flexible.

## What else undrift does

We found these three nowhere else:

- **It shows the equations of your robot.** [`explain`](guide.md#the-equations) writes the state, *h*, **H** and **R** of
  all sensors as formulas, taken from the code that runs. SymForce, rednose and MATLAB derive symbolically, too, but there
  you write the equations as symbols in the first place.
- **Exact derivatives of plain NumPy code,** even with `if` and `while`. No SymPy, no PyTorch, no compiler.
- **It asks who is wrong, the sensor or the filter.** A sensor that repeats itself or contradicts the others
  is ignored until it fits again. After a wrong start the filter follows the sensor instead.
  [How](guide.md#faulty-sensors)

These are good to have, but others have them, too:

| undrift | Also in |
|---|---|
| puts [late messages](guide.md#gps-pressure-and-delays) where they belong | robot_localization, FusionCore, MaRS, Holistic Fusion |
| estimates [errors that stay](guide.md#errors-that-do-not-average-out), such as a bias | FusionCore (IMU), navlie (IMU), MaRS, NavToolkit, rednose, MATLAB |
| [smooths](guide.md#smoothing-a-recording) a recording | navlie, rednose, Holistic Fusion, MATLAB |
| finds an [unknown start](guide.md#which-filter) with particles | NavToolkit has a particle filter, marked as experimental |

## When to take something else

- **You need something proven.** robot_localization has run on many robots for years. undrift is young.
- **You have cameras or LiDAR** and want to use their raw data: MINS. undrift has no such sensor.
- **You measure the motion between two moments,** for example with visual odometry: fuse or Holistic Fusion. In undrift a
  sensor can only depend on the present state.
- **You need a smooth `odom` frame** in ROS: robot_localization. undrift publishes only `map` → `base_link` so far.
- **It must be very fast** or run on a microcontroller: anything in C++. undrift takes about 0.14 ms per IMU step
  on a server CPU.
