# Guide

What undrift can do, topic by topic. If you are new here, start with the [tutorials](../tutorials/README.md).

- [Conventions](#conventions)
- [Without an IMU](#without-an-imu)
- [GPS, pressure and delays](#gps-pressure-and-delays)
- [Heading](#heading)
- [Faulty sensors](#faulty-sensors)
- [Errors that do not average out](#errors-that-do-not-average-out)
- [Which filter?](#which-filter)
- [Smoothing a recording](#smoothing-a-recording)
- [The equations](#the-equations)
- [How it works](#how-it-works)
- [Known limits](#known-limits)
- [Working on undrift](#working-on-undrift)

The examples use these two robots:

```python
from undrift import DVL, GPS, IMU, Depth, NoSideSlip, Robot, Wheels

rover = Robot(
    IMU("/imu", at=(0.4, 0.0, 0.3)),
    GPS("/fix", at=(0.6, 0.0, 0.8)),
    Wheels("/odom", at=(0, 0, 0)),
    NoSideSlip(at=(0, 0, 0)),
)

auv = Robot(
    IMU("/imu_front", at=(0.4, 0.1, 0.0)),
    IMU("/imu_rear", at=(-0.5, -0.1, 0.0), rpy_deg=(0, 0, 180)),
    DVL("/dvl", at=(0.0, 0.0, -0.2), rpy_deg=(180, 0, 0)),
    Depth("/depth", at=(-0.3, 0.0, 0.1)),
    GPS("/fix", at=(0.0, 0.0, 0.3)),
)

track = auv.run(messages, start, filter="ekf")  # or "ukf", "particles"
```

[Sensors](../tutorials/2-sensor.md), [motions](../tutorials/3-motion.md) and [filters](../tutorials/4-filter.md) have a tutorial
each: what there is, and how to make your own.

## Conventions

- Metres, seconds, radians. Names of angles in degrees end in `_deg`.
- World: x east, y north, z up. Robot: x forward, y left, z up. All about them, and how to convert from NED, is in
  [Coordinate systems](coordinate_systems.md).
- `at` and `rpy_deg` are relative to `base_link`, and so are the results. A sensor without `at` is an error, not a zero.

## Without an IMU

The robot is then assumed to carry on as before between messages. Something else has to say what
is level, on the ground usually `FlatGround`.

```python
from undrift import FlatGround

cart = Robot(
    GPS("/fix", at=(0.6, 0.0, 0.8)),
    Wheels("/odom", at=(0, 0, 0), yaw_rate=True),
    NoSideSlip(at=(0, 0, 0)),
    FlatGround(),
)
```

That is only a guess. If you know more, for example what the motors are told, write it as a formula:

```python
import numpy as np

from undrift import Motion


class Commands(Motion):
    dim = 2  # speed and turn rate
    noise = (0.03, 0.02)  # per square root of hertz

    @staticmethod
    def f(x, u, dt):
        roll_rate, pitch_rate, _ = x.angular_velocity_b
        return x.driven(np.array([roll_rate, pitch_rate, u[1]]), np.array([u[0], 0, 0]), dt)


cart = Robot(GPS("/fix", at=(0.6, 0.0, 0.8)), FlatGround(), motion=Commands("/commands"))
```

The [tutorial about motion](../tutorials/3-motion.md) shows how it works. In its simulated drive the largest error during
20 seconds without GPS goes from 4.6 m down to 0.4 m. A robot has either an IMU or a motion, not both.

## GPS, pressure and delays

`GPS` takes local metres, or latitude, longitude and height if you give it a frame. `Pressure` takes
pascal and turns it into a depth.

```python
from undrift import LocalFrame, Pressure

vessel = Robot(
    IMU("/imu", at=(0, 0, 0)),
    GPS("/fix", at=(0, 0, 0.5), frame=LocalFrame(54.18, 7.88)),  # or LocalFrame(): first fix
    Pressure("/pressure", at=(0, 0, 0)),
)
```

Depth counts from z = 0, so with a GPS on board give the frame the height of the water as well:
`LocalFrame(lat, lon, height)`, in metres above the WGS84 ellipsoid. [More on that](coordinate_systems.md#world)

A `Message` carries the time of the measurement, not of its arrival. One that arrives late is
inserted where it belongs, up to `Robot(..., max_delay=1.0)` seconds back. In the simulated rover,
GPS that is half a second late costs almost nothing that way (0.24 m instead of 0.23 m RMS).
Dropping such fixes gives 1.13 m, using them as if they were new 0.81 m.

A message may bring its own covariance. It is used unless the sensor was given a `noise`.

## Heading

`Magnetometer` takes the magnetic field, `Compass` a finished heading. Both have errors that stay
the same for long, such as the field of the robot itself. Say how large they may be, and the filter
estimates them along the way. Without `bias` or `bias_deg` it takes the device as calibrated.

```python
from undrift import Compass, Magnetometer

vessel.add(Magnetometer("/mag", at=(0, 0, 1), field=(0.2e-6, 18e-6, -46e-6), bias=0.05))
vessel.add(Compass("/heading", bias_deg=3))
```

`field` is the field of the earth at this place: east, north, up. In the simulated AUV a magnetometer
brings the error just before surfacing from 2.20 m down to 0.30 m (24 dives, EKF).

## Faulty sensors

A reading that is far from what the filter expects (4.5 standard deviations) is left out. If the
sensor goes on like that for 5 seconds, either the sensor or the filter is wrong:

- The sensor is ignored if its readings do not fit each other, if it repeats the same value, or if
  another sensor contradicts it. It is used again once its readings fit.
- Otherwise the filter follows the sensor, for example after a wrong start. That takes a minute if
  the sensor jumped, or if it gives another position while IMU and wheels (or DVL) agree on the way.
  Reflected GPS signals can lead away by a hundred metres for that long.

`track.events` tells what happened, for example `/dvl is ignored, it repeats the same value`. The
ROS node logs it as a warning. `Robot(..., patience=5.0)` sets the time, `None` turns the check off.

## Errors that do not average out

Filters assume noise that is new in every reading. Real sensors also have errors that stay: a cheap
GPS is off by metres for minutes, and wheels have a wrong radius. A sensor can bring such an error
into the state, and then the filter estimates it. Only an IMU does that unasked, for its two biases:

```python
from undrift import GPS, IMU, NoSideSlip, Robot, Wheels

segway = Robot(
    IMU("/imu", at=(-0.1, 0.2, 0.7)),
    GPS("/fix", at=(0, 0.25, 0.5), noise=2.0, offset=5.0, offset_lasts=60),  # metres, seconds
    Wheels("/odom", at=(0, 0, 0), scale=0.1),  # up to about 10 percent
    NoSideSlip(at=(0, 0, 0)),
)
```

A DVL has a `tilt`, a `scale` and a `bias`. An IMU can also have a wrong scale, and a gyro that is turned
against the accelerometer: `IMU(..., gyro_scale=0.01, accel_scale=0.01, gyro_tilt=0.02)`. How the whole IMU
is mounted is taken as given, all else is measured against it. Your own sensor brings whatever you give it, see
[the tutorial](../tutorials/2-sensor.md#three-things-that-real-sensors-do). An error can only be found
if another sensor gives it away, for example GPS that of a DVL.

`print(track.diagnosis())` tells whether the assumptions hold, without a true position:

```
Topic                       Used  Left out   Error   Alike
/odom                      30897     11367    1.26    0.86
/fix                        4211        30    1.13    1.00
```

*Error* compares the errors with the stated uncertainty, 1 is ideal. *Alike* says how much each error
is like the one before, 0 is ideal. Here the errors of the GPS do not change from one reading to the
next, so it needs an `offset`.

## Which filter?

| `filter=` | Good for |
|---|---|
| `"ekf"` | almost everything, and the fastest. The default |
| `"ukf"` | a second opinion. It needs no derivatives and takes about three to four times as long |
| `"particles"` | a robot that does not know where it is or which way it looks |

A Kalman filter has one guess. That is not enough if the heading could be anything, or if a distance to
a beacon fits to a whole circle. `"particles"` follows up to 1000 guesses at once, and the measurements
decide which of them survive. Say how little is known at the start:

```py
start = Start(position, position_std=30, yaw_std_deg=100, velocity_std=2)
track = rover.run(messages, start, filter="particles")
```

![Particles after one, two and three beacons](particles.png)

Each particle is a small EKF. As soon as all of them agree, one is left, and from then on it
is as accurate and as fast as the EKF. If the filter gets lost on the way, particles appear again.
With 1000 of them an IMU step takes about 4 ms, and the program needs up to 0.5 GB of memory.
`Particles(n=1000, distance=5)` changes their number, and how far one EKF is trusted with sensors
like beacons. [Results](results.md#not-knowing-the-start)

## Smoothing a recording

`run` uses the measurements up to each moment, as a robot does while it drives. For a recording,
`smooth` also uses what came later. The description of the robot stays the same:

```py
track = segway.smooth(messages, start)
```

That helps most where a sensor was missing: the first GPS fix after a tunnel also tells where the
robot was inside. It suits maps, evaluations, or a reference for other estimates, not control.

- [A pig in a pipeline](../tutorials/8-pig.md) shows it from start to end, with GPS only at both ends.
- It works with EKF and UKF, with and without an IMU, and with several IMUs. The uncertainty is smoothed, too.
- It takes two to three times as long as `run` and needs about twice the memory.
- An error that lasts as long as the recording, such as a GPS that is off all the time, stays.
- The end matters: if the last GPS readings are wrong, nothing after them tells, and the error spreads
  backwards by some minutes.
- If the filter lost its way completely, what came later no longer fits the time before. Then it
  counts less there, and `track.events` says so.

In the simulated rover the error goes from 0.32 m to 0.12 m, and its largest value during 40 seconds without
GPS from 0.90 m to 0.14 m (24 drives, RMS). [Real drives](results.md#smoothing) gain less.

## The equations

`explain` shows the filter of a robot as formulas: the state, how it moves, and *h*, **H** and
**R** of each sensor. They are taken from the code that runs, not written by hand. Only the
equations of motion with an IMU and of `Coasting` are, and a test compares them with the code.

```python
vessel.explain()  # formulas in Jupyter
print(vessel.explain(start))  # plain text in a terminal
vessel.explain(start).save("vessel.tex")  # also .md, .html and .txt
```

For a DVL this gives, with its mounting position **r**_b and orientation **C**_bs:

```math
\begin{aligned}
h(\mathbf{x}) &= \mathbf{C}_{bs}^\top \left(\mathbf{C}_{wb}^\top \mathbf{v}_w + \left[\boldsymbol{\omega}_{m,b} - \mathbf{b}_\omega\right]_\times \mathbf{r}_b\right) \\
\mathbf{H}_{\mathbf{C}_{wb}} &= \mathbf{0} \\
\mathbf{H}_{\mathbf{v}_w} &= \mathbf{C}_{bs}^\top \mathbf{C}_{wb}^\top \\
\mathbf{H}_{\mathbf{b}_\omega} &= \mathbf{C}_{bs}^\top \left[\mathbf{r}_b\right]_\times
\end{aligned}
```

The zero is worth a look: turn the robot together with its velocity, and a DVL measures the same as
before. So it says nothing about the orientation. All equations of the
RexROV are in [docs/rexrov_equations.md](rexrov_equations.md).

The end of an index says in which axes a vector is given: w for the world, b for the robot, s for the
sensor. The code uses the same letters, for example `x.velocity_w()` and `x.velocity_b(at)`. The rotation from b
to w is **C**_wb, in code `x.C_wb`. It is called **C**, because **R** is the measurement noise.
This is where the matrices of a Kalman filter come from:

| Matrix | Comes from |
|---|---|
| **x**, **P_xx** at the start | `Start`, and `start` of each `Vector` that a sensor brings |
| **F**, **Q** | the IMU, or without one the formula `f` of the motion and its noise, and `drift` of each `Vector` |
| *h*, **H** | the formula `h` of each other sensor |
| **R** | the covariance in the message, or `noise` |

All symbols and terms are in the [glossary](glossary.md).

## How it works

Orientations are not vectors, so the state has its own plus and minus. The filters use only those
two and never see a sensor type, which is why they can be swapped. The idea is from
[Hertzberg et al.](https://arxiv.org/abs/1107.1119) The state error is defined in the world frame
and turns the velocity along with the orientation. Without that, the EKF became far too confident
in its yaw as soon as a DVL was added.

Several IMUs are turned into the same frame and averaged. The result is what one IMU at their
weighted centre would measure, because the lever-arm terms cancel there. So the state stays at 15
values, and the errors in it are those of the average, in the axes of the robot. The offset between
the IMUs is tracked all along, so when one fails, the bias of the others is already known.

Jacobians are derived block by block with the same plus and minus, not value by value. Terms that
cancel are gone before any number is computed, so a zero is exactly zero. The result is Python code
that takes about 0.03 ms per sensor.

The core of the state is orientation, velocity and position. All else is a `Vector` that somebody
brings: the IMU its two biases, and more if switched on, the motion the turn rate if there is no
IMU (so 12 values), and any other sensor what it needs, for example 3 values for the bias of a
magnetometer.

## Known limits

- Without an IMU, quick manoeuvres need a larger noise of the motion: `Robot(..., motion=Coasting(accel_noise=2.0))`. Fast
  vehicles such as drones need an IMU.
- The turn rate from the wheels is simulated without the scale error and slip of real wheels.
- A failing IMU is noticed only when it goes silent. Short spikes do little harm, but an IMU that
  keeps sending wrong values is not found.
- A sensor that is slightly wrong all the time, by less than a few standard deviations, is believed.
- After a gap in all IMUs the estimate goes on, but it cannot know what happened in between.
- With EKF and UKF the start yaw must be known to roughly 10 degrees. At 30 degrees the EKF gets
  overconfident. `"particles"` needs no start yaw.
- Particles find the right place almost always, not always. With beacons at the same height, for example, they
  cannot tell above from below, and no filter can.
- If both the start velocity and the scale of the wheels are unknown, the EKF is too sure of the speed.
- GPS that wanders off slowly, by less than 0.3 of the speed of the robot, is followed.
- The simulation in `undrift.sim` draws measurements from the same sensor models the filter
  uses, with faults only where stated. Mounting errors are not simulated yet.
- Late messages are inserted in time, but estimates that were already returned do not change. For
  recordings there is `smooth`.

## Working on undrift

```
uv sync
uv run pytest
uv run ruff check
```

What may come next: finding an IMU that sends wrong values, a real recording under water, and Rust for the parts
that profiling shows to be slow.
