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

[Sensors](../tutorials/2-sensor.md) and [filters](../tutorials/3-filter.md) have a tutorial each: what there is, and how to
make your own.

## Conventions

- Metres, seconds, radians. Names of angles in degrees end in `_deg`.
- World: x east, y north, z up. Robot: x forward, y left, z up.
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

A `Message` carries the time of the measurement, not of its arrival. One that arrives late is
inserted where it belongs, up to `Robot(..., max_delay=1.0)` seconds back. In the simulated rover,
GPS that is half a second late costs almost nothing that way (0.24 m instead of 0.23 m RMS).
Dropping such fixes gives 1.13 m, using them as if they were new 0.81 m.

A message may bring its own covariance. It is used unless the sensor was given a `noise`.

## Heading

`Magnetometer` takes the magnetic field, `Compass` a finished heading. Calibrate both before: undrift
does not know the field of the robot itself.

```python
from undrift import Compass, Magnetometer

vessel.add(Magnetometer("/mag", at=(0, 0, 1), field=(0.2e-6, 18e-6, -46e-6)))  # east, north, up
vessel.add(Compass("/heading"))
```

In the simulated AUV a magnetometer brings the error just before surfacing from 2.20 m down to
0.27 m (24 dives, EKF). There it is calibrated.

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

Filters assume noise that is new in every reading. Real sensors also have errors that stay: wheels have a wrong
radius, a robot has a magnetic field of its own, and a cheap GPS is off by metres for minutes. undrift estimates only the
biases of the IMU. For everything else there are two ways:

- **Calibrate** what is constant, and correct the messages. For the wheels, drive a known distance once.
- **Raise the noise** for the rest. If an error of 5 m stays for 60 seconds and there is one reading per second, all of
  them together tell no more than readings with a noise of $`5 \cdot \sqrt{2 \cdot 60 / 1} \approx 55`$ m.

```python
from undrift import GPS, IMU, NoSideSlip, Robot, Wheels

segway = Robot(
    IMU("/imu", at=(-0.1, 0.2, 0.7)),
    GPS("/fix", at=(0, 0.25, 0.5), noise=(50, 50, 100)),  # off by 5 m, but for a minute
    Wheels("/odom", at=(0, 0, 0)),  # speed in the messages divided by 1.066
    NoSideSlip(at=(0, 0, 0)),
)
```

That looks like a lot, but IMU and wheels carry the robot from one second to the next, and the GPS only has to keep
them from drifting. On eight of nine [real drives](results.md#a-real-robot) it
brings the consistency from several hundred down to 1 to 3, where 1 is ideal.

`print(track.diagnosis())` tells whether the assumptions hold, without a true position:

```
Topic                       Used  Left out   Error   Alike
/odom                      31501     10609    1.22    0.86
/fix                        4199        30    1.14    1.00
```

*Error* compares the errors with the stated uncertainty, 1 is ideal. *Alike* says how much each error
is like the one before, 0 is ideal. These numbers are from the same drive with
the default noise: a quarter of the wheel readings is left out, and the errors of the GPS do not change from one
reading to the next. With the settings above nothing is left out. The errors of the GPS are still alike, but so small
compared with the noise that they do no harm.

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
equations of motion are, and a test compares them with the code.

```python
vessel.explain()  # formulas in Jupyter
print(vessel.explain(start))  # plain text in a terminal
vessel.explain(start).save("vessel.tex")  # also .md, .html and .txt
```

For a DVL this gives, with its mounting position **r** and orientation **M**:

```math
\begin{aligned}
h(\mathbf{x}) &= \mathbf{M}^\top \left(\mathbf{C}^\top \mathbf{v} + \left[\boldsymbol{\omega}_m - \mathbf{b}_\omega\right]_\times \mathbf{r}\right) \\
\mathbf{H}_{\mathbf{C}} &= \mathbf{0} \\
\mathbf{H}_{\mathbf{v}} &= \mathbf{M}^\top \mathbf{C}^\top \\
\mathbf{H}_{\mathbf{b}_\omega} &= \mathbf{M}^\top \left[\mathbf{r}\right]_\times
\end{aligned}
```

The zero is worth a look: turn the robot together with its velocity, and a DVL measures the same as
before. So it says nothing about the orientation. All equations of the
RexROV are in [docs/rexrov_equations.md](rexrov_equations.md).

The rotation is called **C**, because **R** is the measurement noise. In code it is `x.rotation`.
This is where the matrices of a Kalman filter come from:

| Matrix | Comes from |
|---|---|
| **x**, **P** at the start | `Start`, and the sizes of the biases of the `IMU` |
| **F**, **Q** | the IMU, or `Coasting` without one |
| *h*, **H** | the function of each other sensor |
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
values. The offset between the IMUs is tracked all along, so when one fails, the bias of the
others is already known.

Jacobians are derived block by block with the same plus and minus, not value by value. Terms that
cancel are gone before any number is computed, so a zero is exactly zero. The result is Python code
that takes about 0.03 ms per sensor.

Without an IMU the state has 12 values: the turn rate takes the place of the biases.

## Known limits

- Without an IMU, quick manoeuvres need a larger `Coasting` noise. Fast vehicles such as drones need an IMU.
- The turn rate from the wheels is simulated without the scale error and slip of real wheels.
- A failing IMU is noticed only when it goes silent. Short spikes do little harm, but an IMU that
  keeps sending wrong values is not found.
- A sensor that is slightly wrong all the time, by less than a few standard deviations, is believed.
- After a gap in all IMUs the estimate goes on, but it cannot know what happened in between.
- With EKF and UKF the start yaw must be known to roughly 10 degrees. At 30 degrees the EKF gets
  overconfident. `"particles"` needs no start yaw.
- Particles find the right place almost always, not always. With beacons at the same height, for example, they
  cannot tell above from below, and no filter can.
- With an unknown heading, particles often get lost if a GPS reading is the very first message, before the IMU
  has measured any motion. If GPS and wheels start at the same time, list the wheels first in `Robot`.
- Only the biases of the IMU are estimated. Other lasting errors, such as those of GPS, a wrong wheel radius or the field
  of the robot, make the filter [too sure of itself](#errors-that-do-not-average-out).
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
