# undrift

Describe a robot by its sensors and get a localization filter.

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

**Status: early prototype.** Tested in simulation and on [one real robot](#a-real-robot). For ROS 2
there is [undrift_ros](ros/undrift_ros/README.md). Two drafts of [papers](papers/README.md) explain the
idea and how well it works, with everything needed to repeat the experiments.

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

`Magnetometer` takes the magnetic field, `Compass` a finished heading. Both have errors that stay
the same for long, such as the field of the robot itself. The filter learns them along the way.

```python
from undrift import Compass, Magnetometer

vessel.add(Magnetometer("/mag", at=(0, 0, 1), field=(0.2e-6, 18e-6, -46e-6)))  # east, north, up
vessel.add(Compass("/heading"))
```

In the simulated AUV a magnetometer brings the error just before surfacing from 2.20 m down to
0.30 m (24 dives, EKF).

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
GPS is off by metres for minutes, and wheels have a wrong radius. The filter can learn such errors:

```python
from undrift import GPS, IMU, NoSideSlip, Robot, Wheels

segway = Robot(
    IMU("/imu", at=(-0.1, 0.2, 0.7)),
    GPS("/fix", at=(0, 0.25, 0.5), noise=2.0, offset=5.0, offset_lasts=60),  # metres, seconds
    Wheels("/odom", at=(0, 0, 0), scale=0.1),  # up to about 10 percent
    NoSideSlip(at=(0, 0, 0)),
)
```

`print(track.diagnosis())` tells whether the assumptions hold, without a true position:

```
Topic                       Used  Left out   Error   Alike
/odom                      30897     11367    1.26    0.86
/fix                        4211        30    1.13    1.00
```

*Error* compares the errors with the stated uncertainty, 1 is ideal. *Alike* says how much each error
is like the one before, 0 is ideal. Here the errors of the GPS do not change from one reading to the
next, so it needs an `offset`.

### Let undrift find the noise

The noise in a datasheet is that of a sensor at rest. On a moving robot it can be hundreds of times
larger, and guessing it is tedious. `tune` finds it from a recording, without a true position:

```py
tuning = segway.tune(messages, start)
print(tuning)
segway = tuning.robot
```

It withholds one sensor after the other for 30 seconds and looks for the settings with which the
filter predicts them best. Where nothing is learned yet, it also tries an `offset` for GPS and a
`scale` for wheels and DVL. The result is printed as arguments to copy. If two settings are equally
good, the larger noise wins, because too little of it does more harm.

A recording should last 10 to 20 minutes and look like normal use. The search takes
roughly a quarter of an hour on two processor cores. It does not find `offset_lasts`, mounting positions or biases.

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

![Particles after one, two and three beacons](docs/particles.png)

Each particle is a small EKF. As soon as all of them agree, one is left, and from then on it
is as accurate and as fast as the EKF. If the filter gets lost on the way, particles appear again.
With 1000 of them an IMU step takes about 4 ms, and the program needs up to 0.5 GB of memory.
`Particles(n=1000, distance=5)` changes their number, and how far one EKF is trusted with sensors
like beacons. [Results](#not-knowing-the-start)

### Your own filter

A filter says how the estimate changes with the motion, and what a sensor should measure. This is
a whole EKF:

```python
from undrift import Expected, Filter


class MyFilter(Filter):
    def predict(self, x, P, motion, Q):
        F = motion.jacobian(x)
        return motion(x), F @ P @ F.T + Q

    def expect(self, x, P, sensor):
        H = sensor.jacobian(x)
        return Expected(sensor(x), H @ P @ H.T, P @ H.T)
```

Use it with `rover.run(messages, start, filter=MyFilter())`. Everything else works as before: all sensors, late
messages, faulty sensors, tuning and smoothing. `x` is the state and `P` its covariance.
States have their own plus and minus: `x.plus(d)` and `x.minus(y)`.

For filters that work with samples, `x.plus(D)` with a matrix gives many states, one for each row. `motion` and
`sensor` take them all at once, also with [your own sensors](#your-own-sensor). The UKF in
[filters.py](src/undrift/filters.py) shows how.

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
GPS from 0.90 m to 0.14 m (24 drives, RMS). [Real drives](#smoothing) gain less.

## Your own sensor

Say what it should measure. The exact Jacobian is derived from your function.

```python
from undrift import sensor


@sensor(dim=1, noise=0.05)
def depth(x):
    return -x.position[2]


auv.add(depth("/my_depth"))
```

A sensor can have errors that the filter learns, with their size and random walk, or
`fading(size, seconds)` for errors that come and go. The function gets
them as arguments:

```python
@sensor(dim=1, noise=0.05, learns={"offset": (0.5, 0.0)})
def shifted_depth(x, offset):
    return -x.position[2] + offset[0]


auv.add(shifted_depth("/other_depth"))
```

The function is recorded once with symbols and then differentiated. That works with arithmetic,
`@`, indexing, `np.linalg.norm`, `np.cross`, `np.stack` and the usual functions such as `np.sin`.
Anything else, for example an `if` on the state, still works, with a numeric derivative.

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

$$
\begin{aligned}
h(\mathbf{x}) &= \mathbf{M}^\top \left(\mathbf{C}^\top \mathbf{v} + \left[\boldsymbol{\omega}_m - \mathbf{b}_\omega\right]_\times \mathbf{r}\right) \\
\mathbf{H}_{\mathbf{C}} &= \mathbf{0} \\
\mathbf{H}_{\mathbf{v}} &= \mathbf{M}^\top \mathbf{C}^\top \\
\mathbf{H}_{\mathbf{b}_\omega} &= \mathbf{M}^\top \left[\mathbf{r}\right]_\times
\end{aligned}
$$

The zero is worth a look: turn the robot together with its velocity, and a DVL measures the same as
before. So it says nothing about the orientation. All equations of the
RexROV are in [docs/rexrov_equations.md](docs/rexrov_equations.md).

The rotation is called **C**, because **R** is the measurement noise. In code it is `x.rotation`.
This is where the matrices of a Kalman filter come from:

| Matrix | Comes from |
|---|---|
| **x**, **P** at the start | `Start`, and the sizes in `learns` |
| **F**, **Q** | the IMU, or `Coasting` without one, and the random walks in `learns` |
| *h*, **H** | the function of each other sensor |
| **R** | the covariance in the message, or `noise` |

All symbols and terms are in the [glossary](docs/glossary.md).

## Conventions

- Metres, seconds, radians. Names of angles in degrees end in `_deg`.
- World: x east, y north, z up. Robot: x forward, y left, z up.
- `at` and `rpy_deg` are relative to `base_link`, and so are the results. A sensor without `at` is an error, not a zero.

## Results

Mean of 8 simulated drives each, with one IMU. Consistency compares the real error with the uncertainty the
filter states: 1 is ideal, above 1 means too confident.

| Robot | Filter | Position error (RMS) | Consistency | Time per IMU step |
|---|---|---|---|---|
| Rover | EKF | 0.26 m | 0.79 | 0.14 ms |
| Rover | UKF | 0.26 m | 0.80 | 0.5 ms |
| AUV | EKF | 0.66 m | 1.12 | 0.15 ms |
| AUV | UKF | 0.68 m | 1.15 | 0.5 ms |

The error is 3D and leaves out the first 20 seconds. The simulated GPS alone is off by 1.2 m. At
200 IMU readings per second, 5 ms per step is the limit. Times are from a 2.1 GHz server CPU.
Eight drives compare the filters on the same data, but the AUV error itself varies a lot from dive
to dive: over 48 dives the EKF averages 0.57 m.

| Rover, 40 s without GPS | AUV, GPS only at the surface |
|---|---|
| ![Rover](docs/rover_ekf.png) | ![AUV](docs/auv_ekf.png) |

Reproduce with `uv run examples/rover.py`, `uv run examples/auv.py` and
`uv run examples/compare.py 8`.

### A real robot

The [NCLT dataset](https://robots.engin.umich.edu/nclt) of the University of Michigan: a Segway with
an IMU, wheels and a cheap GPS, 31 km on seven days, outdoors and through buildings. The reference
comes from laser scans and RTK GPS, which the filter does not get. Horizontal errors, RMS:

| Day | Length | GPS alone | Defaults | Consistency | undrift | Consistency | undrift, whole drive |
|---|---|---|---|---|---|---|---|
| 2013-01-10 | 1.1 km | 6.0 m | 6.3 m | 266.9 | 4.0 m | 0.5 | 4.0 m |
| 2012-01-08 | 6.5 km | 9.5 m | 10.0 m | 336.5 | 4.7 m | 1.0 | 4.8 m |
| 2012-06-15 | 4.1 km | 4.9 m | 5.2 m | 121.4 | 3.9 m | 0.8 | 5.0 m |
| 2012-11-17 | 5.8 km | 13.8 m | 6.6 m | 186.8 | 3.9 m | 0.9 | 4.2 m |
| 2012-04-29 | 3.2 km | 4.7 m | 5.7 m | 168.5 | 3.9 m | 0.6 | 3.9 m |
| 2012-09-28 | 5.6 km | 7.4 m | 6.2 m | 198.8 | 3.4 m | 0.5 | 3.7 m |
| 2013-04-05 | 4.5 km | 23.6 m | 15.8 m | 1787.3 | 9.6 m | 2.3 | 10.9 m |

*Defaults* leaves all settings but the GPS noise (3 m) as they are, *undrift* lets the filter learn
the errors as above, with the same settings on all days. Both are compared with the GPS at the times when it has a fix, the last column
is for the whole drive. *Consistency* is 1 if the filter states its uncertainty correctly.

undrift was developed with the first four days. **The last three were used only after that.** On the
last day the GPS wanders off slowly for minutes, and the filter follows it.

![NCLT](docs/nclt.png)

Reproduce with `uv run examples/nclt/nclt.py`, which downloads about 100 MB per day.

**The same without tuning by hand.** `segway.tune` started from the defaults and got the 17 minutes
of 2013-01-10, without the reference. It found `accel_noise=0.85` instead of 0.0015, a GPS with
`noise=0.6, offset=3` and the scale of the wheels. With these settings on the other days:

| Day | GPS alone | Defaults | Consistency | Tuned | Consistency | By hand |
|---|---|---|---|---|---|---|
| 2012-01-08 | 9.5 m | 10.0 m | 336.5 | 5.6 m | 3.0 | 4.7 m |
| 2012-04-29 | 4.7 m | 5.7 m | 168.5 | 4.2 m | 1.7 | 3.9 m |
| 2012-06-15 | 4.9 m | 5.2 m | 121.4 | 3.7 m | 1.6 | 3.9 m |
| 2012-09-28 | 7.4 m | 6.2 m | 198.8 | 4.5 m | 1.9 | 3.4 m |
| 2012-11-17 | 13.8 m | 6.6 m | 186.8 | 4.2 m | 2.2 | 3.9 m |
| 2013-04-05 | 23.6 m | 15.8 m | 1787.3 | 9.7 m | 4.7 | 9.6 m |
| 2012-08-04 | 10.6 m | 8.8 m | 730.6 | 4.6 m | 1.9 | 5.1 m |
| 2013-02-23 | 13.9 m | 14.6 m | 947.6 | 9.6 m | 6.7 | 9.3 m |

`tune` itself was developed with the first six of these days, the last two were new. The tuned filter
is still somewhat too sure of itself. Reproduce with `uv run examples/nclt/tune.py`.

### Smoothing

The same drives and settings by hand as above, plus two more days. Horizontal error for the whole drive, RMS:

| Day | Filter | Consistency | Smoothed | Consistency |
|---|---|---|---|---|
| 2012-01-08 | 4.8 m | 1.0 | 3.5 m | 1.3 |
| 2012-04-29 | 3.9 m | 0.7 | 2.7 m | 0.7 |
| 2012-06-15 | 5.0 m | 0.8 | 4.1 m | 0.9 |
| 2012-08-04 | 8.3 m | 1.9 | 10.0 m | 4.4 |
| 2012-09-28 | 3.7 m | 0.5 | 2.5 m | 0.6 |
| 2012-11-17 | 4.2 m | 0.9 | 3.0 m | 1.1 |
| 2013-01-10 | 4.0 m | 0.5 | 3.1 m | 0.7 |
| 2013-02-23 | 8.9 m | 2.6 | 8.1 m | 4.2 |
| 2013-04-05 | 10.9 m | 2.3 | 8.8 m | 2.8 |

Eight drives get better. The one of 2012-08-04 gets worse: it ends with GPS readings that are 70 m off, and nothing
after them could correct that. In its first 68 of 80 minutes the smoother is better, too (3.1 m instead of 3.9 m).

![Error of a real drive](docs/smooth.png)

Reproduce with `uv run examples/nclt/smooth.py table`, without `table` for the figure.

### RexROV in Gazebo

A dive in POSIM, a simulator that shares no code with undrift: 153 m, 174 seconds of it without
GPS, with a start heading that is 10 degrees off. The EKF is off by 0.12 m RMS, and by 1.23 m
without the magnetometer. See [examples/rexrov](examples/rexrov/README.md).

![RexROV](docs/rexrov_ekf.png)

On the same dive the EKF of robot_localization, with its best noise setting, comes to:

| Error (RMS) | robot_localization | undrift |
|---|---|---|
| Magnetometer, sensors as they are | 1.56 m | 0.12 m |
| Magnetometer, gyro and compass calibrated beforehand | 0.41 m | 0.12 m |
| No magnetometer, gyro calibrated beforehand | 1.22 m | 1.23 m |

undrift got the sensors as they are in all three. It learns their errors itself, which makes the
difference. [How the comparison was made](examples/rexrov/robot_localization/README.md), and how fair
it is.

### Not knowing the start

A simulated rover, 24 drives that were not used during development. Heading unknown means that any
is possible, all unknown means in addition that the position is off by 30 m. *Found* means less than
1 m of error after 40 seconds.

| Start and sensors | Filter | Found | Median error | Median consistency |
|---|---|---|---|---|
| Known, GPS | all three | 24 of 24 | 0.20 m | 0.7 |
| Heading unknown, GPS | EKF | 16 of 24 | 0.26 m | 2.1 |
| Heading unknown, GPS | UKF | 12 of 24 | 15.71 m | 77.5 |
| Heading unknown, GPS | Particles | 24 of 24 | 0.21 m | 0.8 |
| Known, 3 beacons | all three | 24 of 24 | 0.10 m | 0.7 |
| All unknown, 3 beacons | EKF | 14 of 24 | 0.25 m | 137.6 |
| All unknown, 3 beacons | UKF | 17 of 24 | 0.18 m | 8.7 |
| All unknown, 3 beacons | Particles | 23 of 24 | 0.10 m | 0.8 |

The real Segway, first five minutes of 2013-01-10, with 12 random headings at the start: the particles find
the right one every time within 20 seconds. The horizontal error is 4.5 to 4.6 m after two minutes, with
the true heading it is 4.3 m. The EKF gets there in 9 cases (4.5 to 5.7 m). If the start is
the wrong way round, by more than 160 degrees, its error is 14 to 21 m.

Reproduce with `uv run examples/lost.py` and `uv run examples/nclt/heading.py`.

### Several IMUs

Add as many as you like, at different rates. The AUV dives for 3.5 minutes without GPS, and in the
last row one IMU fails halfway. Mean of 24 simulated dives, EKF.

| IMUs | Position error just before surfacing (RMS) | Consistency |
|---|---|---|
| One | 2.20 m | 1.10 |
| Two | 1.43 m | 1.06 |
| Two, one fails | 1.48 m | 1.04 |

Reproduce with `uv run examples/several_imus.py 24`.

### Without an IMU

The rover again, with 40 seconds without GPS. Mean of 24 simulated drives, EKF.

| Rover | Error with GPS (RMS) | Error after 40 s without GPS | Consistency |
|---|---|---|---|
| IMU | 0.23 m | 0.90 m | 0.80 |
| No IMU, wheels give the turn rate | 0.31 m | 1.66 m | 0.65 |
| No IMU, wheels give only the speed | 0.82 m | 65.5 m | 1.96 |

In the last row nothing measures turns once GPS is gone, so the position is lost and so is an honest
uncertainty. Reproduce with `uv run examples/no_imu.py 24`.

### Faulty sensors

Mean of 4 simulated drives, EKF. Before is the same filter without the check.

| Robot | Fault | Error before (RMS) | Error now (RMS) |
|---|---|---|---|
| Rover | none | 0.20 m | 0.20 m |
| Rover | GPS: 10 % outliers of 20 m | 1.69 m | 0.20 m |
| Rover | GPS: 15 m off for 20 s | 4.61 m | 0.20 m |
| Rover | GPS: stuck for 30 s | 6.35 m | 0.26 m |
| Rover | Wheels: 5 % outliers of 3 m/s | 3.69 m | 0.20 m |
| Rover | Wheels: slip 50 % for 5 s | 1.77 m | 0.20 m |
| Rover | Wheels: say 0 for 30 s | 10.81 m | 0.23 m |
| Rover | Wheels: stuck for 30 s | 7.45 m | 1.14 m |
| Rover | IMU: spikes every 10 s | 0.99 m | 0.25 m |
| AUV | none | 0.88 m | 0.88 m |
| AUV | GPS: 10 % outliers of 20 m | 2.79 m | 0.81 m |
| AUV | DVL: 5 % outliers of 3 m/s | 24.78 m | 0.88 m |
| AUV | DVL: says 0 for 10 s | 5.46 m | 0.91 m |
| AUV | DVL: noise for 20 s | 11.44 m | 0.95 m |
| AUV | DVL: stuck for 30 s | 4.46 m | 4.63 m |
| AUV | Depth: 5 % outliers of 5 m | 1.13 m | 0.88 m |
| AUV | IMU: spikes every 10 s | 9.73 m | 2.08 m |

A DVL that is stuck at a likely speed goes unnoticed under water, because nothing contradicts it.
Reproduce with `uv run examples/faults.py 4`.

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

Without an IMU the state has 12 values: the turn rate takes the place of the biases. Errors that
sensors learn are added to that, for example 3 values for a magnetometer.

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
- If both the start velocity and the scale of the wheels are unknown, the EKF is too sure of the speed.
- GPS that wanders off slowly, by less than 0.3 of the speed of the robot, is followed.
- The simulation in `undrift.sim` draws measurements from the same sensor models the filter
  uses, with faults only where stated. Mounting errors are not simulated yet.
- Late messages are inserted in time, but estimates that were already returned do not change. For
  recordings there is `smooth`.

## Next

Finding an IMU that sends wrong values, a real recording under water, and Rust for the parts that profiling
shows to be slow.

## Development

```
uv sync
uv run pytest
uv run ruff check
```
