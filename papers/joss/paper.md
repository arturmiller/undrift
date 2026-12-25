---
title: 'undrift: Localization for robots with arbitrary sensors, described in a few lines of Python'
tags:
  - Python
  - robotics
  - localization
  - sensor fusion
  - Kalman filter
  - ROS
authors:
  - name: Artur Miller
    affiliation: 1
affiliations:
  - index: 1
    name: Affiliation to be added
date: 25 December 2026
bibliography: paper.bib
---

# Summary

A mobile robot has to know where it is. No single sensor tells it reliably: GPS is off by metres and
does not work indoors or under water, and wheels slip. Robots therefore combine several sensors with a
Kalman filter, which predicts the motion, compares it with each measurement, and weighs both by their
uncertainty.

`undrift` builds such a filter from a description of the robot. The user lists the sensors and where
they are mounted:

```python
from undrift import GPS, IMU, NoSideSlip, Robot, Wheels

rover = Robot(
    IMU("/imu", at=(0.4, 0.0, 0.3)),
    GPS("/fix", at=(0.6, 0.0, 0.8)),
    Wheels("/odom", at=(0, 0, 0)),
    NoSideSlip(at=(0, 0, 0)),
)
```

This is the complete description. `rover.run(messages, start)` returns position, orientation and
velocity in three dimensions with their uncertainty. The same few lines describe a cart without an
inertial measurement unit (IMU), or an underwater vehicle with two IMUs, a Doppler velocity log and a
pressure sensor. The only dependency is NumPy [@harris2020], and a small package connects
`undrift` to ROS 2 [@macenski2022].

# Statement of need

`undrift` is for researchers, students and engineers who need the position of their robot but do not
work on filters themselves. Three things usually stand in their way:

- **The sensor is not foreseen.** Research robots carry unusual sensors: acoustic beacons, optical flow, a
  winch that measures cable length. A filter needs an equation for each, and an extended Kalman filter also its derivative.
- **The noise is unknown.** A filter must be told how noisy each sensor is. Data sheets describe
  a sensor at rest, and finding better values by trial and error is tedious.
- **It is unclear whether the result can be trusted.** A filter with wrong assumptions still gives an answer,
  often with a small stated uncertainty.

`undrift` aims to make each of them a matter of a few lines. A new sensor is a function that says what
it should measure. Here, a rover measures its distance to a beacon:

```python
import numpy as np
from undrift import sensor

BEACON = np.array([20.0, 5.0, 1.0])  # known position in metres


@sensor(dim=1, noise=0.1)
def distance(x):
    return np.linalg.norm(x.position - BEACON)


rover.add(distance("/beacon"))
```

In simulation, the rover is off by 0.90 m after 40 seconds without GPS, and by 0.16 m with these
lines (\autoref{fig:example}). The simulated sensors behave as the filter assumes, real ones will do worse.

![Position error without and with the sensor defined in the text, root mean square over 24 simulated drives.\label{fig:example}](example.png){ width=95% }

# State of the field

**Ready-made filters.** `robot_localization` [@moore2016] is the established choice in ROS. It is mature,
fast, and accepts any number of sources in four message types. Its state of 15 values holds
the motion of the robot but no errors of the sensors, so these have to be calibrated beforehand. FusionCore
[@kharwar2026] estimates the biases of the IMU and of the wheels for a given set of sensors. `ekf_cal` [@hartzer2025]
calibrates IMUs, GPS and cameras while it localizes. All three are written in C++, and
a kind of measurement they do not foresee, such as the distance above, requires changes to their code.

**Toolkits.** `navlie` [@cossette2023] and UKF-M [@brossard2020] provide filters on manifolds in Python, `rednose`
[@rednose] and SymForce [@martiros2022] derive Jacobians symbolically, and `fuse` [@fuse] and
GTSAM [@dellaert2017] optimize over many past states. They are more general than `undrift`. The user in turn
chooses the state, the model of the motion and the noise, and in GTSAM's Python interface also writes the
Jacobians of new factors.

`undrift` sits in between: ready to use like the first group, open for new sensors like the second. We did not find a
package that offers both. Contributing it to an existing one was not practical, because the central idea, that a sensor
brings its own errors into the state, conflicts with a state that is fixed when the program is compiled. In the
toolkits, on the other hand, it would be a further layer on top. Those who need cameras, mapping, or the
last bit of speed are better served by the packages above.

# Software design

**Users state what they know.** They know which sensors the robot has and where they are. They do not know
process noise matrices, so `undrift` does not ask for them. What cannot be guessed safely is
required: a sensor without a mounting position is an error, not a zero.

**One description, many uses.** The function of a sensor is called once with symbols. From this
recording, `undrift` derives the exact Jacobian and generates code for it. It also prints the equations with `rover.explain()`,
so that users can check what the filter does, or copy it into a thesis. For the beacon this gives

$$
\mathbf{d} = \mathbf{p} - \begin{bmatrix}20\\5\\1\end{bmatrix},\qquad
h(\mathbf{x}) = \lVert\mathbf{d}\rVert,\qquad
\mathbf{H}_{\mathbf{p}} = \frac{\mathbf{d}^\top}{\lVert\mathbf{d}\rVert}.
$$

Functions that cannot be recorded, for example with an `if` on the state, still work with a numeric derivative.

**The filter does not know the sensors.** Orientations are not vectors. Following @hertzberg2013, the state
brings its own addition and subtraction, and filters use only these two. An extended and an unscented Kalman
filter and a particle filter are included and exchanged with one argument. The latter helps robots that start without knowing
where they are or which way they look: every particle is an extended Kalman filter, and they merge into one once they
agree. A filter of one's own needs two short methods, a whole extended Kalman filter takes seven lines.

**Sensors bring their errors.** A GPS may have an offset that lasts for a minute, wheels a wrong radius, a compass a
disturbance from the robot itself. A sensor declares such errors, and the filter estimates them along with
the position.

**Recordings know more.** `rover.smooth(messages, start)` needs no further input and also uses, for each moment, the
measurements that came later (a Rauch-Tung-Striebel smoother). On the nine real drives described below, it
reduces the mean error from 6.0 m to 5.1 m. Eight drives get better. One gets worse, because it ends with wrong GPS readings.

**The library helps with the noise and with doubt.** `rover.tune(recording, start)` withholds one sensor after the
other for 30 seconds and searches for the settings that predict it best, without a known true position. `track.diagnosis()`
compares the errors of each sensor with the assumptions, and `track.events` tells which sensor was ignored
and why.

**The price is speed and generality.** Pure Python is easy to install, read and change. One IMU reading takes about 0.14 ms
on a 2.1 GHz server processor with the extended filter and 0.5 ms with the unscented one. This suffices for
200 readings per second but not for small computers with many sensors. There is one kind of state, a rigid body with
sensor errors.

# Research impact statement

`undrift` is new, and we know of no use by others yet. The evidence so far comes from its own development and is
public with the code. A case study used it to compare criteria for tuning a filter without a
reference [@miller2026], on nine drives and 42 km of the NCLT dataset, recorded with a Segway [@carlevaris2016]. Settings found
automatically on a 17-minute drive reduced the mean horizontal error on the eight others from 9.1 m with defaults
to 5.8 m, close to the 5.5 m of settings made by hand with the reference. The text, scripts and results are in the
repository. For a dive of an underwater vehicle in the Gazebo simulator, the repository contains a comparison with `robot_localization` and a
discussion of how fair it is.

Tests run on every change for two versions of Python and two of ROS 2. They include a part of a
real drive, and they execute the code printed in this paper. That the library is simple to use is our design goal and our
own judgement. It has not been tested with users, and experience on a real underwater vehicle is missing.

# AI usage disclosure

The software, its documentation, the experiments and this text were written largely by the generative AI model Claude
(Anthropic; Claude Opus 5.6 for this text) in dialogue with the author. The author set the goals, asked for the
simple description of robots and sensors, and made the main design decisions. The code is checked by automated tests, by simulations and on real
recordings. The numbers in this paper come from scripts in the repository. The author has not yet
reviewed all code and text line by line. This review has to be completed, and this section updated, before a submission.

# Acknowledgements

We thank the University of Michigan for the NCLT dataset.

# References
