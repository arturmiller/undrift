# 4. Filters

Textbooks need many pages to bring orientations into a Kalman filter. In undrift the filters look like the ones on the
first page, for plain vectors, because $`\boxplus`$ and $`\boxminus`$ do the rest. This tutorial shows the code of all
three filters that undrift has, with the formulas behind it. At the end you [change one](#make-your-own).

The [tutorial about sensors](2-sensor.md#box-plus-and-box-minus) explains $`\boxplus`$ and $`\boxminus`$. The code in the
first part is copied from [src/undrift/filters](../src/undrift/filters), without its docstrings. `...` marks
what is left out. As there, each function says what goes in and what comes out, with
the [same names](2-sensor.md) for the shapes: $`N`$ is the number of values in a small change of the state, $`M`$ that of a
measurement, and $`K`$ how many states there are at once. So `P_xx: ArrayNxN` is a matrix with $`N`$ rows and columns.

## The underlying dynamic system model

Every filter assumes a story of how the measurements came about. In the textbook it has two lines, one for how the
state moves and one for what the sensors see:

```math
\begin{aligned}
\mathbf{x}_k &= \mathbf{F} \, \mathbf{x}_{k-1} + \mathbf{B} \, \mathbf{u}_k + \mathbf{w}_k \\
\mathbf{z}_k &= \mathbf{H} \, \mathbf{x}_k + \mathbf{n}_k
\end{aligned}
```

A robot that turns does not fit into matrices, so undrift has functions in their place. And the state has an orientation,
so the noise is added to it with $`\boxplus`$:

```math
\begin{aligned}
\mathbf{x}_k &= f\left(\mathbf{x}_{k-1}, \mathbf{u}_k\right) \boxplus \mathbf{w}_k & \mathbf{w}_k &\sim N\left(\mathbf{0}, \mathbf{Q}_k\right) \\
\mathbf{z}_k &= h\left(\mathbf{x}_k\right) + \mathbf{n}_k & \mathbf{n}_k &\sim N\left(\mathbf{0}, \mathbf{R}_k\right)
\end{aligned}
```

```mermaid
flowchart LR
    x0(["x₀"]) -- f --> x1(["x₁"]) -- f --> x2(["x₂"]) -- f --> x3(["..."])
    u1["u₁"] --> x1
    u2["u₂"] --> x2
    x1 -- h --> z1["z₁"]
    x2 -- h --> z2["z₂"]
```

The round ones are the true states, which nobody ever sees. The square ones are known: $`\mathbf{u}`$ and
$`\mathbf{z}`$ are all that the filter gets, and from them it works its way back to $`\mathbf{x}`$.

| Symbol | What it is | Where it comes from in undrift |
|---|---|---|
| $`\mathbf{x}_k`$ | the true state after step $`k`$, with the errors $`\mathbf{b}`$ in it | orientation, velocity and position, and each `Vector` that is switched on |
| $`\mathbf{u}_k`$ | the input: what is known about the motion | the reading of the [IMU](2-sensor.md#imu), or the input of [your own motion](3-motion.md#make-your-own) |
| $`f`$ | the motion | [`StrapdownMotion`](3-motion.md#with-an-imu) with an IMU, otherwise [`Coasting`](3-motion.md#coasting) or your own |
| $`\mathbf{w}_k`$, $`\mathbf{Q}_k`$ | what $`f`$ does not know | the noise of the IMU or of the [motion](3-motion.md#what-the-formula-does-not-know), and `drift` of each `Vector` |
| $`\mathbf{z}_k`$ | the measurement | a message of any other sensor |
| $`h`$ | what the sensor should measure | `h` in the class of the sensor |
| $`\mathbf{n}_k`$, $`\mathbf{R}_k`$ | what $`h`$ does not know | `noise` of the sensor, or the covariance in the message |

Three things are worth a second look:

- **The IMU is an input, not a measurement.** It is a sensor, but it stands in the first line, as $`\mathbf{u}`$. So it needs
  no $`h`$, and its noise is part of $`\mathbf{Q}`$ and not of $`\mathbf{R}`$. Without an IMU,
  $`\mathbf{u}`$ can be what the motors are told. If nothing is known, there is no $`\mathbf{u}`$: then $`f`$ lets the robot carry
  on with the same speed and turn rate, and $`\mathbf{Q}`$ says how well that holds. The [tutorial about motion](3-motion.md)
  has all of this.
- **Noise has no memory.** The model says that each $`\mathbf{w}_k`$ and each $`\mathbf{n}_k`$ is drawn anew and has nothing to
  do with the one before. A bias is not like that: it is still there in the next reading. So it must not be in
  $`\mathbf{n}`$. It belongs in the state, as a part of $`\mathbf{b}`$ with a very simple motion of its own:
  $`\mathbf{b}_k = \mathbf{b}_{k-1} + \mathbf{w}_{b,k}`$. That is what a `Vector` with a `drift` is.
- **Each sensor has its own second line.** They do not have to measure at the same time or equally often. Between
  two measurements only the first line is at work, and the uncertainty grows.

So the filter needs to know very little about a robot: $`f`$ and $`\mathbf{Q}`$, and an $`h`$ and an $`\mathbf{R}`$ for each
sensor.

## What a filter does

It keeps two things: the state $`\mathbf{x}`$, its best guess, and the covariance $`\mathbf{P}_{xx}`$, how wrong the guess may
be. Then it repeats two steps:

1. **Predict:** the robot has moved. Where is it now? The uncertainty grows.
2. **Correct:** a sensor has measured something. Compare it with what you expected. The uncertainty shrinks.

There is only one place where it matters that the state is not a vector: wherever one is added or subtracted. So take
the filter from the textbook and replace these signs:

| | Textbook | undrift | Code |
|---|---|---|---|
| Change a state | $`\mathbf{x} + \boldsymbol{\delta}`$ | $`\mathbf{x} \boxplus \boldsymbol{\delta}`$ | `x.plus(d)` |
| Compare two states | $`\mathbf{x}_2 - \mathbf{x}_1`$ | $`\mathbf{x}_2 \boxminus \mathbf{x}_1`$ | `x2.minus(x1)` |

This is what the two operators are for. Without them, every filter would have to know for every robot which values of
the state belong to an orientation, and how to change those. With them, the state takes care of that, and the filter just
calls `plus` and `minus`:

![Left: three filters and three robots, each filter connected with each robot, nine versions to write. Right: the same filters and robots, all connected only with box plus and box minus in the middle](../docs/boxplus.png)

So each filter is written only once. A new robot needs no change in any filter, however many values its sensors add to the
state. A new filter works with every robot right away. And because undrift has only one kind of state,
$`\boxplus`$ and $`\boxminus`$ are [written only once](2-sensor.md#box-plus-and-box-minus) as well.

The table also says what $`\mathbf{P}_{xx}`$ is: the covariance of the small vector
$`\mathbf{x}_{\mathrm{true}} \boxminus \mathbf{x}`$. It has three rows for the orientation, not nine for a matrix or
four for a quaternion.

Of the [model](#the-underlying-dynamic-system-model) a filter gets the two functions, and never learns which robot or
sensor is behind them. The input $`\mathbf{u}`$ is already in `motion`, so only $`\mathbf{x}`$ is left as an argument:

| In the code | Formula | What it is |
|---|---|---|
| `motion(x)` | $`f(\mathbf{x})`$ | the state after the motion |
| `sensor(x)` | $`h(\mathbf{x})`$ | what the sensor should measure |
| `motion.jacobian(x)`, `sensor.jacobian(x)` | $`\mathbf{F}`$, $`\mathbf{H}`$ | their derivatives |
| `Q`, `R` | $`\mathbf{Q}`$, $`\mathbf{R}`$ | the noise of the motion and of the sensor |

## The correction

All filters share it, so it comes first:

```py
# filters/base.py
class Filter:
    ...
    def correct(
        self, x: State, P_xx: ArrayNxN, expected: Expected, z: ArrayM, R: ArrayMxM
    ) -> tuple[State, ArrayNxN]:
        S = expected.P_zz + R
        K = flip(np.linalg.solve(S, flip(expected.P_xz)))
        P_xx_new = P_xx - K @ S @ flip(K)
        return x.plus(times(K, z - expected.z)), 0.5 * (P_xx_new + flip(P_xx_new))
```

```math
\begin{aligned}
\mathbf{S} &= \mathbf{P}_{zz} + \mathbf{R} \\
\mathbf{K} &= \mathbf{P}_{xz} \, \mathbf{S}^{-1} \\
\mathbf{x} &\leftarrow \mathbf{x} \boxplus \mathbf{K} \left(\mathbf{z} - \hat{\mathbf{z}}\right) \\
\mathbf{P}_{xx} &\leftarrow \mathbf{P}_{xx} - \mathbf{K} \, \mathbf{S} \, \mathbf{K}^\top
\end{aligned}
```

It gets an `Expected` with three values: the measurement to expect $`\hat{\mathbf{z}}`$ (`z`), its covariance
$`\mathbf{P}_{zz}`$ (`P_zz`), and the covariance between state and measurement $`\mathbf{P}_{xz}`$ (`P_xz`). Then, line by
line:

1. $`\mathbf{S}`$ says how far off the measurement $`\mathbf{z}`$ may be: because of the state, and because of the noise
   of the sensor.
2. $`\mathbf{K}`$ weighs both. A sure state hardly moves for a noisy reading, and an unsure one follows it. `solve` is
   the inverse, only more exact. `flip` is the transpose, and `times(K, v)` is `K @ v`, both also for
   many states at once.
3. The error $`\mathbf{z} - \hat{\mathbf{z}}`$ becomes a small vector for the state, and $`\boxplus`$ applies it. This is
   the only line that differs from the textbook. It turns the orientation, moves the position and changes the biases,
   all at once.
4. The uncertainty shrinks. Half of the matrix and its transpose keeps it symmetric in spite of rounding.

So a filter only has to answer two questions, one for each step: `predict` and `expect`.

## EKF

The **extended Kalman filter** replaces every curve by the straight line that touches it at the guess. This is the
whole class:

```py
# filters/ekf.py
class EKF(Filter):
    def predict(
        self, x: State, P_xx: ArrayNxN, motion: MotionStep, Q: ArrayNxN
    ) -> tuple[State, ArrayNxN]:
        F = motion.jacobian(x)
        return motion(x), F @ P_xx @ flip(F) + Q

    def expect(self, x: State, P_xx: ArrayNxN, sensor: Sensor) -> Expected:
        H = sensor.jacobian(x)
        P_xz = P_xx @ flip(H)
        return Expected(sensor(x), H @ P_xz, P_xz)
```

**Predict.** The state goes through $`f`$, and its error through the slope of $`f`$:

```math
\mathbf{x} \leftarrow f(\mathbf{x})
\qquad
\mathbf{P}_{xx} \leftarrow \mathbf{F} \, \mathbf{P}_{xx} \, \mathbf{F}^\top + \mathbf{Q}
\qquad
\mathbf{F} = \left. \frac{\partial \, \left(f\left(\mathbf{x} \boxplus \boldsymbol{\delta}\right) \boxminus f(\mathbf{x})\right)}{\partial \boldsymbol{\delta}} \right|_{\boldsymbol{\delta} = \mathbf{0}}
```

Read $`\mathbf{F}`$ as a question: if the guess is off by a small $`\boldsymbol{\delta}`$ before the motion, how far off
is it afterwards? $`\boxplus`$ makes the error, and $`\boxminus`$ measures what has become of it.

**Expect.** The same with $`h`$. Its result is a plain vector, so an ordinary minus is enough:

```math
\hat{\mathbf{z}} = h(\mathbf{x})
\qquad
\mathbf{P}_{xz} = \mathbf{P}_{xx} \, \mathbf{H}^\top
\qquad
\mathbf{P}_{zz} = \mathbf{H} \, \mathbf{P}_{xx} \, \mathbf{H}^\top
\qquad
\mathbf{H} = \left. \frac{\partial \, \left(h\left(\mathbf{x} \boxplus \boldsymbol{\delta}\right) - h(\mathbf{x})\right)}{\partial \boldsymbol{\delta}} \right|_{\boldsymbol{\delta} = \mathbf{0}}
```

Eight lines, and not one of them knows that there is an orientation in the state. It is the default in undrift, and
the fastest. Its weak point is the straight line: it only fits close to the guess.

## UKF

The **unscented Kalman filter** needs no derivatives. It tries several states around the guess and looks where they
end up. This is where $`\boxplus`$ and $`\boxminus`$ show what they can do, because now states have to be spread out and
averaged.

```py
# filters/ukf.py
class UKF(Filter):
    @staticmethod
    def _deviations(P_xx: ArrayNxN) -> tuple[ArrayKxN, float]:
        n = len(P_xx)
        L = np.linalg.cholesky(n * P_xx)
        return np.concatenate([L.T, -L.T]), 1.0 / (2 * n)

    def predict(
        self, x: State, P_xx: ArrayNxN, motion: MotionStep, Q: ArrayNxN
    ) -> tuple[State, ArrayNxN]:
        D, w = self._deviations(P_xx)
        Y = motion(x.plus(D))
        x, E = mean(Y, w, motion(x))
        return x, w * E.T @ E + Q

    def expect(self, x: State, P_xx: ArrayNxN, sensor: Sensor) -> Expected:
        D, w = self._deviations(P_xx)
        Z = sensor(x.plus(D))
        z = Z.mean(axis=0)
        P_zz = w * (Z - z).T @ (Z - z)
        P_xz = w * D.T @ (Z - z)
        return Expected(z, P_zz, P_xz)
```

**Spread out.** `_deviations` takes the root $`\mathbf{L}`$ of the covariance,
$`\mathbf{L} \mathbf{L}^\top = n \mathbf{P}_{xx}`$, where $`n`$ is the number of values in $`\mathbf{P}_{xx}`$. Each column
$`\boldsymbol{\ell}_i`$ is a step, there and back:

```math
\boldsymbol{\delta}_i = \boldsymbol{\ell}_i, \quad \boldsymbol{\delta}_{n+i} = -\boldsymbol{\ell}_i
\qquad
\mathbf{x}_i = \mathbf{x} \boxplus \boldsymbol{\delta}_i
\qquad
w = \frac{1}{2n}
```

Together these $`2n`$ steps are just as wide as $`\mathbf{P}_{xx}`$. `x.plus(D)` takes all of them at once, one in each row of
`D`, and gives $`2n`$ states. Each of them has a valid orientation. With an ordinary plus, the turned ones would not.

**Predict.** All states go through the real function $`f`$. The new guess is their mean, and the new covariance says how
far they are from it:

```math
\mathbf{y}_i = f(\mathbf{x}_i)
\qquad
\mathbf{x} \leftarrow \mathrm{mean}\left(\mathbf{y}_i\right)
\qquad
\mathbf{P}_{xx} \leftarrow \sum_i w \, \mathbf{e}_i \, \mathbf{e}_i^\top + \mathbf{Q}
\qquad
\mathbf{e}_i = \mathbf{y}_i \boxminus \mathbf{x}
```

But what is the mean of orientations? You cannot add them up and divide. This function finds it with $`\boxplus`$ and
$`\boxminus`$ alone:

```py
# filters/base.py
def mean(states: State, weights: ArrayK | float, guess: State) -> tuple[State, ArrayKxN]:
    D = states.minus(guess)
    weights = np.broadcast_to(weights, len(D))
    for _ in range(3):
        guess = guess.plus(weights @ D)
        D = states.minus(guess)
    return guess, D
```

```math
\bar{\mathbf{x}} \leftarrow \bar{\mathbf{x}} \boxplus \sum_i w_i \left(\mathbf{y}_i \boxminus \bar{\mathbf{x}}\right)
```

Start anywhere near. See how far each state is away, take the mean of these small vectors, which *are* vectors, and go
there. For plain vectors one step would be exact. Here three are enough.

**Expect.** All states go through $`h`$. Measurements are vectors, so an ordinary mean will do:

```math
\hat{\mathbf{z}} = \sum_i w \, h(\mathbf{x}_i)
\qquad
\mathbf{P}_{zz} = \sum_i w \left(h(\mathbf{x}_i) - \hat{\mathbf{z}}\right) \left(h(\mathbf{x}_i) - \hat{\mathbf{z}}\right)^\top
\qquad
\mathbf{P}_{xz} = \sum_i w \, \boldsymbol{\delta}_i \left(h(\mathbf{x}_i) - \hat{\mathbf{z}}\right)^\top
```

Compare $`\mathbf{P}_{xz}`$ with the code: `D.T` holds the steps $`\boldsymbol{\delta}_i`$, `Z - z` what they have changed
in the measurement. The UKF takes about three to four times as long as the EKF.

## Particles

Both filters so far have one guess. The **particle filter** has up to 1000, for a robot that does not know which way
it looks. In undrift each particle is an EKF itself, with a state $`\mathbf{x}_i`$, a covariance $`\mathbf{P}_{xx,i}`$ and a
weight $`w_i`$. So the class builds on the other one, and predicting and correcting are done by `super()`. It gets all
particles at once, and then each array has one more axis in front: `ArrayKxNxN` holds $`K`$ covariances.

```py
# filters/particles.py
class Particles(EKF):
    ...
    def correct(
        self,
        x: State,
        P_xx: ArrayNxN,
        expected: Expected | ExpectedByEach,
        z: ArrayM,
        R: ArrayMxM,
    ) -> tuple[State, ArrayNxN]:
        if not isinstance(expected, ExpectedByEach):  # no particles, an ordinary EKF
            return super().correct(x, P_xx, expected, z, R)
        cloud, each = expected.cloud, expected.each
        states, covariances = super().correct(cloud.x, cloud.P_xx, each, z, R)

        # Those that expected something else lose weight
        S, error = each.P_zz + R, z - each.z
        d = np.sum(error * np.linalg.solve(S, error[..., None])[..., 0], axis=1)
        log = np.log(cloud.weights) - 0.5 * (d + np.linalg.slogdet(S)[1])
        weights = np.exp(log - log.max())
        alive = weights > self.unlikely
        weights = weights[alive] / weights[alive].sum()
        return self._together(weights, states.pick(alive), covariances[alive], x)
```

The first question is whether there are any particles right now. If the robot is sure enough of its place and heading,
there are none. Then `expect` has returned an ordinary `Expected`, and the correction is that of the EKF. With particles
it returns an `ExpectedByEach`, which also holds what each single one expects.

**Weigh.** Every particle has expected a measurement $`\hat{\mathbf{z}}_i`$. The further off it was, compared with its
uncertainty $`\mathbf{S}_i`$, the less it counts from now on:

```math
w_i \leftarrow w_i \, \frac{1}{\sqrt{\det \mathbf{S}_i}} \, \exp\left(-\tfrac{1}{2} \left(\mathbf{z} - \hat{\mathbf{z}}_i\right)^\top \mathbf{S}_i^{-1} \left(\mathbf{z} - \hat{\mathbf{z}}_i\right)\right)
```

The code computes the logarithm, because the numbers become very small. `d` is the product in the exponent. Particles
a million times less likely than the best one are dropped, and the rest is scaled so that the weights add up to 1.

**Spread out.** Where do the particles come from? If a guess is too uncertain in its orientation or position, it is
replaced by many that are more certain:

```py
# filters/particles.py
class Particles(EKF):
    ...
    def _split(self, cloud: Cloud, part: str) -> tuple[ArrayK, State, ArrayKxNxN]:
        ...
        copies = max(1, self.n // len(cloud.weights))
        i = np.repeat(np.arange(len(cloud.weights)), copies)
        M, size = self._moves(cloud, part)
        M = M * np.sqrt(np.maximum(size - 0.5, 0.0) / size)[:, None, :]
        u = self.random.normal(size=(len(i), M.shape[-1]))
        x = cloud.x.pick(i).plus(times(M[i], u))
        return cloud.weights[i] / copies, x, (cloud.P_xx - M @ flip(M))[i]
```

```math
\mathbf{x}_i = \mathbf{x} \boxplus \mathbf{M} \, \mathbf{u}_i
\qquad
\mathbf{u}_i \sim \mathcal{N}\left(\mathbf{0}, \mathbf{I}\right)
\qquad
\mathbf{P}_{xx,i} = \mathbf{P}_{xx} - \mathbf{M} \, \mathbf{M}^\top
```

$`\mathbf{M}`$ is the part of the uncertainty that is too much for one EKF. It is taken out of the covariance,
and comes back as the distance between the particles. $`\mathbf{u}_i`$ is rolled with dice. Again $`\boxplus`$ makes a
valid state out of each random vector, even if it turns the robot by 180 degrees.

**Bring together.** The rest of undrift wants one estimate, not a thousand:

```py
# filters/particles.py
class Particles(EKF):
    ...
    def _together(
        self, weights: ArrayK, states: State, covariances: ArrayKxNxN, guess: State
    ) -> tuple[State, ArrayNxN]:
        x, D = mean(states, weights, guess)
        apart = (weights * D.T) @ D
        P_xx = np.tensordot(weights, covariances, 1) + apart
        P_xx = 0.5 * (P_xx + flip(P_xx))
        if any(self._size(x, apart, part) > 0.25 for part in self.limits):
            x.cloud = Cloud(weights, states, covariances, P_xx)
        return x, P_xx
```

```math
\mathbf{x} = \mathrm{mean}\left(\mathbf{x}_i\right)
\qquad
\mathbf{P}_{xx} = \sum_i w_i \, \mathbf{P}_{xx,i} + \sum_i w_i \, \mathbf{d}_i \, \mathbf{d}_i^\top
\qquad
\mathbf{d}_i = \mathbf{x}_i \boxminus \mathbf{x}
```

It is the same `mean` as in the UKF, now with weights. The uncertainty is that of the particles themselves, plus how
far they are apart (`apart`). If they are no longer far apart, the cloud is dropped, and what is left is an ordinary
EKF, just as fast.

`x.cloud` is a free slot of the state for whatever a filter wants to remember. The
[file](../src/undrift/filters/particles.py) has more that is not shown here: when to split, and what to do with
sensors such as beacons, for which a whole circle is possible.

## All three at work

Take the rover of the [first tutorial](1-install.md):

```python
import numpy as np

from undrift import EKF, GPS, IMU, Expected, NoSideSlip, Robot, Start, State, Wheels, sim
from undrift.arrays import Array3, ArrayM, ArrayMxM, ArrayNxN


def rover(**options: float | None) -> Robot:
    return Robot(
        IMU("/imu", at=(0.4, 0.0, 0.3)),
        GPS("/fix", at=(0.6, 0.0, 0.8)),
        Wheels("/odom", at=(0, 0, 0)),
        NoSideSlip(at=(0, 0, 0)),
        **options,
    )


truth = sim.rover_drive(60)
start = sim.uncertain_start(truth)
messages = sim.record(rover(), truth, rates={"/fix": 1, "/odom": 20})

for filter in ("ekf", "ukf", "particles"):
    track = rover().run(messages, start, filter)
    print(f"{filter}: {sim.rms(track, truth):.2f} m")
```

```
ekf: 0.20 m
ukf: 0.20 m
particles: 0.20 m
```

If the start is roughly known, they agree, and the fastest one is the right one. Now the rover does not know which way
it looks. It believes to look west, but in truth it looks east:

```python
lost = Start(yaw_deg=180, yaw_std_deg=100, velocity_std=2)

for filter in ("ekf", "particles"):
    track = rover().run(messages, lost, filter)
    print(f"{filter}: {sim.rms(track, truth):.2f} m")
```

```
ekf: 72.19 m
particles: 0.20 m
```

180 degrees is not close to the guess, so the straight line of the EKF is of no use. Among the particles there were
some that looked east. The picture shows the same with distances to beacons instead of GPS:

![Particles after one, two and three beacons](../docs/particles.png)

| Your robot | Filter |
|---|---|
| knows roughly where it starts | `"ekf"` |
| does, but you doubt the result | `"ukf"`, and compare |
| does not know its place or its heading | `"particles"` |

## Make your own

You have seen all there is to it: a class with `predict` and `expect`. Copy the EKF, change what you like, and pass it
to `run`. All sensors work with it, also [your own](2-sensor.md), and so do late messages, faulty sensors and
`smooth`. If you only want to change one method, inherit the others.

A Kalman filter believes every reading. Let one GPS reading in ten be wrong by 20 m, and see what happens. (undrift
normally leaves such readings out. `patience=None` turns that off, so that the filter is on its own.)

```python
def sometimes_wrong(t: float, value: Array3, random: np.random.Generator) -> Array3:
    return value + random.normal(size=3) * 20 if random.random() < 0.1 else value


bad = sim.with_fault(messages, "/fix", sometimes_wrong)
track = rover(patience=None).run(bad, start)
print(f"{sim.rms(track, truth):.2f} m")
```

Now it is `1.47 m`. An idea: the more surprising a reading is, the less we trust it. That is a matter of `correct`. It
gets the measurement `z` and its noise `R`:

```python
class Careful(EKF):
    def correct(
        self, x: State, P_xx: ArrayNxN, expected: Expected, z: ArrayM, R: ArrayMxM
    ) -> tuple[State, ArrayNxN]:
        S = expected.P_zz + R  # how far off z may be
        error = z - expected.z
        surprise = error @ np.linalg.solve(S, error) / len(z)  # about 1 is normal
        return super().correct(x, P_xx, expected, z, R * max(1.0, surprise))


track = rover(patience=None).run(bad, start, Careful())
print(f"{sim.rms(track, truth):.2f} m")
```

`0.29 m`. Five lines, five times better. It has a price, though: without wrong readings `Careful` gives 0.28 m instead
of 0.20 m, because it also mistrusts good ones.

### Is it any good?

- **Accuracy:** `sim.rms(track, truth)`, on several drives. One drive proves nothing: `sim.record(..., seed=1)`.
- **Honesty:** `sim.consistency(track, truth, times)` compares the error with what the filter believes. 1 is ideal,
  above 1 it is too sure of itself.
- **On real data**, where nobody knows the truth: `track.diagnosis()`.

### One rule

Do not store anything about the robot in `self`. When a message arrives late, undrift goes back in time, and `self`
would not go with it. What you need to remember belongs in `x.cloud`, a free slot of the state. The
[particle filter](../src/undrift/filters/particles.py) uses it for its particles.

**Next:** [Steer an underwater vehicle](5-underwater.md)
