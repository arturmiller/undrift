# 2. Sensors

In undrift a sensor is a small class with one formula, `h`: what should it measure if the robot is in state
$`\mathbf{x}`$? It is the measurement equation from the textbook,
$`\mathbf{z} = h(\mathbf{x}, \mathbf{b}) + \mathbf{n}`$. No Jacobian, no angles that jump from 180 to -180 degrees, no index into a matrix. This tutorial shows why that is enough. It walks
through the code of all ten sensors that undrift has, with the formulas behind it. At the end you
[make your own](#make-your-own).

All code in the first part is copied from [src/undrift](../src/undrift), only without its docstrings. `...`
marks what is left out.

Each function says what goes in and what comes out:

| Type | Meaning |
|---|---|
| `State` | the $`\mathbf{x}`$ of the formulas |
| `Array3`, `Array3x3` | three values, or a matrix with three rows and three columns |
| `ArrayM`, `ArrayMxM` | the same with $`M`$, the number of values that the sensor measures |
| `ArrayN`, `ArrayMxN` | $`N`$ is the number of values in a small change of the state |
| `np.ndarray` | an array whose shape is open, mostly because the function takes one state or many |
| `ArrayLike` | whatever can become an array, such as a number, a tuple or a list |

The names with a shape are in [arrays.py](../src/undrift/arrays.py). To Python they are all just arrays.

## World, robot and sensor

The same velocity has different numbers for somebody on the shore, somebody on the robot, and the sensor that hangs
upside down below it. So in undrift the end of a name says in which axes a vector is given. The formulas and the code use
the same letters:

| Index | Axes | Formula | Code |
|---|---|---|---|
| `w`, world | x east, y north, z up | $`\mathbf{v}_w`$ | `x.velocity_w()` |
| `b`, body, which is the robot | x forward, y left, z up | $`\mathbf{v}_b`$ | `x.velocity_b(at)` |
| `s`, sensor | those of the device itself | $`\mathbf{v}_s`$ | `v_s` |
| `wb` | turns a vector from b to w | $`\mathbf{v}_w = \mathbf{C}_{wb} \, \mathbf{v}_b`$ | `x.C_wb @ v_b` |
| `bs` | turns a vector from s to b | $`\mathbf{v}_b = \mathbf{C}_{bs} \, \mathbf{v}_s`$ | `C_bs @ v_s` |

Read it like dominoes: in $`\mathbf{C}_{wb} \, \mathbf{v}_b`$ equal letters meet, and what is left is w. The transpose
swaps the letters, so `x.C_wb.T @ v_w` is in b. If the letters that meet are different, something is wrong.

What you write when you make a sensor has no index. `at` is always a point on the robot, in b, and in the formulas it is
$`\mathbf{r}_b`$. Errors such as `bias` are in the axes of what they are added to.

[Coordinate systems](../docs/coordinate_systems.md) has pictures of all three, the signs of roll, pitch and yaw, and how to convert
data from other conventions such as NED.

## Box plus and box minus

The state holds an orientation $`\mathbf{C}_{wb}`$, a velocity $`\mathbf{v}_w`$, a position $`\mathbf{p}_w`$, and in
$`\mathbf{b}`$ whatever else is estimated, such as the errors that the sensors bring:

```math
\mathbf{x} = \left(\mathbf{C}_{wb}, \mathbf{v}_w, \mathbf{p}_w, \mathbf{b}\right)
```

The first three are a fixed core, the same for every robot. Only $`\mathbf{b}`$ depends on the sensors: an IMU brings
its two biases, a GPS with `offset=5.0` appends [three more values](#gps), and without an IMU the turn rate is in there
too. All of these are ordinary vectors that are simply added, however many there are. So the two operators below are
defined once, and fit every robot. That is also why [every filter works with every robot](3-filter.md#what-a-filter-does).

An orientation is a rotation matrix. It has nine numbers but only three degrees of freedom, and the sum of two
rotation matrices is not a rotation. So $`\mathbf{x} + \boldsymbol{\delta}`$ makes no sense. Instead, the state has two
operators of its own.

**Box plus** $`\boxplus`$ changes a state by a small vector
$`\boldsymbol{\delta} = \left(\boldsymbol{\theta}_w, \delta\mathbf{v}_w, \delta\mathbf{p}_w, \delta\mathbf{b}\right)`$. **Box
minus** $`\boxminus`$ is the way back: the vector that leads from one state to another.

```py
# state.py
class BaseState:
    ...
    def plus(self, d: np.ndarray) -> BaseState:
        E = so3_exp(d[..., :3])
        vector = self.vector + d[..., 3:]
        vector[..., 0:3] = times(E, self.vector[..., 0:3] + d[..., 3:6])
        return BaseState(E @ self.C_wb, vector)

    def minus(self, other: BaseState) -> np.ndarray:
        E = self.C_wb @ flip(other.C_wb)
        d = np.concatenate([so3_log(E), self.vector - other.vector], axis=-1)
        d[..., 3:6] = times(flip(E), self.vector[..., 0:3]) - other.vector[..., 0:3]
        return d
```

As a formula, with $`\mathbf{E} = \exp\left(\left[\boldsymbol{\theta}_w\right]_\times\right)`$ for the turn around
$`\boldsymbol{\theta}_w`$ by its length:

```math
\mathbf{x} \boxplus \boldsymbol{\delta} = \begin{pmatrix} \mathbf{E} \, \mathbf{C}_{wb} \\ \mathbf{E} \left(\mathbf{v}_w + \delta\mathbf{v}_w\right) \\ \mathbf{p}_w + \delta\mathbf{p}_w \\ \mathbf{b} + \delta\mathbf{b} \end{pmatrix}
\qquad
\mathbf{x}_2 \boxminus \mathbf{x}_1 = \begin{pmatrix} \log\left(\mathbf{C}_{wb,2} \mathbf{C}_{wb,1}^\top\right) \\ \mathbf{C}_{wb,1} \mathbf{C}_{wb,2}^\top \mathbf{v}_{w,2} - \mathbf{v}_{w,1} \\ \mathbf{p}_{w,2} - \mathbf{p}_{w,1} \\ \mathbf{b}_2 - \mathbf{b}_1 \end{pmatrix}
```

- `E` is $`\mathbf{E}`$, and `C_wb` is $`\mathbf{C}_{wb}`$. They are multiplied, not added, so the result is always a
  rotation again.
- `vector` holds everything but the orientation: velocity, position and $`\mathbf{b}`$, in this order. For position and
  biases, $`\boxplus`$ is an ordinary plus, so `self.vector + d[..., 3:]` is all they need. The next line replaces only
  the velocity, `vector[..., 0:3]`, because that is turned as well.
- `times(E, v)` is $`\mathbf{E} \, \mathbf{v}_w`$, and `flip` is the transpose. They are there because a state can also
  hold many states at once, for the filters that need that. For one state they are `E @ v` and `C.T`.
- The velocity is turned along with the robot, and so is its change $`\delta\mathbf{v}_w`$: first add, then turn. Both
  look like details, and [pay off with the DVL](#dvl).

A `BaseState` is exactly the $`\mathbf{x}`$ of the formula. What a sensor gets as `x` is a `State`. It is a `BaseState`
that also carries what is known and not estimated, so that `x.velocity_b(at)` and the like can be computed:

```py
# state.py
class State(BaseState):
    ...
    def plus(self, d: np.ndarray) -> State:
        x = super().plus(d)
        return State(x.C_wb, x.vector, self.layout, self.gyro_b, self.origin_b)
```

- `layout` says which part of the state is where in $`\boldsymbol{\delta}`$.
- `gyro_b` is the last reading of the gyro, $`\boldsymbol{\omega}_{m,b}`$. It is a measurement, not the bias. The bias is
  estimated, so it is in `vector`.
- `origin_b` is the point of the robot that position and velocity in `vector` belong to.

$`\boxplus`$ does not change these three, it only passes them on. $`\boxminus`$ does not need them.

Both fit together as plus and minus do:
$`\mathbf{x}_1 \boxplus \left(\mathbf{x}_2 \boxminus \mathbf{x}_1\right) = \mathbf{x}_2`$. Try it with a robot that
looks to 350 degrees and turns by 30:

```python
import numpy as np

from undrift import GPS, IMU, Robot, Start

robot = Robot(IMU("/imu", at=(0, 0, 0)), GPS("/fix", at=(0.6, 0.0, 0.8)))
x = robot.estimator(Start(yaw_deg=350)).x

d = np.zeros(x.dim)
d[2] = np.radians(30)  # a turn around the vertical axis
y = x.plus(d)

print(f"yaw: {np.degrees(y.yaw):.0f} degrees")
print(f"difference: {np.degrees(y.minus(x)[2]):.0f} degrees")
```

```
yaw: 20 degrees
difference: 30 degrees
```

Not 380, and not -330. Nobody had to think of it.

## Why one formula is enough

A Kalman filter needs two things from a sensor: the measurement to expect, $`h(\mathbf{x})`$, and the Jacobian
$`\mathbf{H}`$, which says how it changes if the state is slightly different. "Slightly different" is what $`\boxplus`$
means, so $`\mathbf{H}`$ follows from $`h`$:

```math
\mathbf{H} = \left. \frac{\partial \, \left(h\left(\mathbf{x} \boxplus \boldsymbol{\delta}\right) - h(\mathbf{x})\right)}{\partial \boldsymbol{\delta}} \right|_{\boldsymbol{\delta} = \mathbf{0}}
```

undrift does with this what you would do on paper: it differentiates the formula.

```py
# sensors/base.py
class Mounted:
    ...
    def jacobian(self, x: State) -> np.ndarray:
        ...
        H = symbolic.jacobian(self, x)
        return self.numeric_jacobian(x) if H is None else H
```

`symbolic.jacobian` calls `h` with symbols instead of numbers, and so gets the formula that it computes. It
differentiates that step by step with the chain rule. Take a [GPS](#gps), whose `h` is only
`return x.position_w(at)`. As a formula, that is

```math
h(\mathbf{x}) = \mathbf{p}_w + \mathbf{C}_{wb} \, \mathbf{r}_b
```

where $`\mathbf{r}_b`$ is `at`, the place of the antenna on the robot. Now change the state a little with $`\boxplus`$. For
a small turn $`\mathbf{E} \approx \mathbf{I} + \left[\boldsymbol{\theta}_w\right]_\times`$, so

```math
h(\mathbf{x} \boxplus \boldsymbol{\delta}) = \mathbf{p}_w + \delta\mathbf{p}_w + \mathbf{E} \, \mathbf{C}_{wb} \, \mathbf{r}_b
\approx h(\mathbf{x}) + \delta\mathbf{p}_w + \left[\boldsymbol{\theta}_w\right]_\times \mathbf{C}_{wb} \, \mathbf{r}_b
```

Swapping the two sides of a cross product changes its sign:
$`\left[\boldsymbol{\theta}_w\right]_\times \mathbf{C}_{wb} \, \mathbf{r}_b = -\left[\mathbf{C}_{wb} \, \mathbf{r}_b\right]_\times \boldsymbol{\theta}_w`$.
What stands in front of $`\boldsymbol{\theta}_w`$ and $`\delta\mathbf{p}_w`$ is the Jacobian:

```math
\mathbf{H}_{\mathbf{C}_{wb}} = -\left[\mathbf{C}_{wb} \, \mathbf{r}_b\right]_\times
\qquad
\mathbf{H}_{\mathbf{p}_w} = \mathbf{I}
```

All other blocks are zero. undrift finds the same two, and computes $`\mathbf{H}`$ from them in each state. The result is
exact and fast, and you can [look at it](#look-at-the-equations) for every sensor.

### If there is no formula

undrift cannot read every `h`, for example not one that calls another library. Then `H` is `None` in the code above,
and the numeric derivative takes over, with one column for each direction in which the state can change:

```py
# sensors/base.py
class Mounted:
    ...
    def numeric_jacobian(self, x: State) -> ArrayMxN:
        step = 1e-6
        H = np.empty((self.dim, x.dim))
        d = np.zeros(x.dim)
        for i in range(x.dim):
            d[i] = step
            H[:, i] = (self.expected(x.plus(d)) - self.expected(x.plus(-d))) / (2 * step)
            d[i] = 0.0
        return H
```

This works for every sensor, because it uses nothing but `expected`, which calls `h`, and `plus`. But it is slower, as it
calls `h` twice for each column, and not quite exact. undrift also uses it as a check: if `h` decides
something from the state, for example with `if`, the exact derivative is only used once it has agreed with the numeric one.

### What is in the formula, and what is not

The physics is in `h`, the statistics are above it in the class:

| In a paper | In undrift |
|---|---|
| $`\mathbf{z} = h(\mathbf{x}, \mathbf{b}) + \mathbf{n}`$ | `h`, with $`\mathbf{x}`$ and the errors $`\mathbf{b}`$ as arguments |
| $`\mathbf{n} \sim N(\mathbf{0}, \mathbf{R})`$ | `noise = ...`, as standard deviation, and `dim = ...`, the number of values |
| $`\mathbf{b}_0 \sim N(\mathbf{0}, \mathbf{P}_{xx,0})`$ | `Vector(..., start=...)` in the class, or when the sensor is made |
| $`\dot{\mathbf{b}} = \mathbf{n}_b`$ | `Vector(..., drift=...)` in the class |

The noise $`\mathbf{n}`$ is drawn anew for each reading. An error that is still there in the next one, such as a bias, is
not noise. So it is a `Vector`, which makes it a part of the state that the filter can estimate.

`h` is a `@staticmethod`, so it has no `self`. What it computes depends on nothing but its arguments, as in the formula.
All sensors are derived from `Sensor`, and that is where `h` gets them from, by their names:

```py
# sensors/base.py
class Sensor(Mounted):
    ...
    def expected(self, x: State) -> ArrayM:
        given = {name: getattr(self, name) for name in self.arguments}
        errors = {name: x[part] for name, part in given.items() if isinstance(part, Vector)}
        return np.atleast_1d(self.h(x, **{**given, **errors}))
```

`at` is the `self.at` of the sensor, and for an error it is the value in the state $`\mathbf{x}`$.

Now the ten sensors that exist.

## GPS

Measures where its antenna is.

```py
# sensors/gps.py
class GPS(Sensor):
    dim = 3
    noise = (0.5, 0.5, 1.0)
    offset = Vector(3, lasts=60)

    @staticmethod
    def h(x: State, at: Array3, offset: Array3) -> Array3:
        return x.position_w(at) + offset
    ...
```

```math
h(\mathbf{x}) = \mathbf{p}_w + \mathbf{C}_{wb} \, \mathbf{r}_b + \mathbf{o}_w
\qquad
\mathbf{H}_{\mathbf{C}_{wb}} = -\left[\mathbf{C}_{wb} \, \mathbf{r}_b\right]_\times
\qquad
\mathbf{H}_{\mathbf{p}_w} = \mathbf{I}
```

- $`\mathbf{r}_b`$ is `at`, the place of the antenna on the robot. $`\mathbf{C}_{wb} \mathbf{r}_b`$ turns it into the world, and
  `x.position_w` does both.
- $`\mathbf{H}`$ is not in the code. It is the one [derived above](#why-one-formula-is-enough).
  $`\mathbf{H}_{\mathbf{C}_{wb}}`$ is not zero, so an antenna beside the centre also says something about the orientation.
- $`\mathbf{o}_w`$ is an error that stays for a while. A `Vector` in the class is something that the sensor *brings
  into the state*: three more values, which `h` gets as an argument of the same name. $`\boxplus`$,
  $`\mathbf{H}`$ and the filter handle them from there. Without the sensor they are gone.
- It is switched off until you ask for it, for example with `GPS("/fix", at=..., offset=5.0)`. Until then it is zero and
  not in the state.

This would already be a complete sensor. The rest of the class is what is not part of the formula:

```py
# sensors/gps.py
class GPS(Sensor):
    ...
    def __init__(
        self,
        topic: str,
        at: ArrayLike | None = None,
        noise: ArrayLike | None = None,
        frame: LocalFrame | None = None,
        offset: ArrayLike = 0.0,
        offset_lasts: float = 60.0,
    ) -> None:
        size = (offset, offset, 2 * offset) if np.ndim(offset) == 0 else offset
        offset = Vector(3, start=size, lasts=offset_lasts)
        super().__init__(topic, at, noise=noise, offset=offset)
        self.frame = frame

    def read(
        self, value: ArrayLike, covariance: ArrayLike | None = None
    ) -> tuple[ArrayM, ArrayMxM] | None:
        if self.frame is None or not np.all(np.isfinite(value)):
            return super().read(value, covariance)
        return super().read(self.frame.from_latlon(*value), covariance)
    ...
```

- `offset=5.0` is not the offset itself but its usual size, as a standard deviation. The offset has three values, which
  nobody knows beforehand: the filter starts at zero and estimates them. One number counts for east and north, and the
  height gets twice as much, because it is usually less accurate. With `offset=(5.0, 5.0, 5.0)` you choose each yourself.
- `read` converts the *message*. With a `frame`, latitude and longitude become metres before the filter sees them.
  $`h`$ and $`\mathbf{H}`$ do not notice.

```python
print(GPS("/fix", at=(0.6, 0.0, 0.8), offset=5.0).offset.start)  # [ 5.  5. 10.]
```

**Message:** east, north and up in metres, or latitude, longitude and height with `frame=LocalFrame()`.

## Depth

Measures how far it is below the surface.

```py
# sensors/depth.py
class Depth(Sensor):
    dim = 1
    noise = 0.05

    @staticmethod
    def h(x: State, at: Array3) -> Array1:
        return -x.position_w(at)[2:]
```

```math
h(\mathbf{x}) = -\left(\mathbf{p}_w + \mathbf{C}_{wb} \, \mathbf{r}_b\right)_z
```

This is the third row of the GPS, with a minus, because depth counts down and $`z`$ counts up. This is the whole sensor.

**Message:** metres, positive under water.

## Pressure

The same, one step earlier: the device gives the pressure $`P`$ of the water.

```py
# sensors/pressure.py
class Pressure(Depth):
    ...
    def __init__(
        self,
        topic: str,
        at: ArrayLike | None = None,
        noise: ArrayLike | None = None,
        surface: float = 101325.0,
        density: float = 1025.0,
    ) -> None:
        super().__init__(topic, at, noise=noise)
        self.surface, self.per_metre = surface, density * 9.80665
        self.R = self.R / self.per_metre**2

    def read(
        self, value: ArrayLike, covariance: ArrayLike | None = None
    ) -> tuple[ArrayM, ArrayMxM] | None:
        if covariance is not None:
            covariance = np.asarray(covariance, dtype=float) / self.per_metre**2
        depth = (np.asarray(value, dtype=float) - self.surface) / self.per_metre
        return super().read(depth, covariance)
```

```math
z = \frac{P - P_0}{\rho \, g}
\qquad
\sigma_z = \frac{\sigma_P}{\rho \, g}
```

`Pressure` is derived from `Depth`, so it has the same $`h`$ and needs none of its own. Only the *message* is
converted, in `read`: the pressure $`P_0`$ at the surface is taken off, and the rest is divided by the pressure of one
metre of water, `per_metre`. The noise is divided by the same factor, and as `R` is a variance, by its square.

**Message:** pascal, including the pressure of the air.

## DVL

Sends sound to the sea floor and measures how fast the vehicle moves over it.

```py
# sensors/dvl.py
class DVL(Sensor):
    dim = 3
    noise = 0.02
    tilt = Vector(3, drift=1e-6)
    scale = Vector(1, drift=2e-5)
    bias = Vector(3, drift=1e-4)

    @staticmethod
    def h(
        x: State, at: Array3, C_bs: Array3x3, tilt: Array3, scale: Array1, bias: Array3
    ) -> Array3:
        v_s = C_bs.T @ x.velocity_b(at)
        return (1 + scale) * (so3_exp(tilt) @ v_s) + bias
```

Without the errors in the last line, which are zero until you switch them on, this is

```math
h(\mathbf{x}) = \mathbf{v}_s = \mathbf{C}_{bs}^\top \left(\mathbf{C}_{wb}^\top \mathbf{v}_w + \boldsymbol{\omega}_b \times \mathbf{r}_b\right)
\qquad
\boldsymbol{\omega}_b = \boldsymbol{\omega}_{m,b} - \mathbf{b}_\omega
```

Read it from the inside:

1. $`\mathbf{C}_{wb}^\top \mathbf{v}_w`$ is the velocity as seen from the robot, so from w to b.
2. $`\boldsymbol{\omega}_b \times \mathbf{r}_b`$ is added because a sensor away from the centre also moves when the robot
   turns. The turn rate $`\boldsymbol{\omega}_b`$ is that of the gyro without its bias. Both steps are `x.velocity_b(at)`.
3. $`\mathbf{C}_{bs}^\top`$, in code `C_bs.T`, turns the result from b into the axes of the sensor, which usually hangs upside
   down (`rpy_deg=(180, 0, 0)`).

And here the choice of $`\boxplus`$ pays off. What happens to $`h`$ if the robot is turned by $`\boldsymbol{\theta}_w`$
and its velocity changes by $`\delta\mathbf{v}_w`$?

```math
\left(\mathbf{E} \, \mathbf{C}_{wb}\right)^\top \mathbf{E} \left(\mathbf{v}_w + \delta\mathbf{v}_w\right) = \mathbf{C}_{wb}^\top \mathbf{E}^\top \mathbf{E} \left(\mathbf{v}_w + \delta\mathbf{v}_w\right) = \mathbf{C}_{wb}^\top \left(\mathbf{v}_w + \delta\mathbf{v}_w\right)
\qquad \Rightarrow \qquad
\mathbf{H}_{\mathbf{C}_{wb}} = \mathbf{0}
```

The turn does nothing, because the velocity turns along. That is right: a DVL cannot know which way is north. With
separate errors for orientation and velocity, $`\mathbf{H}_{\mathbf{C}_{wb}}`$ would not be zero, and an EKF would slowly
become sure of a heading that nobody has measured.

The order matters, too. In $`\mathbf{E} \left(\mathbf{v}_w + \delta\mathbf{v}_w\right)`$ the turn cancels completely, however
large it is. With $`\mathbf{E} \, \mathbf{v}_w + \delta\mathbf{v}_w`$ it would only cancel for small turns. After a large
correction, as with a start heading that is far off, the state would not fit the very reading it was corrected with, and
the next good reading would look like an outlier.

The last line has the errors that a DVL can bring, in the order in which they arise:

```math
h(\mathbf{x}, \mathbf{b}) = \left(1 + s\right) \exp\left(\left[\boldsymbol{\theta}_s\right]_\times\right) \mathbf{v}_s + \mathbf{b}_s
```

- `tilt=0.05` switches on $`\boldsymbol{\theta}_s`$: the device may be mounted wrong by about 0.05 radians, 3 degrees, around
  each axis. It is a small turn, so it uses the same $`\exp`$ as $`\boxplus`$.
- `scale=0.02` switches on $`s`$, for example because the speed of sound is not exactly known.
- `bias=0.05` switches on $`\mathbf{b}_s`$, about 5 cm/s that are added to every reading.

The DVL cannot find them alone: another sensor has to tell the way, such as GPS, and the vehicle has to move in a way
that shows them. A vehicle that only goes straight ahead cannot tell a tilt around its long axis. So switch on what you
expect, not everything.

**Message:** velocity in m/s along x, y and z of the sensor.

## Wheels

A DVL that only sees forward. With `yaw_rate=True` it also measures the turn rate.

```py
# sensors/wheels.py
class Wheels(Sensor):
    dim = 1
    noise = 0.03
    scale = Vector(1, drift=1e-4)

    @staticmethod
    def h(
        x: State, at: Array3, C_bs: Array3x3, scale: Array1, yaw_rate: bool = False
    ) -> ArrayM:
        speed = (1 + scale) * (C_bs.T @ x.velocity_b(at))[:1]
        if not yaw_rate:
            return speed
        return np.append(speed, C_bs[:, 2] @ x.angular_velocity_b)

    def __init__(
        self,
        topic: str,
        at: ArrayLike | None = None,
        rpy_deg: ArrayLike | None = None,
        noise: ArrayLike | None = None,
        yaw_rate: bool = False,
        scale: ArrayLike = 0.0,
    ) -> None:
        if yaw_rate:
            self.dim, self.noise = 2, (0.03, 0.02)
        super().__init__(topic, at, rpy_deg, noise, yaw_rate=yaw_rate, scale=scale)
```

```math
h(\mathbf{x}) = \begin{pmatrix} \mathbf{e}_x^\top \, \mathbf{C}_{bs}^\top \left(\mathbf{C}_{wb}^\top \mathbf{v}_w + \boldsymbol{\omega}_b \times \mathbf{r}_b\right) \\ \mathbf{e}_z^\top \, \mathbf{C}_{bs}^\top \boldsymbol{\omega}_b \end{pmatrix}
```

`[:1]` picks the first value, in the formula $`\mathbf{e}_x^\top`$. The second row is the turn rate around the
vertical axis of the sensor. `yaw_rate` is a *setting*: an argument with a default, which stays the same while the robot
drives. With it there are two values instead of one, each with its own noise, and that is all that `__init__`
takes care of. The factor $`1 + s`$ of `scale` is left out in the formula.

**Message:** speed in m/s, then the turn rate in rad/s, positive to the left.

## NoSideSlip

A sensor without a device: wheels roll forward, but not sideways and not up.

```py
# sensors/no_side_slip.py
class NoSideSlip(Sensor):
    dim = 2
    noise = 0.03
    every = 0.1

    @staticmethod
    def h(x: State, at: Array3) -> Array2:
        return x.velocity_b(at)[1:]
```

```math
h(\mathbf{x}) = \begin{pmatrix} \mathbf{e}_y^\top \\ \mathbf{e}_z^\top \end{pmatrix} \left(\mathbf{C}_{wb}^\top \mathbf{v}_w + \boldsymbol{\omega}_b \times \mathbf{r}_b\right)
\qquad
\mathbf{z} = \begin{pmatrix} 0 \\ 0 \end{pmatrix}
```

These are the two values that the wheels leave out. The trick is `every`: there is no message. The measurement is always
zero, and is applied every 0.1 seconds. To the filter, knowledge is a sensor like any other. `at` has to be a point that
really does not slip, usually the middle of the rear axle.

**Message:** none.

## FlatGround

Knowledge again: the ground is more or less level. A robot without an IMU needs that, because nothing else tells what
is up.

```py
# sensors/flat_ground.py
class FlatGround(Sensor):
    dim = 2
    noise = 0.04
    every = 0.5
    gives_level = True

    @staticmethod
    def h(x: State) -> Array2:
        return x.C_wb[2, :2]  # the forward and left axes point neither up nor down
```

```math
h(\mathbf{x}) = \begin{pmatrix} \mathbf{C}_{wb,zx} \\ \mathbf{C}_{wb,zy} \end{pmatrix} = \begin{pmatrix} -\sin\left(\mathrm{pitch}\right) \\ \cos\left(\mathrm{pitch}\right) \sin\left(\mathrm{roll}\right) \end{pmatrix}
\qquad
\mathbf{z} = \begin{pmatrix} 0 \\ 0 \end{pmatrix}
```

The columns of $`\mathbf{C}_{wb}`$ are the axes of the robot in the world, and the last row says how far each of them points
up. For the forward and the left axis that should be about zero. No roll or pitch has to be computed, and none can
jump. The noise of 0.04 is how much the ground really varies, about 2 degrees.

**Message:** none.

## Magnetometer

Measures the magnetic field of the earth, and so tells where north is.

```py
# sensors/magnetometer.py
class Magnetometer(Sensor):
    dim = 3
    noise = 0.02
    bias = Vector(3, drift=1e-4)

    @staticmethod
    def h(
        x: State, C_bs: Array3x3, bias: Array3, field_w: ArrayLike = (0.0, 1.0, 0.0)
    ) -> Array3:
        return C_bs.T @ (x.C_wb.T @ field_w + bias)  # the bias turns with the robot, so it is in b
    ...
```

```math
h(\mathbf{x}) = \mathbf{C}_{bs}^\top \left(\mathbf{C}_{wb}^\top \mathbf{m}_w + \mathbf{b}_b\right)
\qquad
\mathbf{m}_w = \frac{\mathbf{B}_w}{\left\lVert \mathbf{B}_w \right\rVert}
```

- $`\mathbf{B}_w`$ is `field`, the field of the earth at this place as east, north and up. Only its direction $`\mathbf{m}_w`$
  matters, so the rest of the class divides `field` and every message by $`\left\lVert \mathbf{B}_w \right\rVert`$.
  $`\mathbf{C}_{wb}^\top \mathbf{m}_w`$ is the direction as seen from the robot.
- $`\mathbf{b}_b`$ is the field of the robot itself, of its motors and its iron. It turns with the robot, so it is added
  after $`\mathbf{C}_{wb}^\top`$. That one difference lets the filter tell both apart as soon as the robot turns.
- With `bias=0.05` it is part of the state, about 5 percent of the earth's field at the start, and may drift slowly.
  Without, $`\mathbf{b}_b`$ is zero. That is right for a device that was calibrated on the robot.

**Message:** the field along x, y and z of the sensor, in the same unit as `field`.

## Compass

A device that has already computed a heading.

```py
# sensors/compass.py
class Compass(Sensor):
    dim = 2
    noise = 0.02
    bias = Vector(1, drift=1e-5)

    @staticmethod
    def h(x: State, bias: Array1) -> Array2:
        angle = x.yaw + bias[0]
        return np.array([np.cos(angle), np.sin(angle)])  # so there is no jump at 180 degrees
    ...
    def read(
        self, value: ArrayLike, covariance: ArrayLike | None = None
    ) -> tuple[ArrayM, ArrayMxM] | None:
        if covariance is not None:
            covariance = np.eye(2) * float(np.ravel(covariance)[0])
        angle = float(np.ravel(value)[0])
        return super().read([np.cos(angle), np.sin(angle)], covariance)
```

```math
h(\mathbf{x}) = \begin{pmatrix} \cos\left(\psi + b\right) \\ \sin\left(\psi + b\right) \end{pmatrix}
\qquad
\mathbf{z} = \begin{pmatrix} \cos z_\psi \\ \sin z_\psi \end{pmatrix}
```

The state has $`\boxminus`$ for its angles, but a measurement is a plain vector, and the filter computes
$`\mathbf{z} - h(\mathbf{x})`$ with an ordinary minus. So the measured heading $`z_\psi`$ becomes a point on the unit
circle in `read`, where 179 and -179 degrees are neighbours. For small errors the distance of two such points is the angle
between them, so the noise stays what it was. $`b`$ is a constant error, for example of a few degrees with
`bias_deg=3`.

**Message:** the heading in radians, from east to the left. A nautical compass counts from north to the right:
`np.radians(90 - degrees)`.

## IMU

The exception. An IMU measures the turn rate $`\boldsymbol{\omega}_{m,b}`$ and the acceleration $`\mathbf{a}_{m,b}`$ a hundred
times per second or more, and undrift does not correct the state with them but moves it forward. So its formula goes
the other way: it gets what was measured, and returns it `without_errors`.

```py
# sensors/imu.py
class IMU(InertialUnit):
    gyro_noise = 2e-4
    accel_noise = 1.5e-3
    gyro_bias = Vector(3, start=2e-3, drift=1e-5)
    accel_bias = Vector(3, start=5e-2, drift=1e-4)
    gyro_scale = Vector(3, drift=1e-6)
    accel_scale = Vector(3, drift=1e-6)
    gyro_tilt = Vector(3, drift=1e-7)

    @staticmethod
    def without_errors(
        gyro_b: Array3,
        accel_b: Array3,
        gyro_bias: Array3,
        accel_bias: Array3,
        gyro_scale: Array3,
        accel_scale: Array3,
        gyro_tilt: Array3,
    ) -> tuple[Array3, Array3]:
        turn_rate_b = so3_exp(gyro_tilt).T @ ((gyro_b - gyro_bias) / (1 + gyro_scale))
        return turn_rate_b, (accel_b - accel_bias) / (1 + accel_scale)
```

```math
\boldsymbol{\omega}_b = \exp\left(\left[\boldsymbol{\theta}_\omega\right]_\times\right)^\top \frac{\boldsymbol{\omega}_{m,b} - \mathbf{b}_\omega}{1 + \mathbf{s}_\omega}
\qquad
\mathbf{a}_b = \frac{\mathbf{a}_{m,b} - \mathbf{b}_a}{1 + \mathbf{s}_a}
```

undrift has already turned the reading from the axes of the device into those of the robot, so everything here is in b, the
errors as well. They are declared as for every other sensor. The two biases have a `start` in the class, so they are
switched on, because every IMU has them. The others are off, until you give them a size:

- `gyro_scale=0.01` and `accel_scale=0.01`: each axis may show about 1 percent too much or too little.
- `gyro_tilt=0.02`: the axes of the gyro may be turned by about 0.02 radians, 1 degree, against those of the
  accelerometer.

How the whole IMU is mounted is not among them. Its axes are what tells the filter how the robot is turned, so if they
were unknown as well, there would be nothing left to compare them with. A wrong `rpy_deg` shows up in the other
sensors: a DVL, for example, finds its own `tilt` relative to the IMU.

All these errors only show when the robot turns and accelerates in many ways, and when precise sensors such as RTK GPS
tell the truth. Otherwise leave them off.

What moves the state is the function $`f`$ of the [system model](3-filter.md#the-underlying-dynamic-system-model) that
every filter uses. The reading of the IMU, $`\mathbf{u}`$, is given to the motion when it is made, so in the code only
$`\mathbf{x}`$ is left as an argument:

```py
# motion.py
class StrapdownMotion(Motion):
    ...
    def __call__(self, x: State) -> State:
        return self._move(x, *x.layout.imu.corrected(x, self.gyro_b, self.accel_b))

    def _move(self, x: State, turn_rate_b: np.ndarray, accel_b: np.ndarray) -> State:
        dt = self.dt
        a_w = times(x.C_wb, accel_b) + GRAVITY_W
        vector = x.vector.copy()
        vector[..., 0:3] += a_w * dt
        vector[..., 3:6] += x["velocity_w"] * dt + 0.5 * a_w * dt**2
        C_wb = x.C_wb @ so3_exp(turn_rate_b * dt)
        return State(C_wb, self._faded(vector), x.layout, self.gyro_b, x.origin_b)
```

```math
f(\mathbf{x}) = \begin{pmatrix} \mathbf{C}_{wb} \exp\left(\left[\boldsymbol{\omega}_b \, \Delta t\right]_\times\right) \\ \mathbf{v}_w + \mathbf{a}_w \, \Delta t \\ \mathbf{p}_w + \mathbf{v}_w \, \Delta t + \tfrac{1}{2} \, \mathbf{a}_w \, \Delta t^2 \\ \mathbf{b} \end{pmatrix}
\qquad
\mathbf{a}_w = \mathbf{C}_{wb} \, \mathbf{a}_b + \mathbf{g}_w
```

- `corrected` calls `without_errors` with the reading and the errors in the state.
- `a_w`: the acceleration without its errors, turned into the world, plus gravity. At rest an accelerometer shows 9.81
  upwards, and the sum is zero.
- The velocity grows by $`\mathbf{a}_w \Delta t`$, the position by the way that belongs to it.
- `C_wb`: the robot turns by the angle that the gyro has measured. The turn is on the right of $`\mathbf{C}_{wb}`$, because the
  gyro measures in the axes of the robot.
- `_faded` lets errors such as the `offset` of a GPS slowly go to zero. The biases stay.

Again a matrix is needed, and again it follows from the function. Only the minus is now $`\boxminus`$, because $`f`$ gives a
state and not a plain vector:

```math
\mathbf{F} = \left. \frac{\partial \, \left(f\left(\mathbf{x} \boxplus \boldsymbol{\delta}\right) \boxminus f(\mathbf{x})\right)}{\partial \boldsymbol{\delta}} \right|_{\boldsymbol{\delta} = \mathbf{0}}
```

This one is written by hand in [motion.py](../src/undrift/motion.py), and a test compares it with the formula above.
What a filter does with $`\mathbf{F}`$ and $`\mathbf{H}`$ is the topic of the [next tutorial](3-filter.md).

**Message:** turn rate around x, y and z in rad/s, then acceleration in m/s². Several IMUs are averaged into one,
with one common set of errors in the axes of the robot. They have to be of the same type.

Your own IMU is a class, too, derived from `InertialUnit` instead of `Sensor`. One whose temperature
changes the bias of the gyro quickly, and whose accelerometer is known to be good:

```python
from undrift import InertialUnit, Vector
from undrift.arrays import Array3


class WarmIMU(InertialUnit):
    gyro_noise = 2e-4
    accel_noise = 1e-3
    gyro_bias = Vector(3, start=5e-3, drift=1e-3)

    @staticmethod
    def without_errors(
        gyro_b: Array3, accel_b: Array3, gyro_bias: Array3
    ) -> tuple[Array3, Array3]:
        return gyro_b - gyro_bias, accel_b


robot = Robot(WarmIMU("/imu", at=(0, 0, 0)), GPS("/fix", at=(0.6, 0.0, 0.8)))
```

## Make your own

Now one that undrift does not know: a radio beacon that tells how far away it is.

```math
h(\mathbf{x}) = \left\lVert \mathbf{p}_w - \mathbf{p}_{\mathrm{beacon},w} \right\rVert
```

```python
from undrift import Sensor, State

BEACON_W = np.array([20.0, 5.0, 1.0])  # east, north, up, in metres


class Distance(Sensor):
    dim = 1
    noise = 0.1

    @staticmethod
    def h(x: State) -> float:
        return np.linalg.norm(x.position_w() - BEACON_W)
```

That is all: how many values, how noisy, and the formula. The types are for whoever reads it. undrift does not need them,
so you can leave them out.

### Try it without hardware

Take a vehicle with only an IMU and GPS, and let the GPS fail for 20 seconds:

```python
from undrift import sim

truth = sim.rover_drive(60)
start = sim.uncertain_start(truth)


def largest_error(robot: Robot) -> float:
    """Largest error in metres while there is no GPS."""
    rates = {"/fix": 1, "/beacon": 5, "/other_beacon": 5}  # measurements per second
    gps_works = {"/fix": lambda t, x: not 30 < t < 50}
    messages = sim.record(robot, truth, rates, available=gps_works)
    track = robot.run(messages, start)
    without_gps = (track.t > 30) & (track.t < 50)
    return sim.position_error(track, truth)[without_gps].max()


def vehicle() -> Robot:
    return Robot(IMU("/imu", at=(0.4, 0.0, 0.3)), GPS("/fix", at=(0.6, 0.0, 0.8)))


print(f"IMU and GPS:    {largest_error(vehicle()):.1f} m")

with_beacon = vehicle().add(Distance("/beacon"))
print(f"with a beacon:  {largest_error(with_beacon):.1f} m")
```

`Distance("/beacon")` makes a sensor that listens to the topic `/beacon`. The result:

```
IMU and GPS:    16.7 m
with a beacon:  3.4 m
```

One distance puts the robot on a circle, but not on a point. A second beacon helps. An argument with a default is a
setting, so one class is enough for any number of beacons:

```python
class DistanceTo(Sensor):
    dim = 1
    noise = 0.1

    @staticmethod
    def h(x: State, place_w: Array3 = BEACON_W) -> float:
        return np.linalg.norm(x.position_w() - place_w)


with_two = with_beacon.add(DistanceTo("/other_beacon", place_w=(-30.0, 60.0, 2.0)))
print(f"with two:       {largest_error(with_two):.1f} m")
```

```
with two:       0.7 m
```

### Look at the equations

```python
print(with_beacon.explain(start))
```

Among others, this prints what undrift has made of your `h`, with its derivative **H**:

```
Distance: /beacon
-----------------
    d = p_w - BEACON_W
    h(x) = ‖d‖
    H[p_w] = dᵀ/‖d‖
    R = 0.1²
```

This is the Jacobian from above, for your sensor:
$`\mathbf{H}_{\mathbf{p}_w} = \mathbf{d}^\top / \left\lVert \mathbf{d} \right\rVert`$. If this is not what you meant, you
have found a mistake before the robot has.

### What a sensor can use

| In `x` | Meaning |
|---|---|
| `x.position_w()` | position of the robot in the world: east, north, up |
| `x.velocity_w()` | velocity of the robot in the world |
| `x.C_wb` | matrix that turns from b to w. `x.C_wb.T @ v_w` turns a vector of the world into the axes of the robot |
| `x.yaw` | heading in radians, from east to the left |
| `x.angular_velocity_b` | turn rate in the axes of the robot |
| `x.position_w(at)` | position in the world of a point on the robot, given as (forward, left, up) |
| `x.velocity_w(at)`, `x.velocity_b(at)` | velocity of that point, in the axes of the world or of the robot |

And these are the arguments that `h` can ask for, besides `x`:

| Argument | Meaning |
|---|---|
| `at` | mounting position. Comes from `at=` when the sensor is made, or from TF |
| `C_bs` | matrix that turns from s to b. Comes from `rpy_deg=`, or from TF. `C_bs.T @ v_b` turns a vector of the robot into the axes of the sensor |
| the name of a `Vector` in the class | an error that the filter estimates, or zero if it is switched off |
| any other name, with a default | a setting |

If names do not fit together, undrift says so as soon as the class is defined, also if `@staticmethod` is missing.

### Three things that real sensors do

**They are not in the middle of the robot.** Ask for the point where the sensor is:

```python
class DistanceOfAntenna(Sensor):
    dim = 1
    noise = 0.1

    @staticmethod
    def h(x: State, at: Array3) -> float:
        return np.linalg.norm(x.position_w(at) - BEACON_W)


DistanceOfAntenna("/beacon", at=(0.5, 0.0, 1.2))
```

**They have errors that stay.** Name the error in the class, and use it in `h`. Here the distance may always
be too long or too short:

```python
from undrift.arrays import Array1, Array2


class DistanceWithOffset(Sensor):
    dim = 1
    noise = 0.1
    offset = Vector(1, drift=0.001)

    @staticmethod
    def h(x: State, offset: Array1) -> Array1:
        return np.linalg.norm(x.position_w() - BEACON_W) + offset


DistanceWithOffset("/beacon")  # without an offset
DistanceWithOffset("/beacon", offset=0.5)  # about half a metre, and undrift finds it along the way
```

When it is switched on, the offset is part of the state, and `x["/beacon offset"]` is its value. `drift` is how much it
wanders: a random walk per square root of second. For errors that come and go use `Vector(1, lasts=60)` instead: always
about equally large, but a different one after a minute. If an error is always there, give it its size in the class,
with `start=0.5`.

**They measure angles.** 179 and -179 degrees are nearly the same, but their difference is not. So use cosine and
sine, in `h` and in the message. This is a camera that sees the beacon to its side:

```python
class Direction(Sensor):
    dim = 2
    noise = 0.05

    @staticmethod
    def h(x: State) -> Array2:
        to_beacon_b = x.C_wb.T @ (BEACON_W - x.position_w())
        angle = np.arctan2(to_beacon_b[1], to_beacon_b[0])
        return np.array([np.cos(angle), np.sin(angle)])
```

### Use it on your robot

Each reading is a message with the time of the measurement, the topic, and the values:

```python
from undrift import Message

message = Message(12.5, "/beacon", [23.4])
```

`robot.run(messages, start)` takes a recording. For a running robot, make an estimator and feed it one by one:

```python
estimator = with_beacon.estimator(start)
for estimate in estimator.process(message):
    print(estimate.t, estimate.x.position_w())
```

(With an IMU there is one estimate for each IMU reading, so this prints nothing yet.) In ROS 2 publish the value as
`std_msgs/Float64`, or [convert any other type](../ros/undrift_ros/README.md#message-types).

## If it does not work

- `print(track.diagnosis())` shows for each sensor how many readings were left out and how large the errors are. Many
  left out: is the noise larger than you said, or is a sign or an axis wrong?
- `track.events` says if a sensor was ignored for a longer time, and why.
- You do not know the noise? Start with a large one. Too much costs a little accuracy, too little does more harm.
- An `if` or a `while` on the state is fine. undrift derives each way through `h` exactly, as soon as a state
  takes it. Only right where two ways meet, the derivative is that of one side.
- Use the functions of NumPy. undrift cannot look into others, such as `math.sqrt`, nor into `int(...)` of the state. The
  sensor still works, but with a numeric derivative, which is slower.

**Next:** [Filters](3-filter.md), or [steer an underwater vehicle](4-underwater.md)
