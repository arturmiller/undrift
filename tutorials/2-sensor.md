# 2. Sensors

In undrift a sensor is one function: what should it measure if the robot is in state $`\mathbf{x}`$? It is the
measurement equation from the textbook, $`\mathbf{z} = h(\mathbf{x}, \mathbf{b}) + \mathbf{n}`$. No Jacobian, no
angles that jump from 180 to -180 degrees, no index into a matrix. This tutorial shows why that is enough. It walks
through the code of all ten sensors that undrift has, with the formulas behind it. At the end you
[make your own](#make-your-own).

All code in the first part is copied from [src/undrift](../src/undrift), only without its docstrings. `...`
marks what is left out.

## Box plus and box minus

The state holds an orientation $`\mathbf{C}`$, a velocity $`\mathbf{v}`$, a position $`\mathbf{p}`$, and whatever else is
estimated, such as the errors $`\mathbf{b}`$ that the sensors bring:

```math
\mathbf{x} = \left(\mathbf{C}, \mathbf{v}, \mathbf{p}, \mathbf{b}\right)
```

An orientation is a rotation matrix. It has nine numbers but only three degrees of freedom, and the sum of two
rotation matrices is not a rotation. So $`\mathbf{x} + \boldsymbol{\delta}`$ makes no sense. Instead, the state has two
operators of its own.

**Box plus** $`\boxplus`$ changes a state by a small vector
$`\boldsymbol{\delta} = \left(\boldsymbol{\theta}, \delta\mathbf{v}, \delta\mathbf{p}, \delta\mathbf{b}\right)`$. **Box
minus** $`\boxminus`$ is the way back: the vector that leads from one state to another.

```py
# state.py
class State:
    ...
    def plus(self, d) -> State:
        E = so3_exp(d[..., :3])
        vector = self.vector + d[..., 3:]
        vector[..., 0:3] = times(E, self["velocity"]) + d[..., 3:6]
        return State(E @ self.rotation, vector, self.layout, self.gyro, self.origin)

    def minus(self, other) -> np.ndarray:
        E = self.rotation @ flip(other.rotation)
        d = np.concatenate([so3_log(E), self.vector - other.vector], axis=-1)
        d[..., 3:6] = self["velocity"] - times(E, other["velocity"])
        return d
```

As a formula, with $`\mathbf{E} = \exp\left(\left[\boldsymbol{\theta}\right]_\times\right)`$ for the turn around
$`\boldsymbol{\theta}`$ by its length:

```math
\mathbf{x} \boxplus \boldsymbol{\delta} = \begin{pmatrix} \mathbf{E} \, \mathbf{C} \\ \mathbf{E} \, \mathbf{v} + \delta\mathbf{v} \\ \mathbf{p} + \delta\mathbf{p} \\ \mathbf{b} + \delta\mathbf{b} \end{pmatrix}
\qquad
\mathbf{x}_2 \boxminus \mathbf{x}_1 = \begin{pmatrix} \log\left(\mathbf{C}_2 \mathbf{C}_1^\top\right) \\ \mathbf{v}_2 - \mathbf{C}_2 \mathbf{C}_1^\top \mathbf{v}_1 \\ \mathbf{p}_2 - \mathbf{p}_1 \\ \mathbf{b}_2 - \mathbf{b}_1 \end{pmatrix}
```

- `E` is $`\mathbf{E}`$, and `rotation` is $`\mathbf{C}`$. They are multiplied, not added, so the result is always a
  rotation again.
- `vector` holds everything but the orientation, with the velocity first. For position and biases, $`\boxplus`$ is an
  ordinary plus. `layout` says what is where, and `origin` is the point of the robot that position and velocity belong
  to.
- `times(E, v)` is $`\mathbf{E} \, \mathbf{v}`$, and `flip` is the transpose. They are there because a `State` can also
  hold many states at once, for the filters that need that. For one state they are `E @ v` and `C.T`.
- The velocity is turned along with the robot. That looks like a detail, and [pays off with the DVL](#dvl).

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

## Why one function is enough

A Kalman filter needs two things from a sensor: the measurement to expect, $`h(\mathbf{x})`$, and the Jacobian
$`\mathbf{H}`$, which says how it changes if the state is slightly different. "Slightly different" is what $`\boxplus`$
means, so $`\mathbf{H}`$ follows from $`h`$:

```math
\mathbf{H} = \left. \frac{\partial \, h\left(\mathbf{x} \boxplus \boldsymbol{\delta}\right)}{\partial \boldsymbol{\delta}} \right|_{\boldsymbol{\delta} = \mathbf{0}}
```

In code, one column for each direction in which the state can change:

```py
# sensors/base.py
class Mounted:
    ...
    def numeric_jacobian(self, x) -> np.ndarray:
        step = 1e-6
        H = np.empty((self.dim, x.dim))
        d = np.zeros(x.dim)
        for i in range(x.dim):
            d[i] = step
            H[:, i] = (self.expected(x.plus(d)) - self.expected(x.plus(-d))) / (2 * step)
            d[i] = 0.0
        return H
```

This works for every sensor, because it uses nothing but `expected`, which is $`h`$, and `plus`. undrift usually does
better: it reads the formula from your code and differentiates that, with the same $`\boxplus`$. The result is exact and
faster, and you can [look at it](#look-at-the-equations).

Here `expected` is what comes out of your function. The physics is in the function, the statistics are in the decorator
above it:

| In a paper | In undrift |
|---|---|
| $`\mathbf{z} = h(\mathbf{x}, \mathbf{b}) + \mathbf{n}`$ | the function, with $`\mathbf{x}`$ and the errors $`\mathbf{b}`$ as arguments |
| $`\mathbf{n} \sim N(\mathbf{0}, \mathbf{R})`$ | `noise` in the decorator, as standard deviation, and `dim`, the number of values |
| $`\mathbf{b}_0 \sim N(\mathbf{0}, \mathbf{P}_0)`$ | `Vector(..., start=...)` in the decorator, or when the sensor is made |
| $`\dot{\mathbf{b}} = \mathbf{n}_b`$ | `Vector(..., drift=...)` in the decorator |

Now the ten sensors that exist.

## GPS

Measures where its antenna is.

```py
# sensors/gps.py
@sensor(dim=3, noise=(0.5, 0.5, 1.0), offset=Vector(3, lasts=60))
def antenna_position(x, at, offset):
    return x.position_at(at) + offset
```

```math
h(\mathbf{x}) = \mathbf{p} + \mathbf{C} \, \mathbf{r} + \mathbf{o}
\qquad
\mathbf{H}_{\mathbf{C}} = -\left[\mathbf{C} \, \mathbf{r}\right]_\times
\qquad
\mathbf{H}_{\mathbf{p}} = \mathbf{I}
```

- $`\mathbf{r}`$ is `at`, the place of the antenna on the robot. $`\mathbf{C} \mathbf{r}`$ turns it into the world, and
  `x.position_at` does both.
- $`\mathbf{H}`$ is not in the code. For a small turn
  $`\mathbf{E} \approx \mathbf{I} + \left[\boldsymbol{\theta}\right]_\times`$, so the antenna moves by
  $`\left[\boldsymbol{\theta}\right]_\times \mathbf{C} \mathbf{r} = -\left[\mathbf{C} \mathbf{r}\right]_\times \boldsymbol{\theta}`$.
  That is $`\mathbf{H}_{\mathbf{C}}`$: an antenna beside the centre also says something about the orientation.
- $`\mathbf{o}`$ is an error that stays for a while. A `Vector` in the decorator is something that the sensor *brings
  into the state*: three more values, which the function gets as an argument of the same name. $`\boxplus`$,
  $`\mathbf{H}`$ and the filter handle them from there. Without the sensor they are gone.
- It is switched off until you ask for it, for example with `GPS("/fix", at=..., offset=5.0)`. Until then it is zero and
  not in the state.
- `@sensor` makes a class. `GPS` is derived from it and only adds that latitude and longitude are turned into metres.

Without the offset there is not much left. Here it is once more, next to the built-in one:

```python
from undrift import sensor


@sensor(dim=3, noise=(0.5, 0.5, 1.0))
def my_gps(x, at):
    return x.position_at(at)


mine = my_gps("/my_fix", at=(0.6, 0.0, 0.8))
built_in = GPS("/fix", at=(0.6, 0.0, 0.8))
print(np.allclose(mine.jacobian(x), built_in.jacobian(x)))  # True
```

**Message:** east, north and up in metres, or latitude, longitude and height with `frame=LocalFrame()`.

## Depth

Measures how far it is below the surface.

```py
# sensors/depth.py
@sensor(dim=1, noise=0.05)
def Depth(x, at):
    return -x.position_at(at)[2:]
```

```math
h(\mathbf{x}) = -\left(\mathbf{p} + \mathbf{C} \, \mathbf{r}\right)_z
```

This is the third row of the GPS, with a minus, because depth counts down and $`z`$ counts up. This is the whole sensor.

**Message:** metres, positive under water.

## Pressure

The same, one step earlier: the device gives the pressure $`P`$ of the water.

```py
# sensors/pressure.py
class Pressure(Depth):
    ...
    def __init__(self, topic, at=None, noise=None, surface=101325.0, density=1025.0):
        super().__init__(topic, at, noise=noise)
        self.surface, self.per_metre = surface, density * 9.80665
        self.R = self.R / self.per_metre**2

    def read(self, value, covariance=None):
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

There is no function of its own, because $`h`$ is that of `Depth`. Only the *message* is converted, in `read`: the pressure $`P_0`$
at the surface is taken off, and the rest is divided by the pressure of one metre of water, `per_metre`. The noise is
divided by the same factor, and as `R` is a variance, by its square.

**Message:** pascal, including the pressure of the air.

## DVL

Sends sound to the sea floor and measures how fast the vehicle moves over it.

```py
# sensors/dvl.py
@sensor(
    dim=3,
    noise=0.02,
    tilt=Vector(3, drift=1e-6),
    scale=Vector(1, drift=2e-5),
    bias=Vector(3, drift=1e-4),
)
def DVL(x, at, mount, tilt, scale, bias):
    velocity = mount.T @ x.velocity_at(at)
    return (1 + scale) * (so3_exp(tilt) @ velocity) + bias
```

Without the errors in the last line, which are zero until you switch them on, this is

```math
h(\mathbf{x}) = \mathbf{M}^\top \left(\mathbf{C}^\top \mathbf{v} + \boldsymbol{\omega} \times \mathbf{r}\right)
\qquad
\boldsymbol{\omega} = \boldsymbol{\omega}_m - \mathbf{b}_\omega
```

Read it from the inside:

1. $`\mathbf{C}^\top \mathbf{v}`$ is the velocity as seen from the robot.
2. $`\boldsymbol{\omega} \times \mathbf{r}`$ is added because a sensor away from the centre also moves when the robot
   turns. The turn rate $`\boldsymbol{\omega}`$ is that of the gyro without its bias. Both steps are `x.velocity_at`.
3. $`\mathbf{M}^\top`$, in code `mount.T`, turns the result into the axes of the sensor, which usually hangs upside
   down (`rpy_deg=(180, 0, 0)`).

And here the choice of $`\boxplus`$ pays off. What happens to $`h`$ if the robot is turned by $`\boldsymbol{\theta}`$?

```math
\left(\mathbf{E} \, \mathbf{C}\right)^\top \left(\mathbf{E} \, \mathbf{v}\right) = \mathbf{C}^\top \mathbf{E}^\top \mathbf{E} \, \mathbf{v} = \mathbf{C}^\top \mathbf{v}
\qquad \Rightarrow \qquad
\mathbf{H}_{\mathbf{C}} = \mathbf{0}
```

Nothing, because the velocity turns along. That is right: a DVL cannot know which way is north. With separate errors
for orientation and velocity, $`\mathbf{H}_{\mathbf{C}}`$ would not be zero, and an EKF would slowly become sure of a
heading that nobody has measured.

The last line has the errors that a DVL can bring, in the order in which they arise:

```math
h(\mathbf{x}, \mathbf{b}) = \left(1 + s\right) \exp\left(\left[\boldsymbol{\theta}\right]_\times\right) h(\mathbf{x}) + \mathbf{b}
```

- `tilt=0.05` switches on $`\boldsymbol{\theta}`$: the device may be mounted wrong by about 0.05 radians, 3 degrees, around
  each axis. It is a small turn, so it uses the same $`\exp`$ as $`\boxplus`$.
- `scale=0.02` switches on $`s`$, for example because the speed of sound is not exactly known.
- `bias=0.05` switches on $`\mathbf{b}`$, about 5 cm/s that are added to every reading.

The DVL cannot find them alone: another sensor has to tell the way, such as GPS, and the vehicle has to move in a way
that shows them. A vehicle that only goes straight ahead cannot tell a tilt around its long axis. So switch on what you
expect, not everything.

**Message:** velocity in m/s along x, y and z of the sensor.

## Wheels

A DVL that only sees forward. With `yaw_rate=True` it also measures the turn rate.

```py
# sensors/wheels.py
@sensor(dim=1, noise=0.03, scale=Vector(1, drift=1e-4))
def wheel_speed(x, at, mount, scale, yaw_rate=False):
    speed = (1 + scale) * (mount.T @ x.velocity_at(at))[:1]
    if not yaw_rate:
        return speed
    return np.append(speed, mount[:, 2] @ x.angular_velocity)


class Wheels(wheel_speed):
    def __init__(self, topic, at=None, rpy_deg=None, noise=None, yaw_rate=False, scale=0.0):
        if yaw_rate:
            self.dim, self.noise = 2, (0.03, 0.02)
        super().__init__(topic, at, rpy_deg, noise, yaw_rate=yaw_rate, scale=scale)
```

```math
h(\mathbf{x}) = \begin{pmatrix} \mathbf{e}_x^\top \, \mathbf{M}^\top \left(\mathbf{C}^\top \mathbf{v} + \boldsymbol{\omega} \times \mathbf{r}\right) \\ \mathbf{e}_z^\top \, \mathbf{M}^\top \boldsymbol{\omega} \end{pmatrix}
```

`[:1]` picks the first value, in the formula $`\mathbf{e}_x^\top`$. The second row is the turn rate around the
vertical axis of the sensor. `yaw_rate` is a *setting*: an argument with a default, which stays the same while the robot
drives. With it there are two values instead of one, each with its own noise, and that is all that the class `Wheels`
adds. The factor $`1 + s`$ of `scale` is left out in the formula.

**Message:** speed in m/s, then the turn rate in rad/s, positive to the left.

## NoSideSlip

A sensor without a device: wheels roll forward, but not sideways and not up.

```py
# sensors/no_side_slip.py
@sensor(dim=2, noise=0.03, every=0.1)
def NoSideSlip(x, at):
    return x.velocity_at(at)[1:]
```

```math
h(\mathbf{x}) = \begin{pmatrix} \mathbf{e}_y^\top \\ \mathbf{e}_z^\top \end{pmatrix} \left(\mathbf{C}^\top \mathbf{v} + \boldsymbol{\omega} \times \mathbf{r}\right)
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
@sensor(dim=2, noise=0.04, every=0.5, gives_level=True)
def FlatGround(x):
    return x.rotation[2, :2]  # the forward and left axes point neither up nor down
```

```math
h(\mathbf{x}) = \begin{pmatrix} \mathbf{C}_{zx} \\ \mathbf{C}_{zy} \end{pmatrix} = \begin{pmatrix} -\sin\left(\mathrm{pitch}\right) \\ \cos\left(\mathrm{pitch}\right) \sin\left(\mathrm{roll}\right) \end{pmatrix}
\qquad
\mathbf{z} = \begin{pmatrix} 0 \\ 0 \end{pmatrix}
```

The columns of $`\mathbf{C}`$ are the axes of the robot in the world, and the last row says how far each of them points
up. For the forward and the left axis that should be about zero. No roll or pitch has to be computed, and none can
jump. The noise of 0.04 is how much the ground really varies, about 2 degrees.

**Message:** none.

## Magnetometer

Measures the magnetic field of the earth, and so tells where north is.

```py
# sensors/magnetometer.py
@sensor(dim=3, noise=0.02, bias=Vector(3, drift=1e-4))
def magnetic_field(x, mount, bias, field=(0.0, 1.0, 0.0)):
    return mount.T @ (x.rotation.T @ field + bias)
```

```math
h(\mathbf{x}) = \mathbf{M}^\top \left(\mathbf{C}^\top \mathbf{m} + \mathbf{b}\right)
\qquad
\mathbf{m} = \frac{\mathbf{B}}{\left\lVert \mathbf{B} \right\rVert}
```

- $`\mathbf{B}`$ is `field`, the field of the earth at this place as east, north and up. Only its direction $`\mathbf{m}`$
  matters, so the class `Magnetometer`, which is derived from this function, divides `field` and every message by
  $`\left\lVert \mathbf{B} \right\rVert`$. $`\mathbf{C}^\top \mathbf{m}`$ is the direction as seen from the robot.
- $`\mathbf{b}`$ is the field of the robot itself, of its motors and its iron. It turns with the robot, so it is added
  after $`\mathbf{C}^\top`$. That one difference lets the filter tell both apart as soon as the robot turns.
- With `bias=0.05` it is part of the state, about 5 percent of the earth's field at the start, and may drift slowly.
  Without, $`\mathbf{b}`$ is zero. That is right for a device that was calibrated on the robot.

**Message:** the field along x, y and z of the sensor, in the same unit as `field`.

## Compass

A device that has already computed a heading.

```py
# sensors/compass.py
@sensor(dim=2, noise=0.02, bias=Vector(1, drift=1e-5))
def heading(x, bias):
    angle = x.yaw + bias[0]
    return np.array([np.cos(angle), np.sin(angle)])  # so there is no jump at 180 degrees


class Compass(heading):
    ...
    def read(self, value, covariance=None):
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

The exception. An IMU measures the turn rate $`\boldsymbol{\omega}_m`$ and the acceleration $`\mathbf{a}_m`$ a hundred
times per second or more, and undrift does not correct the state with them but moves it forward. So its function goes
the other way: it gets what was measured, and takes the errors out.

```py
# sensors/imu.py
@imu(
    gyro_noise=2e-4,
    accel_noise=1.5e-3,
    gyro_bias=Vector(3, start=2e-3, drift=1e-5),
    accel_bias=Vector(3, start=5e-2, drift=1e-4),
    gyro_scale=Vector(3, drift=1e-6),
    accel_scale=Vector(3, drift=1e-6),
    gyro_tilt=Vector(3, drift=1e-7),
)
def IMU(gyro, accel, gyro_bias, accel_bias, gyro_scale, accel_scale, gyro_tilt):
    turn_rate = so3_exp(gyro_tilt).T @ ((gyro - gyro_bias) / (1 + gyro_scale))
    return turn_rate, (accel - accel_bias) / (1 + accel_scale)
```

```math
\boldsymbol{\omega} = \exp\left(\left[\boldsymbol{\theta}_\omega\right]_\times\right)^\top \frac{\boldsymbol{\omega}_m - \mathbf{b}_\omega}{1 + \mathbf{s}_\omega}
\qquad
\mathbf{a}_{\mathrm{true}} = \frac{\mathbf{a}_m - \mathbf{b}_a}{1 + \mathbf{s}_a}
```

The errors are declared as for every other sensor. The two biases have a `start` in the decorator, so they are
switched on, because every IMU has them. The others are off, until you give them a size:

- `gyro_scale=0.01` and `accel_scale=0.01`: each axis may show about 1 percent too much or too little.
- `gyro_tilt=0.02`: the axes of the gyro may be turned by about 0.02 radians, 1 degree, against those of the
  accelerometer.

How the whole IMU is mounted is not among them. Its axes are what tells the filter how the robot is turned, so if they
were unknown as well, there would be nothing left to compare them with. A wrong `rpy_deg` shows up in the other
sensors: a DVL, for example, finds its own `tilt` relative to the IMU.

All these errors only show when the robot turns and accelerates in many ways, and when precise sensors such as RTK GPS
tell the truth. Otherwise leave them off.

What moves the state is a function $`f`$ from one state to the next:

```py
# motion.py
class StrapdownMotion(_Motion):
    ...
    def __call__(self, x):
        return self._move(x, *x.layout.imu.corrected(x, self.gyro, self.accel))

    def _move(self, x, turn_rate, accel):
        dt = self.dt
        a = times(x.rotation, accel) + GRAVITY
        vector = x.vector.copy()
        vector[..., 0:3] += a * dt
        vector[..., 3:6] += x["velocity"] * dt + 0.5 * a * dt**2
        C = x.rotation @ so3_exp(turn_rate * dt)
        return State(C, self._faded(vector), x.layout, self.gyro, x.origin)
```

```math
f(\mathbf{x}) = \begin{pmatrix} \mathbf{C} \exp\left(\left[\boldsymbol{\omega} \, \Delta t\right]_\times\right) \\ \mathbf{v} + \mathbf{a} \, \Delta t \\ \mathbf{p} + \mathbf{v} \, \Delta t + \tfrac{1}{2} \, \mathbf{a} \, \Delta t^2 \\ \mathbf{b} \end{pmatrix}
\qquad
\mathbf{a} = \mathbf{C} \, \mathbf{a}_{\mathrm{true}} + \mathbf{g}
```

- `corrected` calls the function of the IMU with the reading and the errors in the state.
- `a`: the acceleration without its errors, turned into the world, plus gravity. At rest an accelerometer shows 9.81
  upwards, and the sum is zero.
- The velocity grows by $`\mathbf{a} \Delta t`$, the position by the way that belongs to it.
- `C`: the robot turns by the angle that the gyro has measured. The turn is on the right of $`\mathbf{C}`$, because the
  gyro measures in the axes of the robot.
- `_faded` lets errors such as the `offset` of a GPS slowly go to zero. The biases stay.

Again a matrix is needed, and again it follows from the function, now with both operators:

```math
\mathbf{F} = \left. \frac{\partial \, \left(f\left(\mathbf{x} \boxplus \boldsymbol{\delta}\right) \boxminus f(\mathbf{x})\right)}{\partial \boldsymbol{\delta}} \right|_{\boldsymbol{\delta} = \mathbf{0}}
```

This one is written by hand in [motion.py](../src/undrift/motion.py), and a test compares it with the formula above.
What a filter does with $`\mathbf{F}`$ and $`\mathbf{H}`$ is the topic of the [next tutorial](3-filter.md).

**Message:** turn rate around x, y and z in rad/s, then acceleration in m/s². Several IMUs are averaged into one,
with one common set of errors in the axes of the robot. They have to be of the same type.

Your own IMU is a function, too, with `@imu` instead of `@sensor`. One whose temperature changes the bias of the gyro
quickly, and whose accelerometer is known to be good:

```python
from undrift import Vector, imu


@imu(gyro_noise=2e-4, accel_noise=1e-3, gyro_bias=Vector(3, start=5e-3, drift=1e-3))
def warm_imu(gyro, accel, gyro_bias):
    return gyro - gyro_bias, accel


robot = Robot(warm_imu("/imu", at=(0, 0, 0)), GPS("/fix", at=(0.6, 0.0, 0.8)))
```

## Make your own

Now one that undrift does not know: a radio beacon that tells how far away it is.

```math
h(\mathbf{x}) = \left\lVert \mathbf{p} - \mathbf{p}_{\mathrm{beacon}} \right\rVert
```

```python
BEACON = np.array([20.0, 5.0, 1.0])  # east, north, up, in metres


@sensor(dim=1, noise=0.1)
def distance(x):
    return np.linalg.norm(x.position - BEACON)
```

That is all. The function is the formula.

### Try it without hardware

Take a vehicle with only an IMU and GPS, and let the GPS fail for 20 seconds:

```python
from undrift import sim

truth = sim.rover_drive(60)
start = sim.uncertain_start(truth)


def largest_error(robot):
    """Largest error in metres while there is no GPS."""
    rates = {"/fix": 1, "/beacon": 5, "/other_beacon": 5}  # measurements per second
    gps_works = {"/fix": lambda t, x: not 30 < t < 50}
    messages = sim.record(robot, truth, rates, available=gps_works)
    track = robot.run(messages, start)
    without_gps = (track.t > 30) & (track.t < 50)
    return sim.position_error(track, truth)[without_gps].max()


def vehicle():
    return Robot(IMU("/imu", at=(0.4, 0.0, 0.3)), GPS("/fix", at=(0.6, 0.0, 0.8)))


print(f"IMU and GPS:    {largest_error(vehicle()):.1f} m")

with_beacon = vehicle().add(distance("/beacon"))
print(f"with a beacon:  {largest_error(with_beacon):.1f} m")
```

`distance("/beacon")` makes a sensor that listens to the topic `/beacon`. The result:

```
IMU and GPS:    15.1 m
with a beacon:  3.7 m
```

One distance puts the robot on a circle, but not on a point. A second beacon helps. An argument with a default is a
setting, so one function is enough for any number of beacons:

```python
@sensor(dim=1, noise=0.1)
def distance_to(x, place=BEACON):
    return np.linalg.norm(x.position - place)


with_two = with_beacon.add(distance_to("/other_beacon", place=(-30.0, 60.0, 2.0)))
print(f"with two:       {largest_error(with_two):.1f} m")
```

```
with two:       0.7 m
```

### Look at the equations

```python
print(with_beacon.explain(start))
```

Among others, this prints what undrift has made of your function, with its derivative **H**:

```
distance: /beacon
-----------------
    d = p - BEACON
    h(x) = ‖d‖
    H[p] = dᵀ/‖d‖
    R = 0.1²
```

This is the Jacobian from above, for your sensor:
$`\mathbf{H}_{\mathbf{p}} = \mathbf{d}^\top / \left\lVert \mathbf{d} \right\rVert`$. If this is not what you meant, you
have found a mistake before the robot has.

### What a sensor can use

| In `x` | Meaning |
|---|---|
| `x.position` | position of the robot in the world: east, north, up |
| `x.velocity` | velocity in the world |
| `x.rotation` | matrix from the robot to the world. `x.rotation.T @ v` turns a world vector into the robot |
| `x.yaw` | heading in radians, from east to the left |
| `x.angular_velocity` | turn rate of the robot, in the robot |
| `x.position_at(point)` | position of a point on the robot, given as (forward, left, up) |
| `x.velocity_at(point)` | velocity of that point, in the robot |

And these are the arguments that the function can ask for, besides `x`:

| Argument | Meaning |
|---|---|
| `at` | mounting position. Comes from `at=` when the sensor is made, or from TF |
| `mount` | matrix from the sensor to the robot. Comes from `rpy_deg=`, or from TF. `mount.T @ v` turns a vector of the robot into the sensor |
| the name of a `Vector` in the decorator | an error that the filter estimates, or zero if it is switched off |
| any other name, with a default | a setting |

If names do not fit together, undrift says so as soon as the function is defined.

### Three things that real sensors do

**They are not in the middle of the robot.** Ask for the point where the sensor is:

```python
@sensor(dim=1, noise=0.1)
def distance_of_antenna(x, at):
    return np.linalg.norm(x.position_at(at) - BEACON)


distance_of_antenna("/beacon", at=(0.5, 0.0, 1.2))
```

**They have errors that stay.** Name the error in the decorator, and use it in the function. Here the distance may always
be too long or too short:

```python
from undrift import Vector


@sensor(dim=1, noise=0.1, offset=Vector(1, drift=0.001))
def distance_with_offset(x, offset):
    return np.linalg.norm(x.position - BEACON) + offset


distance_with_offset("/beacon")  # without an offset
distance_with_offset("/beacon", offset=0.5)  # about half a metre, and undrift finds it along the way
```

When it is switched on, the offset is part of the state, and `x["/beacon offset"]` is its value. `drift` is how much it
wanders: a random walk per square root of second. For errors that come and go use `Vector(1, lasts=60)` instead: always
about equally large, but a different one after a minute. If an error is always there, give it its size in the decorator,
with `start=0.5`.

**They measure angles.** 179 and -179 degrees are nearly the same, but their difference is not. So use cosine and
sine, in the function and in the message. This is a camera that sees the beacon to its side:

```python
@sensor(dim=2, noise=0.05)
def direction(x):
    to_beacon = x.rotation.T @ (BEACON - x.position)
    angle = np.arctan2(to_beacon[1], to_beacon[0])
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
    print(estimate.t, estimate.x.position)
```

(With an IMU there is one estimate for each IMU reading, so this prints nothing yet.) In ROS 2 publish the value as
`std_msgs/Float64`, or [convert any other type](../ros/undrift_ros/README.md#message-types).

## If it does not work

- `print(track.diagnosis())` shows for each sensor how many readings were left out and how large the errors are. Many
  left out: is the noise larger than you said, or is a sign or an axis wrong?
- `track.events` says if a sensor was ignored for a longer time, and why.
- You do not know the noise? Start with a large one. Too much costs a little accuracy, too little does more harm.
- An `if` or a `while` on the state is fine. undrift derives each way through your function exactly, as soon as a state
  takes it. Only right where two ways meet, the derivative is that of one side.
- Use the functions of NumPy. undrift cannot look into others, such as `math.sqrt`, nor into `int(...)` of the state. The
  sensor still works, but with a numeric derivative, which is slower.

**Next:** [Filters](3-filter.md), or [steer an underwater vehicle](4-underwater.md)
