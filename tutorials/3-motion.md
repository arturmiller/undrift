# 3. Motion

Sensors say where the robot is now. Between two measurements the filter needs something else: where will the robot be in a
moment? In undrift that is a small class with one formula, `f`: the state after a short time $`\Delta t`$, if it is
$`\mathbf{x}`$ now. No Jacobian, no index into a matrix, just as with [sensors](2-sensor.md).

With an IMU you never have to think about it. Without one, it is worth a look: undrift then assumes that the robot carries on
as before, which is only a guess. If you know what the motors are doing, you know better. This tutorial shows the two
motions that undrift has, with the formulas behind them. At the end you [make your own](#make-your-own).

The code in the first part is copied from [src/undrift](../src/undrift), without its docstrings. `...` marks what
is left out. The names of the types are [those of the sensors](2-sensor.md).

## From one state to the next

This is the first line of the model that every filter uses:

```math
\mathbf{x}_k = f\left(\mathbf{x}_{k-1}, \mathbf{u}_k, \Delta t\right) \boxplus \mathbf{w}_k
\qquad
\mathbf{w}_k \sim N\left(\mathbf{0}, \mathbf{Q}_k\right)
```

$`\mathbf{u}`$ is the *input*: what is known about the motion, such as a reading of the IMU or a command to the motors.
$`\mathbf{w}`$ is what $`f`$ does not know. A filter needs three things from it:

- $`f`$ itself, to move the guess,
- its derivative $`\mathbf{F}`$, to move the uncertainty,
- $`\mathbf{Q}`$, which says how much uncertainty is added on the way.

$`\mathbf{F}`$ asks: if the guess is off by a small $`\boldsymbol{\delta}`$ before the motion, how far off is it afterwards?
[Box plus](2-sensor.md#box-plus-and-box-minus) makes the error. And because $`f`$ gives a state and not a plain vector, it
takes a $`\boxminus`$ to measure what has become of it:

```math
\mathbf{F} = \left. \frac{\partial \, \left(f\left(\mathbf{x} \boxplus \boldsymbol{\delta}\right) \boxminus f(\mathbf{x})\right)}{\partial \boldsymbol{\delta}} \right|_{\boldsymbol{\delta} = \mathbf{0}}
```

So $`\mathbf{F}`$ follows from $`f`$ as $`\mathbf{H}`$ does from $`h`$, and undrift derives it from your code in the same way. If
it cannot read the code, a numeric derivative takes over.

## With an IMU

An IMU measures how the robot moves, whatever moves it. Its reading is the input $`\mathbf{u}`$: the turn rate
$`\boldsymbol{\omega}_{m,b}`$ and the acceleration $`\mathbf{a}_{m,b}`$. In the code it is given to the motion when that is made, so only
$`\mathbf{x}`$ is left as an argument:

```py
# motion.py
class StrapdownMotion(MotionStep):
    ...
    def __call__(self, x: State) -> State:
        return self._move(x, *x.layout.imu.corrected(x, self.gyro_b, self.accel_b))

    def _move(self, x: State, turn_rate_b: np.ndarray, accel_b: np.ndarray) -> State:
        dt = self.dt
        halfway = x.C_wb @ so3_exp(0.5 * turn_rate_b * dt)
        a_w = times(halfway, accel_b) + GRAVITY_W
        vector = x.vector.copy()
        vector[..., 0:3] += a_w * dt
        vector[..., 3:6] += x["velocity_w"] * dt + 0.5 * a_w * dt**2
        C_wb = x.C_wb @ so3_exp(turn_rate_b * dt)
        return State(C_wb, self._faded(vector), x.layout, self.gyro_b, x.origin_b)
```

```math
f(\mathbf{x}) = \begin{pmatrix} \mathbf{C}_{wb} \exp\left(\left[\boldsymbol{\omega}_b \, \Delta t\right]_\times\right) \\ \mathbf{v}_w + \mathbf{a}_w \, \Delta t \\ \mathbf{p}_w + \mathbf{v}_w \, \Delta t + \tfrac{1}{2} \, \mathbf{a}_w \, \Delta t^2 \\ \mathbf{b} \end{pmatrix}
\qquad
\mathbf{a}_w = \mathbf{C}_{wb} \exp\left(\left[\tfrac{1}{2} \, \boldsymbol{\omega}_b \, \Delta t\right]_\times\right) \mathbf{a}_b + \mathbf{g}_w
```

- `corrected` calls [`without_errors`](2-sensor.md#imu) of the IMU, with the reading and the errors in the state.
- `a_w`: the acceleration without its errors, turned into the world, plus gravity. At rest an accelerometer shows 9.81
  upwards, and the sum is zero.
- `halfway`: the robot turns while it accelerates, so the attitude in the middle of the step counts.
- The velocity grows by $`\mathbf{a}_w \Delta t`$, the position by the way that belongs to it.
- `C_wb`: the robot turns by the angle that the gyro has measured. The turn is on the right of $`\mathbf{C}_{wb}`$, because the
  gyro measures in the axes of the robot.
- `_faded` lets errors such as the `offset` of a GPS slowly go to zero. The biases stay.

This one runs hundreds of times per second, so its $`\mathbf{F}`$ is written by hand in
[motion.py](../src/undrift/motion.py), and a test compares it with the formula above.

## Coasting

Without an IMU nothing tells how the robot moves. Then the best guess is: on as before. The turn rate
$`\boldsymbol{\omega}_b`$ becomes a part of the state, and this is the whole formula:

```py
# motion.py
class Coasting(Motion):
    ...
    @staticmethod
    def f(x: State, dt: float) -> State:
        return x.driven(x.angular_velocity_b, x.velocity_b(), dt)
```

`driven` is a function of the state that does the integration: where is the robot after `dt` seconds if it turns and
drives like this?

```py
# state.py
class State(BaseState):
    ...
    def driven(self, turn_rate_b: ArrayLike, velocity_b: ArrayLike, dt: float) -> State:
        turn_rate_b, velocity_b = _vector(turn_rate_b), _vector(velocity_b)
        C_wb = self.C_wb @ so3_exp(turn_rate_b * dt)
        before, after = self.C_wb @ velocity_b, C_wb @ velocity_b
        return self.replace(
            C_wb=C_wb,
            velocity_w=after,
            position_w=self["position_w"] + 0.5 * (before + after) * dt,
            angular_velocity_b=turn_rate_b,
        )
```

```math
f(\mathbf{x}) = \begin{pmatrix} \mathbf{C}'_{wb} \\ \mathbf{C}'_{wb} \, \mathbf{v}_b \\ \mathbf{p}_w + \tfrac{1}{2} \left(\mathbf{C}_{wb} + \mathbf{C}'_{wb}\right) \mathbf{v}_b \, \Delta t \\ \boldsymbol{\omega}_b \\ \mathbf{b} \end{pmatrix}
\qquad
\mathbf{C}'_{wb} = \mathbf{C}_{wb} \exp\left(\left[\boldsymbol{\omega}_b \, \Delta t\right]_\times\right)
\qquad
\mathbf{v}_b = \mathbf{C}_{wb}^\top \, \mathbf{v}_w
```

The speed is constant *as seen from the robot*. If it drives forward and turns, it goes around a curve, and does not slide on
in the old direction.

`replace` gives the same state with some parts changed. What is not named stays as it is, here $`\mathbf{b}`$.

## What the formula does not know

Real robots brake, slip, and are pushed by the wind. That is the noise $`\mathbf{w}`$, and it stands above the formula in the
class:

| In a paper | In undrift |
|---|---|
| $`\mathbf{x}_k = f(\mathbf{x}_{k-1}, \mathbf{u}_k, \Delta t) \boxplus \mathbf{w}_k`$ | `f`, with $`\mathbf{x}`$, $`\mathbf{u}`$ and $`\Delta t`$ as arguments |
| the size of $`\mathbf{u}`$ | `dim = ...`, or nothing if there is no input |
| $`\mathbf{Q}`$, from the noise of $`\mathbf{u}`$ | `noise = ...`, one number, or one for each value of $`\mathbf{u}`$ |
| $`\mathbf{Q}`$, from changes of the speed | `accel_noise = ...`, in m/s² |
| $`\mathbf{Q}`$, from changes of the turn rate | `turn_noise = ...`, in rad/s² |
| $`\mathbf{Q}`$, from slow changes of what is estimated | `drift` of each `Vector` |

undrift makes the matrix from these numbers:

```math
\mathbf{Q} = \mathbf{G} \, \frac{\boldsymbol{\Sigma}_u}{\Delta t} \, \mathbf{G}^\top + \mathbf{Q}_{\mathrm{motion}}
\qquad
\mathbf{G} = \frac{\partial f}{\partial \mathbf{u}}
```

$`\boldsymbol{\Sigma}_u`$ has the squares of `noise` on its diagonal. $`\mathbf{G}`$ says what an error of the input does to the state,
and comes from your code like $`\mathbf{F}`$. $`\mathbf{Q}_{\mathrm{motion}}`$ is made of the other three, together with what a changed speed
does to the position.

All of them are *per square root of hertz*, as in the datasheet of an IMU. That sounds odd, but has a good reason: the result does not
depend on how often a message comes. If each message is off by 0.1 and there are 10 per second, it is
$`0.1 / \sqrt{10} \approx 0.03`$.

`Coasting` has no input, so only two numbers count. `Robot(..., motion=Coasting(accel_noise=2.0))` is for a robot that
changes its speed more quickly than the usual 0.5.

## Make your own

A small rover has a GPS and a compass, but no IMU. Its computer knows which speed and which turn rate it has told the
wheels. That is the input, and `driven` does the rest:

```python
import numpy as np

from undrift import Motion, State
from undrift.arrays import Array1, Array2


class Commands(Motion):
    dim = 2  # number of values in u
    noise = (0.03, 0.02)

    @staticmethod
    def f(x: State, u: Array2, dt: float) -> State:
        speed, turn_rate = u
        roll_rate, pitch_rate, _ = x.angular_velocity_b
        return x.driven(
            np.array([roll_rate, pitch_rate, turn_rate]), np.array([speed, 0, 0]), dt
        )
```

The commands say how the rover turns on the ground, but not how it tilts on a bump. So the turn rates for roll and pitch are
taken from the state, where the filter estimates them. Zeros in their place would say that the ground is perfectly flat. The filter would
believe it, and become far too sure of itself.

### Try it without hardware

The simulated rover drives for a minute, and the GPS fails for 20 seconds:

```python
from undrift import GPS, Compass, FlatGround, Message, NoSideSlip, Robot, sim

truth = sim.rover_drive(60)
start = sim.uncertain_start(truth)


def rover(motion: Motion | None = None) -> Robot:
    return Robot(
        GPS("/fix", at=(0.6, 0.0, 0.8)),
        Compass("/compass"),
        NoSideSlip(at=(0, 0, 0)),
        FlatGround(),
        motion=motion,
    )


rates = {"/fix": 1, "/compass": 5}  # measurements per second
gps_works = {"/fix": lambda t, x: not 30 < t < 50}
measured = sim.record(rover(), truth, rates, available=gps_works)
```

The simulation knows the true motion, so it can also tell what the commands must have been. Each one is a little
wrong, because no motor does exactly what it is told:

```python
random = np.random.default_rng(0)
commands = []
for t in np.arange(0, 59.9, 0.1):  # ten per second
    x = truth.state(t)
    u = np.array([x.velocity_b()[0], x.angular_velocity_b[2]])
    commands.append(Message(t, "/commands", u + random.normal(size=2) * (0.1, 0.06)))


def largest_error(motion: Motion | None, inputs: list[Message]) -> float:
    """Largest error in metres while there is no GPS."""
    messages = sorted([*measured, *inputs], key=lambda m: m.t)
    track = rover(motion).run(messages, start)
    without_gps = (track.t > 30) & (track.t < 50)
    return sim.position_error(track, truth)[without_gps].max()


print(f"coasting:       {largest_error(None, []):.1f} m")
print(f"with commands:  {largest_error(Commands('/commands'), commands):.1f} m")
```

`Commands("/commands")` listens to the topic `/commands`. The result:

```
coasting:       4.6 m
with commands:  0.4 m
```

### Something nobody knows

Many motors do not take a speed, but a force. Then the speed depends on what holds the robot back, such as the drag
of the water, and nobody knows that number exactly. As with a sensor, it becomes a `Vector` in the class, and the filter
estimates it along the way:

```python
from undrift import Vector


class Motors(Motion):
    dim = 2
    noise = (0.05, 0.02)
    accel_noise = 0.1
    drag = Vector(1, start=0.3, drift=1e-3)

    @staticmethod
    def f(x: State, u: Array2, dt: float, drag: Array1) -> State:
        thrust, turn_rate = u
        roll_rate, pitch_rate, _ = x.angular_velocity_b
        v_b = x.velocity_b()
        accel_b = np.array([thrust, 0, 0]) - drag * v_b
        return x.driven(
            np.array([roll_rate, pitch_rate, turn_rate]), v_b + accel_b * dt, dt
        )
```

```math
\mathbf{a}_b = \begin{pmatrix} u_1 \\ 0 \\ 0 \end{pmatrix} - d \, \mathbf{v}_b
\qquad
\mathbf{v}_b \leftarrow \mathbf{v}_b + \mathbf{a}_b \, \Delta t
```

`thrust` is the acceleration that the motors would give without any drag: their force divided by the mass. The noise
of the speed, `accel_noise`, is smaller than usual, because now the formula explains most of the changes.

In this simulation the drag is 0.4 per second. The filter does not know that. It starts with zero, and with
`start=0.3` for how far off that may be:

```python
pushed = []
for t in np.arange(0, 59.9, 0.1):
    x, soon = truth.state(t), truth.state(t + 0.01)
    speed = x.velocity_b()[0]
    thrust = (soon.velocity_b()[0] - speed) / 0.01 + 0.4 * speed
    u = np.array([thrust, x.angular_velocity_b[2]])
    pushed.append(Message(t, "/motors", u + random.normal(size=2) * (0.16, 0.06)))

print(f"with motors:    {largest_error(Motors('/motors'), pushed):.1f} m")

messages = sorted([*measured, *pushed], key=lambda m: m.t)
end = rover(Motors("/motors")).run(messages, start).estimates[-1].x
print(f"drag:           {end['drag'][0]:.2f}")
```

```
with motors:    0.7 m
drag:           0.39
```

`x["drag"]` is the value in the state. There is only one motion, so the name needs no topic in front, unlike that of a sensor.

### Look at the equations

```python
print(rover(Motors("/motors")).explain(start))
```

Among others, this prints $`f`$, and what undrift has derived from it. These are the lines about the velocity, `v_w`. `'`
marks what comes after the step, and **G** is the derivative by `u`:

```
v_w' = C_wb exp([Δt [ω_b_x; ω_b_y; u_2]]×) (C_wbᵀ v_w + Δt ([u_1; 0; 0] - drag C_wbᵀ v_w))
F[v_w, v_w] = C_wb exp([Δt ω_b']×) C_wbᵀ - Δt drag C_wb exp([Δt ω_b']×) C_wbᵀ
F[v_w, drag] = -Δt C_wb exp([Δt ω_b']×) C_wbᵀ v_w
G[v_w] = Δt C_wb exp([Δt ω_b']×) [[1; 0]ᵀ; 0; 0]
```

What is not there is zero. A wrong heading, for example, does nothing to the velocity as $`\boxminus`$ measures it: there is no
`F[v_w, C_wb]`.

### What a motion can use

The state `x` is [the same as for a sensor](2-sensor.md#what-a-sensor-can-use). These three make a new one from it:

| Function | The state after `dt`, if |
|---|---|
| `x.driven(turn_rate_b, velocity_b, dt)` | the robot has this velocity, whatever it was before. It drives an arc |
| `x.accelerated(turn_rate_b, accel_b, dt)` | this acceleration is added to its velocity. It slides on in the old direction |
| `x.replace(velocity_w=..., position_w=...)` | you have computed it yourself. Any part of the state has a name: `C_wb`, `velocity_w`, `position_w`, `angular_velocity_b`, and your own |

All vectors are three values in the axes of the robot, except for `replace`, where the names say it. You can use several in a row,
for example `x.driven(...).replace(drag=...)`.

The difference between the first two shows in a curve. A rover or a boat with a keel goes where it points: `driven`. A drone keeps flying
in the old direction until something pushes it: `accelerated`. Its `accel_b` is how the velocity really changes, so it is zero at
rest, and gravity is not in it.

And these are the arguments that `f` can ask for, besides `x`:

| Argument | Meaning |
|---|---|
| `dt` | the time in seconds. At most `max_step`, 0.1 unless the class says something else. Longer times are divided |
| `u` | the input, an array with `dim` values |
| the name of a `Vector` in the class | something that the filter estimates, or zero if it is switched off |
| any other name, with a default | a setting, such as `mass=12.0`. `Motors("/motors", mass=15.0)` changes it |

An `if` on the state or the input is fine, as in a sensor.

### Good to know

- **An IMU or a motion.** An IMU already tells how the robot moves, better than any formula, so a robot cannot have both. If you want
  to use both, write one of them as a [sensor](2-sensor.md#make-your-own). For example, a gyro alone is a sensor with
  `return x.angular_velocity_b`.
- **The input counts until the next message.** Before the first one it is zero. If the motors stop, send that: undrift does not
  know why a topic is silent.
- **Late messages** are put where they belong in time, as with sensors. All filters and `smooth` work with your motion.
- **Something has to tell what is level,** as for every robot without an IMU. On the ground that is `FlatGround`.
- **If the message is not yet an array,** override `read(self, value, covariance=None)`, as in a sensor.
- **In ROS 2** the node listens to the topic of the motion. It knows
  [some types](../ros/undrift_ros/README.md#message-types), such as `Twist`, and learns others.

## If it does not work

- `print(track.diagnosis())`: if several good sensors are left out, the motion is too sure of itself. Make `noise` or
  `accel_noise` larger.
- Compare with `motion=None`. If that is better, look for a wrong sign or a wrong axis: x is forward, y is left, and a turn to the
  left is positive.
- The estimate slides sideways in curves: `accelerated` where it should be `driven`.

**Next:** [Filters](4-filter.md), which use $`f`$, $`\mathbf{F}`$ and $`\mathbf{Q}`$ in the first of their two steps
