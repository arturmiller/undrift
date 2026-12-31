# 8. A pig in a pipeline

A pig is a tool that gas or oil pushes through a pipeline, to inspect the wall from inside. When it finds a dent, somebody has to
know where to dig. But a kilometre of steel and soil lets no GPS through. In this tutorial you find the way of a pig
to a few decimetres, with GPS only where it goes in and where it comes out.

The recording is read out after the run. So undrift may use what came later as well, and that makes the difference here:
it takes a *smoother* instead of a filter.

![The pig from the side, with its nose down and its wheels on rods. From behind, with three wheels that go around once in 100 m. A bend from above, where the outer wheel goes a longer way](../docs/pig_tool.png)

This is what is known about it:

- The pipeline is 1 km long and 0.4 m wide inside. It has bends to the left and right, and goes down below a river.
- The pig moves at 1 to 5 m/s, as the gas likes.
- It turns once around its own axis every 100 m.
- It does not lie straight in the pipe. The nose hangs down a little, by 1 degree. And because it is also a little askew, by half a
  degree in a direction that turns with it, the nose moves like a corkscrew.
- An IMU is on board, and three wheels that roll along the wall, the odometers.

All code on this page is one program. Put it into a file and run it as in the [first tutorial](1-install.md). It takes about
a minute.

## The wheels

Each wheel is at the end of a rod, and a spring pushes it against the wall. So it is always as far from the middle as the pipe is
wide, and the rod tells how far it hangs behind its hinge:

```python
import numpy as np

from undrift import GPS, IMU, Robot, Sensor, State, Vector, sim
from undrift.arrays import Array1, Array2, Array3

PIPE_RADIUS = 0.2  # metres, inside


def wheel(angle_deg: float, hinge: tuple = (0.16, 0.08), rod: float = 0.2) -> Array3:
    forward, outward = hinge
    back = np.sqrt(rod**2 - (PIPE_RADIUS - outward) ** 2)
    angle = np.radians(angle_deg)
    return np.array([forward - back, PIPE_RADIUS * np.sin(angle), PIPE_RADIUS * np.cos(angle)])
```

`hinge` is how far the hinge is in front of the middle of the pig, and how far from its axis. The result is the place where the
wheel touches the wall: forward, left, up. That place matters, and not the hub of the wheel. A wheel measures how
far it has rolled *on the wall*, and in a bend the outer wall is longer than the inner one:

```math
h(\mathbf{x}) = (1 + s) \, \left(\mathbf{C}_{wb}^\top \, \mathbf{v}_w + \boldsymbol{\omega}_b \times \mathbf{r}_b\right)_x
```

You do not have to think about bends to write this. `x.velocity_b(at)` is the velocity of a point that is fixed to
the pig, and its first value is the one forward:

```python
class Odometer(Sensor):
    dim = 1
    noise = 0.02
    scale = Vector(1, start=0.005, drift=1e-6)

    @staticmethod
    def h(x: State, at: Array3, scale: Array1) -> Array1:
        return (1 + scale) * x.velocity_b(at)[0]
```

In a bend of 90 degrees the outermost wheel rolls $`\tfrac{\pi}{2} \cdot 0.2 = 0.31`$ m more than the middle of the pig, and the innermost one 0.31 m
less. $`\boldsymbol{\omega}_b \times \mathbf{r}_b`$ is exactly that, also halfway through a turn of the pig, when no wheel is quite outside.

Rubber wears off, so no wheel has the radius that is written in the manual. `scale` is this error, $`s`$ in the formula, up to about 0.5 percent. The
filter finds it for each wheel.

## Inside the pipe

The pig cannot leave the pipe. That is worth a lot, and it is no device but knowledge, so it is a sensor that always measures
zero. For a rover this is [`NoSideSlip`](2-sensor.md#nosideslip): it moves neither sideways nor up. That would be
wrong here. The nose hangs down, so when the pig goes straight on, seen from its own axes it moves a little *upwards*.

At 5 m/s one degree makes 9 cm in every second. It has to be in the formula:

```math
h(\mathbf{x}) = \begin{pmatrix} v_{b,y} \\ v_{b,z} \end{pmatrix} - v_{b,x} \left( g \begin{pmatrix} \mathbf{C}_{wb,zy} \\ \mathbf{C}_{wb,zz} \end{pmatrix} + \mathbf{k} \right)
\qquad
\mathbf{z} = \begin{pmatrix} 0 \\ 0 \end{pmatrix}
```

- $`g`$ is `sag`, how far the nose hangs down, in radians. The last row of $`\mathbf{C}_{wb}`$ says where up is, seen from
  the pig. When the pig turns, this direction goes around it once, and the nose still hangs down.
- $`\mathbf{k}`$ is `wobble`, the part that turns along with the pig: left and up. This is the corkscrew.

How large both are, nobody has measured. So they are a `Vector` each, and the filter finds them:

```python
class InsidePipe(Sensor):
    dim = 2
    noise = 0.01
    every = 0.1
    sag = Vector(1, start=0.02)
    wobble = Vector(2, start=0.02)

    @staticmethod
    def h(x: State, sag: Array1, wobble: Array2) -> Array2:
        v_b, up_b = x.velocity_b(), x.C_wb[2]
        return v_b[1:] - v_b[0] * (sag * up_b[1:] + wobble)
```

`every = 0.1` applies it ten times per second. The turning is what makes this possible at all: a pig that never turns could not tell
the two apart.

## The pig

```python
def pig(wheels: int = 3, inside: Sensor | None = None) -> Robot:
    return Robot(
        IMU("/imu", at=(0.3, 0.0, 0.0)),
        GPS("/fix", at=(0.0, 0.0, 0.0), noise=0.1),
        InsidePipe() if inside is None else inside,
        *[Odometer(f"/odometer{i + 1}", at=wheel(120 * i)) for i in range(wheels)],
        patience=None,
    )
```

`patience=None` tells undrift to use every message. Normally it leaves out a message that does not fit at all, and waits for
the next ones to see who is wrong. After the GPS at the end there is no next one.

## Send it through

`sim.pipeline_run()` is the pipeline from above, with the true motion of the pig. GPS works for one moment at
each end:

```python
truth = sim.pipeline_run()
rates = {"/imu": 100, "/fix": 100, "/odometer1": 20, "/odometer2": 20, "/odometer3": 20}
at_the_ends = {"/fix": lambda t, x: t == 0 or t > truth.t[-1] - 0.01}
messages = sim.record(pig(), truth, rates, available=at_the_ends)
start = sim.uncertain_start(truth, yaw_std_deg=2)
```

`start` is what you know about the launcher. Its direction is taken from a map, so it is only good to about 2 degrees.
After 1 km that alone would be 35 m to the side.

Now find the way, once with the filter and once with the smoother:

```python
for name, estimate in ("filter only", pig().run), ("smoother", pig().smooth):
    track = estimate(messages, start)
    print(f"{name + ':':13} {sim.position_error(track, truth).max():.1f} m")
```

```
filter only:  7.3 m
smoother:     0.3 m
```

These are the largest errors on the whole way.

![Above: the pipeline from above with both estimates. Below: the error of the filter grows to 7 m, that of the smoother stays below 0.3 m](../docs/pig.png)

## Why the smoother is so much better

Both use the same formulas and the same messages. But the filter knows, at each point, only what came before. Its error
grows with the distance, mostly because the direction at the start was a bit wrong. The GPS at the end tells how wrong, but by then the
pig is out.

[The smoother](../src/undrift/smoother.py) runs the filter first and then goes all the way back, from the last message to the first. Each step
passes on what was learned later:

```math
\mathbf{G} = \mathbf{P}_{xx} \, \mathbf{F}^\top \, \mathbf{P}'^{\,-1}_{xx}
\qquad
\hat{\mathbf{x}} = \mathbf{x} \boxplus \mathbf{G} \left(\hat{\mathbf{x}}' \boxminus \mathbf{x}'\right)
```

$`\mathbf{x}`$ and $`\mathbf{x}'`$ are what the filter thought before and after a step, and the hat marks what the smoother makes of it. So the
second fix corrects the direction at the start, and with it the whole way. As always, $`\boxplus`$ and $`\boxminus`$ take care of the
[orientations](2-sensor.md#box-plus-and-box-minus), so your sensors work in both directions without another line.

It also knows now how the pig lies in the pipe, and how worn the wheels are:

```python
x = track.estimates[0].x
print(f"sag:    {np.degrees(x['inside_pipe sag'][0]):.2f} degrees")
print(f"wobble: {np.linalg.norm(np.degrees(x['inside_pipe wobble'])):.2f} degrees")
for i in 1, 2, 3:
    print(f"wheel {i}: {100 * x[f'/odometer{i} scale'][0]:+.2f} percent")
```

```
sag:    0.98 degrees
wobble: 0.50 degrees
wheel 1: -0.67 percent
wheel 2: -0.12 percent
wheel 3: -0.50 percent
```

In the simulation the sag is 1 degree, the wobble half a degree, and the wheels are off by -0.70, -0.17 and -0.51 percent. Nobody
told undrift.

## What matters

Mean of 4 runs with other errors each, from `uv run examples/pig.py`:

| | Error (RMS) | Largest error |
|---|---|---|
| Filter only | 6.80 m | 10.95 m |
| **Smoother** | **0.28 m** | **0.39 m** |
| Smoother, one wheel instead of three | 0.34 m | 0.48 m |
| Smoother, tool thought to be straight | 11.10 m | 19.48 m |

- **One wheel is nearly as good**, because the pig turns. Each wheel is outside in some bends and inside in others. The others
  are there for the day when one of them gets stuck.
- **The tilt has to be in the formula.** One degree that nobody mentions, `InsidePipe(sag=0, wobble=0)`, spoils everything, because
  the filter believes a wrong rule ten times per second. If you cannot write down such an error, at least make the noise as large
  as the error is.

## Use your own recording

A real odometer counts how far it has rolled. The difference between two readings is a speed, and it belongs to the time in the middle:

```python
from undrift import Message


def speeds(topic: str, t: np.ndarray, distance: np.ndarray) -> list[Message]:
    """Messages from the times and the distances, in metres, that one wheel has recorded."""
    middle, speed = (t[1:] + t[:-1]) / 2, np.diff(distance) / np.diff(t)
    return [Message(*one) for one in zip(middle, [topic] * len(middle), speed)]
```

Take readings that are about 0.05 seconds apart. If the wheel gives a tick every 2 mm, the speed is then good to about 0.02 m/s, the
`noise` above. The IMU and GPS become messages in the same way, `Message(t, "/imu", [...])` with turn rate and
acceleration, and `Message(t, "/fix", [east, north, up])`. Sort all of them by time.

- **All clocks have to agree.** At 5 m/s a hundredth of a second is 5 cm.
- **Known points on the way** make it better: a magnet or a valve whose position is known is one more message on `/fix`, at the time
  when the pig passed it.
- **Measure `at` from the middle of the pig**, halfway between the cups that hold it in the pipe. That point stays in the middle
  of the pipe, and `InsidePipe` is about it.
- **Without knowing the direction of the launcher** give `yaw_std_deg` a larger value.

## What the simulation leaves out

The wheels do not slip, the cups do not wear, and the pig does not shake at the welds. The rods keep the wheels at the same
place of the pig, while in a real bend they move by a few centimetres. In [a test](../tests/test_pig.py) the wheels roll along the
bent wall of the pipe with moving rods and count ticks of 2 mm.
On the run above the largest error is then 0.3 m as well.

## If it does not work

- **The error is several metres in the middle:** look at `print(track.diagnosis())`. If `/fix` does not fit, some other sensor is surer of itself
  than it should be. Make `noise` larger, that of `InsidePipe` first.
- **The pig turns the wrong way:** x is forward, y left, z up. Seen from behind, a positive turn rate around x is
  clockwise.
- **`undrift` says "what came later does not fit the time before":** the same, and the smoother has noticed it.

The figures and the table come from [pig_figures.py](../examples/pig_figures.py) and [pig.py](../examples/pig.py).
