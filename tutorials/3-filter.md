# 3. Make a filter

You do not need this to use undrift. It comes with [three filters](../docs/guide.md#which-filter). But if you want to
understand one, or try an idea, a filter of your own takes a few lines.

## What a filter does

It keeps two things: the state `x`, its best guess, and the covariance `P`, how wrong the guess may be. Then it repeats
two steps:

1. **Predict:** the robot has moved. Where is it now? The uncertainty grows.
2. **Correct:** a sensor has measured something. Compare it with what you expected. The uncertainty shrinks.

So you write two methods: how the motion changes `x` and `P`, and what to expect from a sensor. This is a whole
extended Kalman filter (EKF):

```python
import numpy as np

from undrift import EKF, GPS, IMU, Expected, Filter, NoSideSlip, Robot, Wheels, sim


class MyFilter(Filter):
    def predict(self, x, P, motion, Q):
        F = motion.jacobian(x)
        return motion(x), F @ P @ F.T + Q

    def expect(self, x, P, sensor):
        H = sensor.jacobian(x)
        return Expected(sensor(x), H @ P @ H.T, P @ H.T)
```

| You get | What it is |
|---|---|
| `motion(x)` | the state after the motion |
| `motion.jacobian(x)` | its derivative, how a small error before turns into one afterwards |
| `Q` | the uncertainty that the motion adds |
| `sensor(x)` | what the sensor should measure |
| `sensor.jacobian(x)` | its derivative |

`Expected` holds the expected measurement, its covariance, and the covariance between state and measurement.

## Use it

```python
def rover(**options):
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

for filter in (MyFilter(), "ekf"):
    track = rover().run(messages, start, filter)
    print(f"{sim.rms(track, truth):.2f} m")
```

Both print `0.20 m`: your filter does the same as the built-in one. All sensors work with it, also
[your own](2-sensor.md), and so do late messages, faulty sensors, `tune` and `smooth`.

## Change something

A Kalman filter believes every reading. Let one GPS reading in ten be wrong by 20 m, and see what happens. (undrift normally
leaves such readings out. `patience=None` turns that off, so that the filter is on its own.)

```python
def sometimes_wrong(t, value, random):
    return value + random.normal(size=3) * 20 if random.random() < 0.1 else value


bad = sim.with_fault(messages, "/fix", sometimes_wrong)
track = rover(patience=None).run(bad, start, MyFilter())
print(f"{sim.rms(track, truth):.2f} m")
```

Now it is `1.47 m`. An idea: the more surprising a reading is, the less we trust it. That is the third method, `correct`,
which you have not needed so far. It gets the measurement `z` and its noise `R`:

```python
class Careful(EKF):
    def correct(self, x, P, expected, z, R):
        S = expected.spread + R  # how far off z may be
        error = z - expected.z
        surprise = error @ np.linalg.solve(S, error) / len(z)  # about 1 is normal
        return super().correct(x, P, expected, z, R * max(1.0, surprise))


track = rover(patience=None).run(bad, start, Careful())
print(f"{sim.rms(track, truth):.2f} m")
```

`0.29 m`. Five lines, five times better. It has a price, though: without wrong readings `Careful` gives 0.28 m
instead of 0.20 m, because it also mistrusts good ones.

## A filter without derivatives

Instead of using a derivative you can try several states around `x` and look where they end up. `x.plus(D)` makes many states at
once, one for each row of `D`. `motion` and `sensor` take them all together, which is fast.

```python
class Samples(Filter):
    def around(self, P):
        """Two steps for each direction, there and back, that together are as wide as P."""
        L = np.linalg.cholesky(len(P) * P).T
        return np.vstack([L, -L])

    def predict(self, x, P, motion, Q):
        states, x = motion(x.plus(self.around(P))), motion(x)
        for _ in range(3):
            x = x.plus(states.minus(x).mean(axis=0))  # the mean of all
        D = states.minus(x)
        return x, D.T @ D / len(D) + Q

    def expect(self, x, P, sensor):
        D = self.around(P)
        Z = sensor(x.plus(D))
        z = Z.mean(axis=0)
        return Expected(z, (Z - z).T @ (Z - z) / len(Z), D.T @ (Z - z) / len(Z))


track = rover().run(messages, start, Samples())
print(f"{sim.rms(track, truth):.2f} m")
```

This is an unscented Kalman filter, `"ukf"` in undrift, and again it is off by `0.20 m`.

Why `plus` and `minus`, and not `+` and `-`? Because the state contains an orientation, and
orientations are not vectors: 350 degrees and 20 degrees are 30 degrees apart, not 330.

## Is it any good?

- **Accuracy:** `sim.rms(track, truth)`, on several drives. One drive proves nothing: `sim.record(..., seed=1)`.
- **Honesty:** `sim.consistency(track, truth, times)` compares the error with what the filter believes. 1 is ideal,
  above 1 it is too sure of itself.
- **On real data**, where nobody knows the truth: `track.diagnosis()`.

## One rule

Do not store anything about the robot in `self`. When a message arrives late, undrift goes back in time, and `self` would
not go with it. What you need to remember belongs in `x.cloud`, a free slot of the state. The
[particle filter](../src/undrift/particles.py) uses it for its particles.

**Next:** [Steer an underwater vehicle](4-underwater.md)
