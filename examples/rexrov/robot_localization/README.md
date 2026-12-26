# Comparison with robot_localization

The EKF of [robot_localization](https://github.com/cra-ros-pkg/robot_localization) 3.10 and undrift
on the same recorded dive, with the same start guess and the same covariances, except for the magnetometer,
to which undrift gives a larger noise. The errors are in metres, after the first 20 seconds.

| With magnetometer | RMS | at most |
|---|---|---|
| robot_localization, sensors as they are | 1.56 | 3.26 |
| robot_localization, gyro calibrated | 1.49 | 3.19 |
| robot_localization, gyro and compass calibrated | 0.41 | 0.67 |
| undrift, sensors as they are | **0.36** | 0.97 |

| Without magnetometer | RMS | at most |
|---|---|---|
| robot_localization, sensors as they are | 2.07 | 7.34 |
| robot_localization, gyro calibrated | **1.22** | **3.34** |
| undrift | **1.22** | 3.78 |

**Without a magnetometer both are equally good** once the gyro is calibrated and the noise is tuned.

**With one, undrift is about as good without calibration as robot_localization with it.** undrift estimates the
bias of the gyro along the way, robot_localization has no state for it. Neither knows the field of the
vehicle itself. undrift gets a noise of `0.2` for the magnetometer because of that, ten times its default.

## How fair is this?

In favour of robot_localization:

- It got six settings of the process noise per case, and the table shows the best, chosen with the
  true position. undrift ran with its defaults, except for the noise of the magnetometer.
- "Compass calibrated" uses the true attitude of the vehicle, which nobody has in real life.
- "Gyro calibrated" uses that the vehicle does not turn during the first 5 seconds. undrift was not
  told that.

In favour of undrift:

- The noise of the magnetometer was chosen on this dive, from five values, with the true position. With the default it
  is off by 1.11 m.
- The errors of the simulated sensors are what undrift expects: noise and a slowly changing bias.
- robot_localization takes no magnetic field, so `prepare.py` computes the heading with the usual
  correction for tilt. A good AHRS might do better.
- The settings are ours. Somebody who knows robot_localization better may find better ones.

And it is a single dive in a simulator. robot_localization is also far more mature, faster, and
proven on many real robots.

## Run it

In the POSIM container of the [RexROV demo](../README.md), after `apt install
ros-lyrical-robot-localization` and with undrift_ros built:

```
python3 examples/rexrov/robot_localization/compare.py <bag of a dive>
```

It replays the dive 30 times at five times the speed, which takes about 15 minutes. At normal speed
the result was the same within 0.02 m.
