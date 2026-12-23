# undrift

Describe a robot by its sensors and get a localization filter.

```python
from undrift import DVL, GPS, IMU, Depth, NoSideSlip, Robot, Wheels

rover = Robot(
    IMU("/imu"),
    GPS("/fix", at=(0.2, 0.0, 0.5)),
    Wheels("/odom", at=(-0.4, 0.0, -0.3)),
    NoSideSlip(at=(-0.4, 0.0, -0.3)),
)

auv = Robot(
    IMU("/imu"),
    DVL("/dvl", at=(0.0, 0.0, -0.2), rpy_deg=(180, 0, 0)),
    Depth("/depth", at=(-0.3, 0.0, 0.1)),
    GPS("/fix", at=(0.0, 0.0, 0.3)),
)

track = auv.run(messages, start, filter="ekf")  # or "ukf"
```

**Status: early prototype, tested in simulation only.** There is no ROS 2 wrapper yet.

## Your own sensor

Say what it should measure. The Jacobian is computed for you.

```python
from undrift import sensor


@sensor(dim=1, noise=0.05)
def depth(x):
    return -x.position[2]


auv.add(depth("/my_depth"))
```

## Conventions

- Metres, seconds, radians. Names of angles in degrees end in `_deg`.
- World: x east, y north, z up. Robot: x forward, y left, z up.
- `at` and `rpy_deg` are relative to the IMU. A sensor without `at` is an error, not a zero.

## Results

Mean of 8 simulated drives each. Consistency compares the real error with the uncertainty the
filter states: 1 is ideal, above 1 means too confident.

| Robot | Filter | Position error (RMS) | Consistency | Time per IMU step |
|---|---|---|---|---|
| Rover | EKF | 0.21 m | 0.71 | 0.13 ms |
| Rover | UKF | 0.22 m | 0.72 | 2.20 ms |
| AUV | EKF | 0.47 m | 0.98 | 0.10 ms |
| AUV | UKF | 0.48 m | 0.98 | 2.49 ms |

The error is 3D and leaves out the first 20 seconds. The simulated GPS alone is off by 1.2 m. At
200 IMU readings per second, 5 ms per step is the limit. Times are from a 2.1 GHz server CPU.

| Rover, 40 s without GPS | AUV, GPS only at the surface |
|---|---|
| ![Rover](docs/rover_ekf.png) | ![AUV](docs/auv_ekf.png) |

Reproduce with `uv run examples/rover.py`, `uv run examples/auv.py` and
`uv run examples/compare.py 8`.

## How it works

Orientations are not vectors, so the state has its own plus and minus. The filters use only those
two and never see a sensor type, which is why they can be swapped. The idea is from
[Hertzberg et al.](https://arxiv.org/abs/1107.1119) The state error is defined in the world frame
and turns the velocity along with the orientation. Without that, the EKF became far too confident
in its yaw as soon as a DVL was added.

## Known limits

- Exactly one IMU is required, and it defines the robot's origin.
- The start yaw must be known to roughly 10 degrees. At 30 degrees the EKF gets overconfident.
- GPS is expected as local metres, not latitude and longitude.
- The simulation draws measurements from the same sensor models the filter uses. Real sensors have
  outliers, delays and mounting errors that are not simulated yet.
- Late messages are counted and dropped.

## Next

Delay buffer, outlier test, latitude and longitude, ROS 2 wrapper, real recordings, and Rust for
the parts that profiling shows to be slow.

## Development

```
uv sync
uv run pytest
uv run ruff check
```
