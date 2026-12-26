# RexROV

A dive in [POSIM](https://github.com/IOES-Lab/POSIM), the successor of the UUV Simulator for ROS 2
and Gazebo. Unlike the simulation in `undrift.sim`, this one shares no code with undrift.

![RexROV](../../docs/rexrov_ekf.png)

The vehicle travels 153 m, 174 seconds of it without GPS. The start position is wrong by 3 m and
the heading by 10 degrees.

| | EKF | UKF |
|---|---|---|
| With magnetometer: error after 20 s (RMS) | 0.36 m | 0.36 m |
| largest error | 0.97 m | 0.98 m |
| Without: error after 20 s (RMS) | 1.22 m | 1.28 m |
| largest error, just before surfacing | 3.78 m | 3.95 m |

**Without a magnetometer the error is one of the heading.** The short stretch at the surface is not
enough to learn the bias of the gyro well, so the heading drifts under water. The magnetometer stops
that, although the vehicle has a field of its own of up to 3 % of the earth's. undrift does not know that
field, so the magnetometer gets a large noise (`noise=0.2`, chosen on this dive). Calibrating it before
would be better.

This is a single dive, and a friendly one for the magnetometer: the field is the same everywhere and
that of the vehicle is constant. On a real vehicle the thruster currents change it. Two earlier
dives without a magnetometer gave 1.22 m and 1.74 m RMS.

A [comparison with robot_localization](robot_localization/README.md) uses the same dive.

## Without ROS

The recorded dive is in the repository:

```
uv run examples/rexrov/dive.py ekf
```

## Steer it yourself

From the folder of the repository, then open <http://localhost:8000>:

```
docker run --rm -it --init --shm-size=1g -p 127.0.0.1:8000:8000 -e LIBGL_ALWAYS_SOFTWARE=1 \
  -v "$PWD":/undrift --entrypoint bash ioeslab/posim:1.2.0 /undrift/examples/rexrov/play.sh
```

[Tutorial 4](../../tutorials/4-underwater.md) explains the page, and has a smaller simulation that needs no Docker.

## Record a new dive

```
docker run --rm --init --shm-size=1g -e LIBGL_ALWAYS_SOFTWARE=1 -v "$PWD":/undrift \
  --entrypoint bash ioeslab/posim:1.2.0 /undrift/examples/rexrov/docker.sh
```

This takes about 7 minutes on two cores and needs no display. To watch undrift live, start
`python3 rexrov.py` next to the running simulator. It publishes `/undrift/odometry`.

## What is changed in the RexROV

`make_model.py` adapts the model of POSIM 1.2.0:

- **Thrusters:** the pose of each thruster was applied twice, so they pushed in wrong directions.
  Their propeller diameter was missing, and with the default of 2 cm the vehicle tumbled.
- **Ballast:** it floated up with 5.9 kN.
- **Sensors:** noise and bias for the IMU, 100 instead of 50 Hz, GNSS on, camera off. The noise of
  the magnetometer was twice the earth's field. Now it is 0.6 % of it, plus a bias.

## Files

| | |
|---|---|
| `rexrov.py` | the robot for undrift, as a live node or on a bag |
| `dive.py` | the recorded dive, without ROS |
| `play.sh`, `play.py` | steer it with the keyboard, in a page in the browser |
| `docker.sh`, `record.sh` | record a new dive |
| `pilot.py` | steers the vehicle, using the true position |
| `gnss_bridge.py` | GNSS of POSIM to `NavSatFix` |
| `flat_seabed.world`, `make_model.py` | the world and the vehicle |
| `robot_localization/` | the comparison |
| `export.py` | a bag to a small file without ROS |
