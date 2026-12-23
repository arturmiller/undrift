# RexROV

A dive in [POSIM](https://github.com/IOES-Lab/POSIM), the successor of the UUV Simulator for ROS 2
and Gazebo. Unlike the simulation in `undrift.sim`, this one shares no code with undrift.

![RexROV](../../docs/rexrov_ekf.png)

The vehicle travels 153 m, 173 seconds of it without GPS. The start position is wrong by 3 m and
the heading by 10 degrees, and there is no compass.

| | EKF | UKF |
|---|---|---|
| Error after 20 s (RMS) | 1.74 m | 1.81 m |
| Largest error, just before surfacing | 5.16 m | 5.34 m |

The error comes from the heading. The short stretch at the surface is not enough to learn the bias
of the gyro well, so the heading drifts by 12 degrees under water. The filter knows: it states an
uncertainty of 8.6 degrees. This is a single dive. The same plan with new sensor noise gave 1.22 m
RMS and 3.68 m at most.

## Without ROS

The recorded dive is in the repository:

```
uv run examples/rexrov/dive.py ekf
```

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
- **Sensors:** noise and bias for the IMU, 100 instead of 50 Hz, GNSS on, camera off.

## Files

| | |
|---|---|
| `rexrov.py` | the robot for undrift, as a live node or on a bag |
| `dive.py` | the recorded dive, without ROS |
| `docker.sh`, `record.sh` | record a new dive |
| `pilot.py` | steers the vehicle, using the true position |
| `gnss_bridge.py` | GNSS of POSIM to `NavSatFix` |
| `flat_seabed.world`, `make_model.py` | the world and the vehicle |
| `export.py` | a bag to a small file without ROS |
