# Results

How accurate undrift is, in simulation and on a real robot, and how to repeat it.

- [Filters compared](#filters-compared)
- [A real robot](#a-real-robot)
- [Smoothing](#smoothing)
- [RexROV in Gazebo](#rexrov-in-gazebo)
- [Not knowing the start](#not-knowing-the-start)
- [Several IMUs](#several-imus)
- [Without an IMU](#without-an-imu)
- [Faulty sensors](#faulty-sensors)

## Filters compared

Mean of 8 simulated drives each, with one IMU. Consistency compares the real error with the uncertainty the
filter states: 1 is ideal, above 1 means too confident.

| Robot | Filter | Position error (RMS) | Consistency | Time per IMU step |
|---|---|---|---|---|
| Rover | EKF | 0.26 m | 0.79 | 0.14 ms |
| Rover | UKF | 0.26 m | 0.80 | 0.5 ms |
| AUV | EKF | 0.66 m | 1.12 | 0.15 ms |
| AUV | UKF | 0.68 m | 1.15 | 0.5 ms |

The error is 3D and leaves out the first 20 seconds. The simulated GPS alone is off by 1.2 m. At
200 IMU readings per second, 5 ms per step is the limit. Times are from a 2.1 GHz server CPU.
Eight drives compare the filters on the same data, but the AUV error itself varies a lot from dive
to dive: over 48 dives the EKF averages 0.57 m.

| Rover, 40 s without GPS | AUV, GPS only at the surface |
|---|---|
| ![Rover](rover_ekf.png) | ![AUV](auv_ekf.png) |

Reproduce with `uv run examples/rover.py`, `uv run examples/auv.py` and
`uv run examples/compare.py 8`.

## A real robot

The [NCLT dataset](https://robots.engin.umich.edu/nclt) of the University of Michigan: a Segway with
an IMU, wheels and a cheap GPS, 42 km on nine days, outdoors and through buildings. The reference
comes from laser scans and RTK GPS, which the filter does not get. Horizontal errors, RMS:

| Day | Length | GPS alone | Defaults | Consistency | undrift | Consistency | undrift, whole drive |
|---|---|---|---|---|---|---|---|
| 2013-01-10 | 1.1 km | 6.0 m | 6.2 m | 214.3 | 4.1 m | 1.7 | 4.3 m |
| 2012-01-08 | 6.5 km | 9.5 m | 10.1 m | 402.0 | 4.8 m | 2.7 | 4.9 m |
| 2012-06-15 | 4.1 km | 4.9 m | 5.7 m | 164.1 | 3.6 m | 1.7 | 4.8 m |
| 2012-11-17 | 5.8 km | 13.8 m | 7.0 m | 222.7 | 2.8 m | 0.9 | 3.2 m |
| 2012-04-29 | 3.2 km | 4.7 m | 5.9 m | 204.9 | 4.6 m | 2.4 | 4.7 m |
| 2012-09-28 | 5.6 km | 7.4 m | 6.0 m | 150.9 | 3.8 m | 1.5 | 3.8 m |
| 2013-04-05 | 4.5 km | 23.6 m | 16.1 m | 2550.8 | 6.2 m | 2.9 | 8.9 m |
| 2012-08-04 | 5.5 km | 10.6 m | 8.1 m | 610.3 | 4.2 m | 2.0 | 6.0 m |
| 2013-02-23 | 5.2 km | 13.9 m | 14.5 m | 804.6 | 14.4 m | 20.0 | 13.4 m |

*Defaults* leaves all settings but the GPS noise (3 m) as they are, *undrift* has larger ones for the GPS and the
IMU [as described in the guide](guide.md#errors-that-do-not-average-out), the same on all days. For both, the
wheels are calibrated once, with one factor for all days from the reference of the first four. Both are
compared with the GPS at the times when it has a fix, the last column is for the whole drive. *Consistency* is 1
if the filter states its uncertainty correctly.

The settings were chosen with the first four days. **The last five were used only after that.** On 2013-04-05 the GPS
wanders off slowly for minutes, and the filter follows it. On 2013-02-23 undrift is no better than the GPS alone, and
does not notice.

![NCLT](nclt.png)

Reproduce with `uv run examples/nclt/nclt.py`, which downloads about 100 MB per day.

## Smoothing

The same drives and settings as above. Horizontal error for the whole drive, RMS:

| Day | Filter | Consistency | Smoothed | Consistency |
|---|---|---|---|---|
| 2012-01-08 | 4.9 m | 2.7 | 3.1 m | 3.3 |
| 2012-04-29 | 4.7 m | 2.4 | 3.0 m | 2.8 |
| 2012-06-15 | 4.8 m | 1.7 | 2.6 m | 1.2 |
| 2012-08-04 | 6.0 m | 2.0 | 6.0 m | 4.6 |
| 2012-09-28 | 3.8 m | 1.5 | 2.6 m | 1.8 |
| 2012-11-17 | 3.2 m | 0.9 | 2.2 m | 1.5 |
| 2013-01-10 | 4.3 m | 1.7 | 3.6 m | 3.2 |
| 2013-02-23 | 13.4 m | 20.0 | 11.7 m | 33.9 |
| 2013-04-05 | 8.9 m | 2.9 | 5.1 m | 9.1 |

Eight drives get better, on average from 6.0 m to 4.4 m for all nine. The one of 2012-08-04 does not: it ends with GPS
readings that are 70 m off, and nothing after them could correct that. The smoothed track is more often too sure of itself.

![Error of a real drive](smooth.png)

Reproduce with `uv run examples/nclt/smooth.py table`, without `table` for the figure.

## RexROV in Gazebo

A dive in POSIM, a simulator that shares no code with undrift: 153 m, 174 seconds of it without
GPS, with a start heading that is 10 degrees off. The EKF is off by 0.36 m RMS, and by 1.22 m
without the magnetometer. See [examples/rexrov](../examples/rexrov/README.md).

![RexROV](rexrov_ekf.png)

On the same dive the EKF of robot_localization, with its best noise setting, comes to:

| Error (RMS) | robot_localization | undrift |
|---|---|---|
| Magnetometer, sensors as they are | 1.56 m | 0.36 m |
| Magnetometer, gyro and compass calibrated beforehand | 0.41 m | 0.36 m |
| No magnetometer, gyro calibrated beforehand | 1.22 m | 1.22 m |

undrift got the sensors as they are in all three. It estimates the bias of the gyro itself, and gives the
uncalibrated magnetometer a large noise, chosen on this dive. [How the comparison was made](../examples/rexrov/robot_localization/README.md), and how fair
it is.

## Not knowing the start

A simulated rover, 24 drives that were not used during development. Heading unknown means that any
is possible, all unknown means in addition that the position is off by 30 m. *Found* means less than
1 m of error after 40 seconds.

| Start and sensors | Filter | Found | Median error | Median consistency |
|---|---|---|---|---|
| Known, GPS | all three | 24 of 24 | 0.20 m | 0.7 |
| Heading unknown, GPS | EKF | 16 of 24 | 0.26 m | 2.1 |
| Heading unknown, GPS | UKF | 12 of 24 | 15.71 m | 77.5 |
| Heading unknown, GPS | Particles | 24 of 24 | 0.21 m | 0.8 |
| Known, 3 beacons | all three | 24 of 24 | 0.10 m | 0.7 |
| All unknown, 3 beacons | EKF | 14 of 24 | 0.25 m | 137.6 |
| All unknown, 3 beacons | UKF | 17 of 24 | 0.18 m | 8.7 |
| All unknown, 3 beacons | Particles | 23 of 24 | 0.10 m | 0.8 |

The real Segway, first five minutes of 2013-01-10, with 12 random headings at the start: the particles find
the right one every time within 35 seconds. The horizontal error is 3.9 to 4.0 m after two minutes, with
the true heading it is 3.5 m. The EKF gets there in 7 cases (3.9 to 5.5 m) and nearly in 2 (7.5 and 9.5 m). If the start is
the wrong way round, by more than 160 degrees, its error is 17 to 91 m.

Reproduce with `uv run examples/lost.py` and `uv run examples/nclt/heading.py`.

## Several IMUs

Add as many as you like, at different rates. The AUV dives for 3.5 minutes without GPS, and in the
last row one IMU fails halfway. Mean of 24 simulated dives, EKF.

| IMUs | Position error just before surfacing (RMS) | Consistency |
|---|---|---|
| One | 2.20 m | 1.10 |
| Two | 1.43 m | 1.06 |
| Two, one fails | 1.48 m | 1.04 |

Reproduce with `uv run examples/several_imus.py 24`.

## Without an IMU

The rover again, with 40 seconds without GPS. Mean of 24 simulated drives, EKF.

| Rover | Error with GPS (RMS) | Error after 40 s without GPS | Consistency |
|---|---|---|---|
| IMU | 0.23 m | 0.90 m | 0.80 |
| No IMU, wheels give the turn rate | 0.31 m | 1.66 m | 0.65 |
| No IMU, wheels give only the speed | 0.82 m | 65.5 m | 1.96 |

In the last row nothing measures turns once GPS is gone, so the position is lost and so is an honest
uncertainty. Reproduce with `uv run examples/no_imu.py 24`.

## Faulty sensors

Mean of 4 simulated drives, EKF. Before is the same filter without the check.

| Robot | Fault | Error before (RMS) | Error now (RMS) |
|---|---|---|---|
| Rover | none | 0.20 m | 0.20 m |
| Rover | GPS: 10 % outliers of 20 m | 1.69 m | 0.20 m |
| Rover | GPS: 15 m off for 20 s | 4.61 m | 0.20 m |
| Rover | GPS: stuck for 30 s | 6.35 m | 0.26 m |
| Rover | Wheels: 5 % outliers of 3 m/s | 3.69 m | 0.20 m |
| Rover | Wheels: slip 50 % for 5 s | 1.77 m | 0.20 m |
| Rover | Wheels: say 0 for 30 s | 10.81 m | 0.23 m |
| Rover | Wheels: stuck for 30 s | 7.45 m | 1.14 m |
| Rover | IMU: spikes every 10 s | 0.99 m | 0.25 m |
| AUV | none | 0.88 m | 0.88 m |
| AUV | GPS: 10 % outliers of 20 m | 2.79 m | 0.81 m |
| AUV | DVL: 5 % outliers of 3 m/s | 24.78 m | 0.88 m |
| AUV | DVL: says 0 for 10 s | 5.46 m | 0.91 m |
| AUV | DVL: noise for 20 s | 11.44 m | 0.95 m |
| AUV | DVL: stuck for 30 s | 4.46 m | 4.63 m |
| AUV | Depth: 5 % outliers of 5 m | 1.13 m | 0.88 m |
| AUV | IMU: spikes every 10 s | 9.73 m | 2.08 m |

A DVL that is stuck at a likely speed goes unnoticed under water, because nothing contradicts it.
Reproduce with `uv run examples/faults.py 4`.
