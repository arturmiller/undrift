# Coordinate systems

Which coordinate systems undrift uses, how they are defined, and how a vector gets from one to the other.
All of them are right-handed. Units are metres, seconds and radians.

- [Definitions](#definitions): [world](#world), [body](#body), [sensor](#sensor), [earth](#earth)
- [From one to the other](#from-one-to-the-other)
- [Roll, pitch and yaw](#roll-pitch-and-yaw)
- [Which value is in which axes](#which-value-is-in-which-axes)
- [Data in other conventions](#data-in-other-conventions): NED, FRD, compass courses
- [In ROS](#in-ros)
- [What undrift leaves out](#what-undrift-leaves-out)

## Definitions

![Left: the earth with its axes, and on it a small plane with east, north and up. Right: the axes of the world, of a robot and of a sensor that hangs upside down below it](frames.png)

| Index | Name | Zero point | x | y | z | Elsewhere |
|---|---|---|---|---|---|---|
| `w` | [world](#world) | a fixed point that you choose | east | north | up | ENU, local tangent plane, `map` in ROS |
| `b` | [body](#body), which is the robot | `base_link` | forward | left | up | FLU, robot frame, platform frame |
| `s` | [sensor](#sensor) | `at` | that of the device | that of the device | that of the device | `frame_id` of a message in ROS |
| | [earth](#earth), only for latitude and longitude | centre of the earth | through 0° N, 0° E | through 0° N, 90° E | through the north pole | ECEF |

The filter itself knows only w, b and s. The end of a name says in which axes a vector is given, in the formulas
($`\mathbf{v}_w`$) and in the code (`velocity_w`).

### World

Fixed to the ground. x points east, y to true north and z up, at a right angle to the WGS84 ellipsoid. All positions and the start are given in it.

You choose the zero point:

| How | Zero point |
|---|---|
| `LocalFrame(lat, lon, height)` | this point. `height` is in metres above the WGS84 ellipsoid, not above sea level |
| `LocalFrame()` | the first GPS fix, so the place of the antenna at that time |
| no `LocalFrame` | wherever your positions in metres and `Start` count from |

Two things follow from the sensors:

- **`Depth` and `Pressure` need z = 0 at the surface of the water**, because depth is $`-z`$. If a `GPS` with a `LocalFrame` is on
  board too, give the frame the `height` of the surface. Height above the ellipsoid and height above sea level differ by
  up to about 100 m, depending on the place. A frame that starts at the first fix has its zero at the antenna, not at
  the water.
- **`Compass` and `Magnetometer` need y at true north.** For the magnetometer that is in `field`. A compass that
  shows magnetic north is off by the declination.

The world is a plane that touches the earth at the zero point, it does not bend with it. At 1 km from there the
surface of the earth is 8 cm below z = 0, at 10 km it is 8 m. North turns as well: at 54° latitude and 10 km to the east it is
0.12 degrees off.

### Body

Fixed to the robot. x points forward, y to the left and z up, as the robot stands. The zero point is `base_link`, a point that you
choose: measure every mounting position from it. The results are those of `base_link` too.

Inside, the filter works with another point of the same axes, the *origin*. With IMUs it is their weighted centre. That matters
only for `x["position_w"]`, `x["velocity_w"]` and $`\mathbf{P}_{xx}`$. `x.position_w()` and `x.velocity_w()`
are those of `base_link`.

### Sensor

The axes that are printed on the device or drawn in its manual. Each sensor has its own. Two values say how it is mounted:

- `at` is its position in b, $`\mathbf{r}_b`$ in the formulas.
- `rpy_deg` is how its axes are turned against those of the robot: roll, pitch and yaw in degrees, as
  [below](#roll-pitch-and-yaw). It becomes $`\mathbf{C}_{bs}`$.

| Mounting | `rpy_deg` | x, y, z of the sensor point |
|---|---|---|
| like the robot | `(0, 0, 0)` | forward, left, up |
| upside down, also a device with axes forward, right, down | `(180, 0, 0)` | forward, right, down |
| looks to the left | `(0, 0, 90)` | left, back, up |
| looks back | `(0, 0, 180)` | back, right, up |
| looks down | `(0, 90, 0)` | down, left, forward |

A quick test for an IMU: at rest it shows +9.81 m/s² on the axis that points up. It measures the push of the
ground, not the pull of gravity.

### Earth

Zero point in the centre of the earth, and it turns with it (ECEF, WGS84). undrift uses it only inside of `LocalFrame`,
as a step between latitude, longitude, height and the world. No vector of the filter is given in it.

## From one to the other

A rotation has two letters. $`\mathbf{C}_{wb}`$ turns a vector from b to w, and its transpose from w to b. Equal letters
meet:

```math
\mathbf{v}_w = \mathbf{C}_{wb} \, \mathbf{v}_b
\qquad
\mathbf{v}_b = \mathbf{C}_{wb}^\top \, \mathbf{v}_w
\qquad
\mathbf{C}_{ws} = \mathbf{C}_{wb} \, \mathbf{C}_{bs}
```

The columns of $`\mathbf{C}_{wb}`$ are the axes of the robot as seen from the world: the first one says where forward is.
Others write the same matrix as $`\mathbf{C}_b^w`$ or $`{}^w\mathbf{R}_b`$.

A vector such as a velocity is only turned. A point is also moved:

```math
\mathbf{p}_w^{\text{sensor}} = \mathbf{p}_w + \mathbf{C}_{wb} \, \mathbf{r}_b
```

And a sensor away from `base_link` has another velocity as soon as the robot turns:

```math
\mathbf{v}_b^{\text{sensor}} = \mathbf{C}_{wb}^\top \, \mathbf{v}_w + \boldsymbol{\omega}_b \times \mathbf{r}_b
```

In the code these are `x.position_w(at)` and `x.velocity_b(at)`.

An example: a vehicle at 5 m depth looks north. It moves at 1 m/s to the north, and a current pushes it
to the east at 0.2 m/s. Its DVL is half a metre in front of `base_link` and hangs upside down:

```python
import numpy as np

from undrift import DVL, IMU, Robot, Start

dvl = DVL("/dvl", at=(0.5, 0.0, -0.2), rpy_deg=(180, 0, 0))
auv = Robot(IMU("/imu", at=(0, 0, 0)), dvl)
x = auv.estimator(Start(position=(10, 20, -5), yaw_deg=90, velocity=(0.2, 1.0, 0.0))).x


def show(name, vector):
    print(f"{name:10}", *(f"{value + 0.0:6.1f}" for value in np.round(vector, 6)))


show("v_w", x.velocity_w())  # east, north, up
show("v_b", x.C_wb.T @ x.velocity_w())  # forward, left, up
show("v_s", dvl.C_bs.T @ x.velocity_b(dvl.at))  # forward, right, down
show("p_w of DVL", x.position_w(dvl.at))
```

```
v_w           0.2    1.0    0.0
v_b           1.0   -0.2    0.0
v_s           1.0    0.2    0.0
p_w of DVL   10.0   20.5   -5.2
```

East is on the right of a vehicle that looks north. So the current is negative in b, where y points to the left, and positive in s,
where it points to the right. All three are the same velocity over the ground. The index only says in which
axes it is written down, not what it is relative to.

## Roll, pitch and yaw

![Roll, pitch and yaw of 20 degrees on a box, and yaw against the course on a compass](angles.png)

They are used in `Start`, `rpy_deg` and `x.yaw`. The filter computes with $`\mathbf{C}_{wb}`$, so it has no trouble when a robot
looks straight up or down. Only `x.yaw` says nothing then.

| Angle | Around | Positive | Zero |
|---|---|---|---|
| roll $`\phi`$ | x, forward | leans to the right | level |
| pitch $`\theta`$ | y, left | nose **down** | level |
| yaw $`\psi`$ | z, up | to the left, counterclockwise from above | looks **east** |

All three follow the right-hand rule. The robot is turned by yaw first, then by pitch around its new y axis, then by roll around its
new x axis. That is the same as roll, pitch and yaw around the fixed axes, and also what ROS does:

```math
\mathbf{C}_{wb} = \mathbf{C}_z(\psi) \, \mathbf{C}_y(\theta) \, \mathbf{C}_x(\phi)
```

Small turns, such as the error of the orientation and the `tilt` of a DVL, are rotation vectors instead: they point along the
axis, and their length is the angle in radians.

## Which value is in which axes

What a message has to contain:

| Sensor | Message | Axes |
|---|---|---|
| `IMU` | turn rate, acceleration | s. undrift turns them into b before anything else |
| `DVL` | velocity over the ground | s |
| `Magnetometer` | magnetic field | s |
| `Wheels` | speed, and turn rate if used | along x and around z of s |
| `GPS` | position | w, or latitude, longitude and height above the ellipsoid with a `LocalFrame` |
| `Compass` | heading | from east to the left, like yaw |
| `Depth` | depth | downwards, so $`-z`$ of w |
| `Pressure` | pressure | none |

`NoSideSlip` and `FlatGround` have no messages. The first says that y and z of $`\mathbf{v}_b`$ are zero at its `at`, the second that
z is the same in b and w.

What you write in the description of the robot:

| Value | Axes |
|---|---|
| `at` | b, from `base_link` |
| `position` and `velocity` in `Start` | w |
| `field` of a `Magnetometer` | w |
| `offset` of a `GPS` | w |
| all errors of an `IMU` | b |
| `bias` of a `Magnetometer` | b, because it comes from the robot |
| `tilt` and `bias` of a `DVL` | s |

What comes out:

| Value | Axes |
|---|---|
| `x.position_w()`, `x.velocity_w()`, `track.position_w` | w |
| `x.velocity_b()`, `x.angular_velocity_b` | b |
| `x.C_wb` | from b to w |
| $`\mathbf{P}_{xx}`$ for orientation, velocity and position | w. The error of the orientation is a small turn $`\boldsymbol{\theta}_w`$ around the axes of the world |

All symbols are in the [glossary](glossary.md#symbols).

## Data in other conventions

Aircraft, ships and many underwater vehicles use other axes: north, east, down (NED) for the world, and forward, right, down
(FRD) for the vehicle. Convert such data before you give it to undrift:

| From | To undrift |
|---|---|
| vector in NED: $`(n, e, d)`$ | $`(e, n, -d)`$ |
| vector in FRD: $`(f, r, d)`$ | $`(f, -r, -d)`$ |
| sensor with FRD axes | leave its messages as they are, and set `rpy_deg=(180, 0, 0)` |
| roll | the same |
| pitch, positive with the nose up | change the sign |
| compass course, from north to the right | yaw = 90° - course |
| rotation matrix from FRD to NED | see below |

```python
NED_TO_W = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])  # its own inverse
FRD_TO_B = np.diag([1, -1, -1])  # its own inverse

C_ned_frd = np.eye(3)  # level, and looks north
C_wb = NED_TO_W @ C_ned_frd @ FRD_TO_B
print(f"yaw: {np.degrees(np.arctan2(C_wb[1, 0], C_wb[0, 0])):.0f} degrees")
```

```
yaw: 90 degrees
```

## In ROS

World and body are those of [REP 103](https://www.ros.org/reps/rep-0103.html), so nothing has to be converted.

| undrift | [ROS node](../ros/undrift_ros/README.md) |
|---|---|
| w | `map`, or the `world_frame` you give |
| b | `base_link`, or the `base_frame` you give |
| s | the `frame_id` in the header of the messages |
| $`\mathbf{r}_b`$, $`\mathbf{C}_{bs}`$ | the transform from this frame to `base_link`, with `at="tf"` |

In the `Odometry` that the node publishes, the pose is in w and the velocity in b, as ROS defines it. The node also
publishes the transform `map` → `base_link` directly. There is no `odom` frame in between.

## What undrift leaves out

- **The turning of the earth.** It is 0.004 degrees per second, less than the bias of most small gyros. So there is no
  inertial frame, and undrift cannot find north from the gyro alone.
- **The curvature of the earth and changes of gravity.** The world is a plane, and gravity is 9.81 m/s² straight down everywhere. That
  suits robots that stay within some kilometres of the zero point.
- **A world that moves along.** Navigation systems for aircraft turn their axes with the position (NED, wander
  azimuth). undrift does not.

[NavToolkit](https://is4s.github.io/NavToolkit/tutorial/coordinate_frames.html) defines frames for all of these. Its page was the
model for this one.
