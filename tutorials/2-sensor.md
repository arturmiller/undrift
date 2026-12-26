# 2. Sensors

undrift knows ten sensors. The first half of this tutorial goes through all of them, one after the other, and shows
what each one adds. In the second half you [make your own](#make-your-own).

| On land | Under water | Heading | Knowledge, not a device |
|---|---|---|---|
| [IMU](#imu) | [DVL](#dvl) | [Magnetometer](#magnetometer) | [NoSideSlip](#nosideslip) |
| [GPS](#gps) | [Depth](#depth) | [Compass](#compass) | [FlatGround](#flatground) |
| [Wheels](#wheels) | [Pressure](#pressure) | | |

The IMU and GPS are useful in both places. Each sensor has a file of its own in
[src/undrift/sensors](../src/undrift/sensors), most of them shorter than a page.

## A drive to try them on

A rover drives for a minute, and from second 30 to 50 its GPS fails. How far off is undrift by then? This function
tells, for any set of sensors:

```python
import numpy as np

from undrift import GPS, IMU, Robot, sim

truth = sim.rover_drive(60)
start = sim.uncertain_start(truth)
RATES = {"/fix": 1, "/odom": 20, "/mag": 10, "/heading": 10, "/beacon": 5, "/other_beacon": 5}


def largest_error(robot):
    """Largest error in metres while there is no GPS."""
    gps_works = {"/fix": lambda t, x: not 30 < t < 50}
    messages = sim.record(robot, truth, RATES, available=gps_works)  # RATES: measurements per second
    track = robot.run(messages, start)
    without_gps = (track.t > 30) & (track.t < 50)
    return sim.position_error(track, truth)[without_gps].max()
```

This is one drive, and others give other numbers. What matters is the order of size.

All sensors are described the same way: the **topic** their messages come from, and where they are **mounted**. `at`
is the position in metres (forward, left, up) and `rpy_deg` the orientation in degrees (roll, pitch, yaw), both
relative to `base_link`, the zero point of the robot. `noise` is how much the readings scatter. Every sensor has a
default for it, so start without.

## IMU

Measures how fast the robot turns (gyro) and how it accelerates (accelerometer), usually 100 times per second or more.

```python
def vehicle():
    return Robot(
        IMU("/imu", at=(0.4, 0.0, 0.3)),
        GPS("/fix", at=(0.6, 0.0, 0.8)),
    )


print(f"IMU and GPS:    {largest_error(vehicle()):.1f} m")
```

```
IMU and GPS:    15.1 m
```

- **Message:** six values. Turn rate around x, y, z in rad/s, then acceleration along x, y, z in m/s². At rest it
  shows 9.81 upwards.
- **Good for:** everything between the other measurements. It is the only sensor that does not correct the estimate
  but moves it forward.
- **Watch out:** it is never quite right. A small error in the acceleration becomes a large one in the position, which
  is what the 15 metres are. undrift learns these errors (*biases*) while other sensors still work.

You can add several IMUs. undrift averages them, and goes on with the others if one falls silent. A robot [without an
IMU](#flatground) works too.

## GPS

Measures the position of its antenna, without drift, but with an error of metres.

- **Message:** three values. East, north and up in metres. With `frame=LocalFrame()` it is latitude, longitude and
  height instead, as receivers send it.
- **Good for:** the position. While the robot moves, also for the heading, because undrift compares the way with the
  IMU.
- **Watch out:** cheap receivers are off by the same few metres for a minute or more. `offset=5.0` tells undrift to
  expect that ([more](../docs/guide.md#errors-that-do-not-average-out)).

## Wheels

Measures how fast the wheels roll.

```python
from undrift import Wheels

with_wheels = vehicle().add(Wheels("/odom", at=(0, 0, 0)))
print(f"with wheels:    {largest_error(with_wheels):.1f} m")
```

```
with wheels:    1.5 m
```

- **Message:** one value, the speed forwards in m/s. With `yaw_rate=True` a second one, the turn rate in rad/s,
  positive to the left.
- **Good for:** bridging a gap in the GPS. The error now grows with the way and no longer with the square of the time.
- **Watch out:** `at` is the middle of the driven axle. If the radius of the wheels is not exactly known, `scale=0.05`
  lets undrift learn it, here up to about 5 percent.

## NoSideSlip

Not a device but knowledge: a robot on wheels moves neither sideways nor up. That is worth as much as a sensor, and
costs nothing.

```python
from undrift import NoSideSlip

with_wheels.add(NoSideSlip(at=(0, 0, 0)))
print(f"no side slip:   {largest_error(with_wheels):.1f} m")
```

```
no side slip:   0.6 m
```

- **Message:** none. undrift applies it ten times per second, `every=0.1`.
- **Good for:** cars and rovers. The numbers `0, 0` are the measurement.
- **Watch out:** `at` has to be a point that really does not slip, usually the middle of the rear axle. Not for boats,
  drones, or robots that can drive sideways.

## Magnetometer

Measures the magnetic field of the earth, which points north and, in most places, steeply up or down.

```python
from undrift import Magnetometer


def rover():
    return vehicle().add(Wheels("/odom", at=(0, 0, 0))).add(NoSideSlip(at=(0, 0, 0)))


FIELD = (0.2e-6, 18e-6, -46e-6)  # east, north and up, in tesla: northern Germany
with_magnetometer = rover().add(Magnetometer("/mag", at=(0, 0, 1), field=FIELD))
print(f"magnetometer:   {largest_error(with_magnetometer):.1f} m")
```

```
magnetometer:   0.2 m
```

- **Message:** three values, the field along x, y and z of the sensor, in the same unit as `field`.
- **Good for:** the heading, also at rest and without GPS.
- **Watch out:** `field` depends on the place, and online calculators give it for a latitude and longitude. Motors and
  iron on the robot disturb the sensor. undrift learns the part that turns with the robot, but only while it turns.

## Compass

A device that has already turned the magnetic field into a heading. It is the simpler choice if you cannot get at the
raw field.

```python
from undrift import Compass

with_compass = rover().add(Compass("/heading"))
print(f"compass:        {largest_error(with_compass):.1f} m")
```

```
compass:        0.3 m
```

- **Message:** one value, the heading in radians. Counted **from east, to the left**. A nautical compass counts from
  north, to the right, so convert it: `np.radians(90 - degrees)`.
- **Good for:** the same as a magnetometer.
- **Watch out:** it does not need `at`. A constant error of a few degrees (`bias_deg=3`) is learned, but for that the
  robot needs GPS and has to move at times.

## FlatGround

Knowledge again: the ground is more or less level, so the robot does not tilt much. A robot without an IMU needs this,
because nothing else tells what is up.

```python
from undrift import FlatGround

cart = Robot(
    GPS("/fix", at=(0.6, 0.0, 0.8)),
    Wheels("/odom", at=(0, 0, 0), yaw_rate=True),
    NoSideSlip(at=(0, 0, 0)),
    FlatGround(),
)
print(f"without an IMU: {largest_error(cart):.1f} m")
```

```
without an IMU: 1.5 m
```

- **Message:** none. It is applied twice per second, `every=0.5`.
- **Good for:** slow robots on roads and floors. Here the turn rate of the wheels takes the place of the gyro.
- **Watch out:** `noise=0.04` is how much the ground really varies, in radians, so about 2 degrees. Make it larger for
  rough ground.

## Now under water

GPS does not work there, so this is where the other sensors matter. A vehicle dives after a minute and stays down for
a bit more than another:

```python
dive = sim.auv_dive(160)
at_surface = sim.uncertain_start(dive)


def error_under_water(robot):
    """Largest error in metres while the vehicle is under water."""
    gps_works = {"/fix": lambda t, x: x.position[2] > -0.5}
    rates = {"/imu": 100, "/fix": 1, "/dvl": 5, "/depth": 5, "/pressure": 5}
    messages = sim.record(robot, dive, rates, available=gps_works)
    track = robot.run(messages, at_surface)
    height = dive.position[dive.index(track.t), 2]
    return sim.position_error(track, dive)[height < -0.5].max()


def submarine():
    return Robot(IMU("/imu", at=(0.4, 0.1, 0.0)), GPS("/fix", at=(0.0, 0.0, 0.3)))
```

## Depth

Measures how far below the surface it is.

```python
from undrift import Depth

with_depth = submarine().add(Depth("/depth", at=(-0.3, 0.0, 0.1)))
print(f"IMU and depth:  {error_under_water(with_depth):.0f} m")
```

```
IMU and depth:  264 m
```

- **Message:** one value in metres, positive under water.
- **Good for:** the height, all the time and without drift.
- **Watch out:** it says nothing about east and north. That is where the whole error comes from.

## Pressure

The same sensor one step earlier: it measures the pressure of the water, and undrift turns that into a depth. Take
`Depth` if your device does this already, and `Pressure` if not.

- **Message:** one value in pascal, including the pressure of the air.
- **Good for:** the same as `Depth`.
- **Watch out:** `surface=101325` is the pressure at the surface and changes with the weather. 10 hPa are 10 cm.
  `density=1025` is that of sea water. Fresh water has 1000.

## DVL

A Doppler velocity log sends sound to the sea floor and measures from the echo how fast the vehicle moves over it.

```python
from undrift import DVL, Pressure

with_dvl = submarine().add(Pressure("/pressure", at=(-0.3, 0.0, 0.1)))
with_dvl.add(DVL("/dvl", at=(0.0, 0.0, -0.2), rpy_deg=(180, 0, 0)))
print(f"with a DVL:     {error_under_water(with_dvl):.1f} m")
```

```
with a DVL:     0.5 m
```

- **Message:** three values in m/s, the velocity along x, y and z of the sensor.
- **Good for:** under water what wheels are on land, but in all three directions.
- **Watch out:** most of them are mounted upside down, looking at the floor. That is what `rpy_deg=(180, 0, 0)` says.
  The speed of sound depends on the water, and `scale=0.02` lets undrift learn an error of about 2 percent. If the
  floor is too far away, a DVL measures nothing.

On longer dives the heading becomes the largest error. Then a [magnetometer](#magnetometer) helps here too. [Tutorial
4](4-underwater.md) lets you switch all these sensors off and on while you steer.

## Make your own

Now one that undrift does not know: a radio beacon that tells how far away it is.

### One function is enough

A sensor is a function that says **what it should measure** if the robot is in state `x`. The built-in ones are no
different. In short, with **M** for the mounting orientation:

| Sensor | What it should measure |
|---|---|
| `GPS` | `x.position_at(at)` |
| `Wheels`, `NoSideSlip`, `DVL` | the first, the other two, or all values of `M.T @ x.velocity_at(at)` |
| `Depth`, `Pressure` | `-x.position_at(at)[2]` |
| `Magnetometer` | `M.T @ x.rotation.T @ field` |
| `Compass` | `x.yaw`, as cosine and sine |
| `FlatGround` | `x.rotation[2, :2]`, how far the forward and left axes point up |

For the distance to a beacon:

```python
from undrift import sensor

BEACON = np.array([20.0, 5.0, 1.0])  # east, north, up, in metres


@sensor(dim=1, noise=0.1)
def distance(x):
    return np.linalg.norm(x.position - BEACON)
```

`dim` is the number of values it measures, `noise` how much they scatter (standard deviation, here 10 cm). That is
all. undrift derives the rest from your function.

### Try it without hardware

The same drive as above, with only an IMU and GPS, and now the beacon:

```python
with_beacon = vehicle().add(distance("/beacon"))
print(f"with a beacon:  {largest_error(with_beacon):.1f} m")
```

`distance("/beacon")` makes a sensor that listens to the topic `/beacon`. Without the beacon it was 15.1 m:

```
with a beacon:  3.7 m
```

One distance puts the robot on a circle, but not on a point. A second beacon helps:

```python
OTHER = np.array([-30.0, 60.0, 2.0])


@sensor(dim=1, noise=0.1)
def other_distance(x):
    return np.linalg.norm(x.position - OTHER)


with_two = with_beacon.add(other_distance("/other_beacon"))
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

If this is not what you meant, you have found a mistake before the robot has.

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

### Three things that real sensors do

**They are not in the middle of the robot.** Use the point where the sensor is:

```python
ANTENNA = np.array([0.5, 0.0, 1.2])


@sensor(dim=1, noise=0.1)
def distance_of_antenna(x):
    return np.linalg.norm(x.position_at(ANTENNA) - BEACON)
```

**They have errors that stay.** Say how large the error may be, and undrift finds it along the way. Here the
distance may always be too long or too short by about half a metre:

```python
@sensor(dim=1, noise=0.1, learns={"offset": (0.5, 0.0)})
def distance_with_offset(x, offset):
    return np.linalg.norm(x.position - BEACON) + offset[0]
```

The second number says how fast it changes, 0 is never. For errors that come and go use
`fading(0.5, 60)`: about half a metre, and a different one after a minute.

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

- `print(track.diagnosis())` shows for each sensor how many readings were left out and how large the errors are.
  Many left out: is the noise larger than you said, or is a sign or an axis wrong?
- `track.events` says if a sensor was ignored for a longer time, and why.
- You do not know the noise? undrift can [find it in a recording](../docs/guide.md#let-undrift-find-the-noise).
- An `if` on the state works, but undrift cannot look into it. It then uses a numeric derivative, which is slower.

**Next:** [Filters](3-filter.md), or [steer an underwater vehicle](4-underwater.md)
