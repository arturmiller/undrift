# 6. An underwater world in Gazebo

Two windows: in [Gazebo](https://gazebosim.org) you steer a vehicle through the sea, and in
[PlotJuggler](https://github.com/PlotJuggler/PlotJuggler) you watch what its sensors measure. undrift runs in between, as a ROS 2 node.

![On the left the vehicle in Gazebo above the seabed, on the right the curves of its sensors](../docs/gazebo.webp)

*Yellow: where the vehicle is. Blue: where undrift thinks it is. The four beams are the sound of the DVL. In the
second half it is switched off for a while.*

| Program | What it does here |
|---|---|
| **Gazebo** | simulates the vehicle, the water and the sensors, and shows the world |
| **ROS 2** | carries the measurements from one program to the next, as *topics* |
| **PlotJuggler** | draws every number in every topic as a curve, live |
| **undrift** | listens to the sensors and says where the vehicle is |

You do not need to know ROS or Gazebo. If you only want to steer, [tutorial 4](4-underwater.md) is shorter and needs neither.

## 1. Install

You need **Ubuntu 24.04**, because that is what ROS 2 *Jazzy* is made for. On Windows, `wsl --install -d Ubuntu-24.04` gives you
one that can open windows too.

First tell Ubuntu where to find ROS. This is from the [ROS documentation](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html):

```
sudo apt update && sudo apt install -y curl git software-properties-common
sudo add-apt-repository universe
export ROS_APT_SOURCE_VERSION=$(curl -fsSL -o /dev/null -w '%{url_effective}' https://github.com/ros-infrastructure/ros-apt-source/releases/latest | awk -F/ '{print $NF}')
curl -L -o /tmp/ros2-apt-source.deb "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.noble_all.deb"
sudo dpkg -i /tmp/ros2-apt-source.deb
```

Then install ROS, Gazebo and PlotJuggler, and get undrift:

```
sudo apt update
sudo apt install -y ros-jazzy-ros-base ros-jazzy-ros-gz ros-jazzy-plotjuggler-ros
git clone https://github.com/arturmiller/undrift
cd undrift
```

There is nothing to build.

## 2. Start

In the folder `undrift`:

```
source /opt/ros/jazzy/setup.bash
ros2 launch examples/gazebo/play.launch.py demo:=true
```

The first line is needed once in every new terminal. With `demo:=true` the vehicle drives a round by itself.

1. **Gazebo** opens and shows the vehicle at the surface.
2. A few seconds later PlotJuggler asks *Start the previously used streaming plugin?* Say **Yes**.
3. It shows a list of topics. **Wait a second** until some of them are marked blue, then press **OK**. The right ones are chosen already.
4. Type **90** into the field **Buffer** on the left and press Enter. PlotJuggler then shows the last 90 seconds instead of 5.

Put the windows next to each other. Ctrl+C in the terminal, or closing Gazebo, ends everything.

## 3. Read the sensors

The tab **Sensors** has one plot for each. Watch them while the vehicle dives:

| Plot | What it measures | What to look for |
|---|---|---|
| Depth | the pressure of the water, here already in metres | rises as the vehicle dives |
| DVL: speed | speed over the seabed, from the echo of four sound beams | x is forward, y left, z up. Negative z: it dives |
| GPS: height | latitude, longitude and height, once per second | **the curve ends as soon as the antenna is under water** |
| Turn rate | how fast the vehicle turns (gyroscope of the IMU) | z leaves zero in every turn |
| Acceleration | what the IMU feels | z is 9.8 even at rest: that is gravity |
| Magnetometer | the field of the earth | x and y change places as the heading changes |

No plot says where the vehicle *is*. Only GPS does, and it is gone when it matters. The rest is the work of undrift, in the tab
**undrift**: the map with the true and the estimated path, and the *error* next to the error that undrift expects of itself.

![The map, the error and the height](../docs/gazebo_undrift.webp)

*The DVL was off for 38 seconds. The estimate (blue) left the true path (yellow) by 6 m, and came back to about 1 m when the DVL
was switched on again.*

## 4. Steer it yourself

Start again without `demo:=true`, or just press a key during the demo. Click into the picture of Gazebo first, so that it gets the keys.

| Key | |
|---|---|
| W, S | faster forward, faster back |
| A, D | turn left, turn right |
| Q, E | sideways to the left, to the right |
| ↑, ↓ | rise, dive |
| X | stop |
| 1 to 4 | switch GPS, DVL, depth, magnetometer off and on again |
| Space | pause |
| Mouse | drag to look around, scroll to zoom |

**Each press changes the speed by a half, and it stays that way**, like the telegraph on a ship. W, W is full speed ahead, and S, S stops
again. So you can let go and look at the curves.

## 5. Try this

1. **Dive to the wreck.** It lies 16 m to the east of the start, where the vehicle looks at first. In the tab *undrift* blue follows
   yellow, although there is no GPS.
2. **Switch the DVL off** (2) under water and go on driving. Its curves stop, and only the IMU is left to tell the speed. *Expected error* grows
   faster and faster, and the blue vehicle leaves the yellow one.
3. **Switch it on again.** Most of the error disappears at once, because undrift also understands which way it must have drifted.
4. **Switch the depth sensor off** (3) and rise. How well does undrift know its height now?
5. **Come up.** GPS is back, and so is the position.

## 6. How it works

The launch file starts these programs. All of them are in [examples/gazebo](../examples/gazebo):

```
Gazebo ──► ros_gz_bridge ──► sensors.py ──► /imu /fix /dvl /depth /mag ──► robot.py ──► /undrift/odometry
   ▲                                                      │                                   │
   └── thrust ── helm.py ◄── keys                         └────────► PlotJuggler ◄────────────┘
```

- **[world.sdf](../examples/gazebo/world.sdf)** is the sea: light, water that carries things below 0 m, and the place on earth.
- **[rov.sdf](../examples/gazebo/rov.sdf)** is the vehicle: its weight, its sensors with their noise, six thrusters, and the drag of the water.
- **[bridge.yaml](../examples/gazebo/bridge.yaml)** lists which topics go from Gazebo to ROS and back. Gazebo has messages of its own, so
  they have to be translated.
- **[sensors.py](../examples/gazebo/sensors.py)** corrects what Gazebo does not know about water: it has no pressure sensor, and its GPS
  works at the bottom of the sea.
- **[helm.py](../examples/gazebo/helm.py)** turns keys into the thrust of the six thrusters. It uses the true position, so a wrong estimate does not
  change the way you drive.
- **[robot.py](../examples/gazebo/robot.py)** is undrift. This is all of it:

```py
rov = Robot(
    IMU("/imu", at=(0.1, 0, 0)),
    GPS("/fix", at=(-0.2, 0, 0.3), frame=LocalFrame(*ZERO)),
    DVL("/dvl", at=(0, 0, -0.14)),
    Depth("/depth", at=(-0.2, 0, 0)),
    Magnetometer("/mag", at=(-0.1, 0, 0), noise=0.2, field=FIELD),
)

run(rov, start, filter="ekf")
```

- **[view.py](../examples/gazebo/view.py)** draws the blue vehicle and the haze, and works out the error.

### Look into the topics

While it runs, open a second terminal and `source /opt/ros/jazzy/setup.bash` there too:

```
ros2 topic list                # what is there
ros2 topic echo /dvl --once    # one whole message
ros2 topic hz /imu             # how often it comes
```

In PlotJuggler, everything under *Timeseries List* can be dragged into a plot. Try `dvl/altitude`, the height above the seabed. *Layout*
saves what you made. The file of this tutorial is [plots.xml](../examples/gazebo/plots.xml).

## 7. Change it

- **Worse sensors:** raise the `stddev` of the gyroscope in `rov.sdf` from 0.002 to 0.02 and start again. undrift assumes a good one, so tell it as
  well: `IMU("/imu", at=(0.1, 0, 0), gyro_noise=2e-3)`. The noise of one reading, divided by the root of the 100 readings per second, gives the number.
- **A wrong mounting position:** set `rpy_deg=(0, 0, 20)` for the DVL in `robot.py`, as if somebody had screwed it on turned by 20 degrees.
  Then look at the map, and at the terminal: undrift complains that `/dvl` disagrees.
- **Another filter:** append `filter:=ukf`.
- **Another world:** add things to `world.sdf`. The seabed is made by
  [make_scenery.py](../examples/gazebo/make_scenery.py), and is 120 m wide. Beyond its edge the DVL hears nothing.
- **Your own sensor:** add it to `rov.sdf`, a line to `bridge.yaml`, and one to `robot.py`. If undrift does not know it, see
  [tutorial 2](2-sensor.md), and for a new type of message [undrift_ros](../ros/undrift_ros/README.md#message-types).

## If it does not work

- **Gazebo stays black, is very slow, or ends at once:** the graphics card may be the problem, often so in WSL and in virtual machines. Let
  the processor draw: `export LIBGL_ALWAYS_SOFTWARE=1`, and start again. On four cores the simulation then runs at about 75 % of real time.
- **Some plots stay empty:** you were faster than the list of topics. Press *Stop* in PlotJuggler, choose *ROS2 Topic Subscriber* in the field
  above, press *Start*, and wait until they are marked blue.
- **Keys do nothing:** click into the picture of Gazebo once. If it is paused, press Space.
- **`Package 'plotjuggler' not found` or `gz: command not found`:** `source /opt/ros/jazzy/setup.bash` is missing in this terminal.
- **Ubuntu 26.04 and ROS 2 Lyrical:** PlotJuggler has no ROS plugin there yet (December 2026), so this tutorial stays with Jazzy.
