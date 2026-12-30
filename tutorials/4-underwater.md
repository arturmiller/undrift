# 4. Steer an underwater vehicle

Drive a simulated vehicle with the keyboard, and watch undrift find out where it is.

![The vehicle in yellow and the estimate in blue](../docs/underwater.webp)

You need [git and uv](1-install.md#the-examples), and a browser.

```
git clone https://github.com/arturmiller/undrift
cd undrift
uv run examples/underwater/play.py
```

A page opens in your browser. If not, open the address that the program prints, usually
<http://localhost:8000>. Stop with Ctrl+C.

**Yellow** is where the vehicle is. Only the simulation knows that. **Blue** is where undrift thinks it is, and undrift gets nothing but the
readings of the sensors.

| Key | |
|---|---|
| W, S | forward, back |
| A, D | turn left, turn right |
| Q, E | sideways to the left, to the right |
| ↑, ↓ | rise, dive |
| 1 to 4 | switch a sensor off and on again |
| Mouse | drag to look around, scroll to zoom |

## Try this

1. **Watch the start.** undrift was told a wrong position on purpose, 3 m away and turned by 10 degrees. At the
   surface there is GPS, so blue finds yellow within seconds. Drive a bit, then it also learns the heading.
2. **Dive.** Hold ↓ for a few seconds. There is no GPS under water, but blue stays close. The DVL measures the
   speed over the seabed with sound, and undrift adds it up.
3. **Press 2 to switch the DVL off** and go on driving. Now only the IMU is left, and the two drift apart, slowly at first and
   then faster and faster. *Expected error* grows as well: undrift knows that it does not know.
4. **Press 2 again.** Blue jumps back most of the way. undrift does not only learn the speed again. It also
   understands which way it must have drifted in the meantime.
5. **Switch the magnetometer off** (4) right at the start, dive, and drive in long straight lines. The
   heading is now less sure, so the error grows with the distance.
6. **Come up** (↑). With GPS the error is gone within seconds.

## Change it

Everything undrift is told is at the top of [play.py](../examples/underwater/play.py):

```py
SENSORS = {
    "GPS": GPS("/fix", at=(0.0, 0.0, 0.3)),
    "DVL": DVL("/dvl", at=(0.0, 0.0, -0.2), rpy_deg=(180, 0, 0)),
    "Depth": Depth("/depth", at=(-0.3, 0.0, 0.1)),
    "Magnetometer": Magnetometer("/mag", at=(0.2, 0.0, 0.1), field=FIELD, bias=0.05),
}
```

- **Your own sensor:** add one from [tutorial 2](2-sensor.md), and its topic to `EVERY`, which says in which step it measures. It appears in the page
  with a key of its own.
- **A lost vehicle:** set `yaw_std_deg=100` and `velocity_std=2` in `start`, and any `yaw_deg` you like. Then run
  `uv run examples/underwater/play.py particles`. The particle filter tries all headings until one fits.
- **Another filter:** `ekf`, `ukf` and `particles` are built in, or [make your own](3-filter.md).

## The same in Gazebo

The simulation above is small and friendly. [Gazebo](https://gazebosim.org) is a real robot simulator. Here you steer the RexROV, a vehicle of more than
two tonnes with eight thrusters, in [POSIM](https://github.com/IOES-Lab/POSIM), and undrift runs as a ROS 2 node. The page is the
same.

You need [Docker](https://docs.docker.com/get-docker/), 25 GB of disk space, and patience for a download of 6 GB. In the folder
`undrift`:

```
docker run --rm -it --init --shm-size=1g -p 127.0.0.1:8000:8000 -e LIBGL_ALWAYS_SOFTWARE=1 \
  -v "$PWD":/undrift --entrypoint bash ioeslab/posim:1.2.0 /undrift/examples/rexrov/play.sh
```

Then open <http://localhost:8000>. The vehicle appears after about a minute. It is slower than the small
one, and on two processor cores the time in the simulation runs at about 70 % of the real one. Append `ukf` or
`particles` for another filter. More about [the RexROV and what was changed in it](../examples/rexrov/README.md).

The window of Gazebo itself, and the curves of all sensors in a second one, are in [tutorial 6](6-gazebo.md).

## If it does not work

- **The page says "Waiting for the first measurements":** Gazebo is still starting. If it takes longer than three
  minutes, look at `docker exec <container> tail /tmp/posim.log`.
- **Keys do nothing:** click on the page once, so that it gets them.
- **It is jerky:** close other tabs with 3D pages, or make the window smaller.
