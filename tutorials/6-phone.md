# 6. Your phone as a robot

Your phone has an IMU, a compass, GPS and a camera. Send them to your computer, and watch undrift find out where the phone is.
There is no app to install, the browser of the phone is enough.

![The phone in space, with the way it was moved](../docs/phone.webp)

*This picture is from a pretended phone. Yours looks the same.*

You need [git and uv](1-install.md#the-examples), and a phone in the same Wi-Fi as your computer.

```
git clone https://github.com/arturmiller/undrift
cd undrift
uv run examples/phone/serve.py
```

1. A page with a QR code opens. **Scan it** with the camera of the phone.
2. The phone **warns** that the connection is not private. That is expected: your computer made its own certificate, and nobody vouches for it.
   Choose *Advanced* and go on (Chrome), or *Show Details* and *visit this website* (Safari).
3. **Put the phone on the table** and tap *Start*. Allow motion and location if it asks.

The phone appears on your computer as soon as it lies still.

## Try this

1. **Turn the phone in your hand.** The one on the screen follows. This works best, because gravity and the
   compass correct the gyroscope all the time.
2. **Move it 30 cm across the table and let it rest.** Compare with a ruler.
3. **Wave it around for ten seconds.** The position runs away. The IMU measures acceleration, and undrift has to add that up
   twice, together with every small error. *Expected error* tells you so.
4. **Press 3 to switch "Standing still" off** and do the second experiment again. It is not a device but something undrift
   *knows*: a phone at rest has no speed, and one in a hand is slow. See how much that is worth.
5. **Go for a walk.** Outdoors GPS holds the position in place. The yellow dots are what GPS says. The phone needs a connection, see
   [below](#without-the-warning-and-outdoors), and its page has to stay open.

## Look at the marker

![The phone looks at the marker on the screen of the computer](../docs/marker.webp)

*Pretended as well.*

Indoors nothing tells the phone where it is, so the position drifts. That is why the page shows a large
black and white square, the marker. As long as the camera sees it, the position should be good to a few centimetres.

1. **Measure the black square** with a ruler, and type the width in centimetres below it. Your browser remembers it.
2. **Hold the phone upright about 1 m in front of the computer**, so that its camera sees the marker, and still for a
   second. Allow the camera. The computer appears in the picture as well.
3. **Move the phone around.** The yellow line means that the marker is in view.
4. **Turn away for five seconds.** The position drifts, and *Expected error* grows. **Turn back:** it jumps to where it belongs.
5. **Press 4** to do the same without turning away.

The pictures go to your computer, are searched for the marker there, and are not stored. The camera is off while no
marker is shown (*Hide marker*).

**On a stage:** choose *Marker in its own window* and leave that window on the laptop. The other one goes to the projector. The camera
must not see two markers, so extend the screen instead of mirroring it. Measure the square again in its new window.

undrift is told the size of the marker and the angle of a usual lens. Neither is exact, and pictures arrive late by an unknown time.
So the [marker sensor](../examples/phone/marker.py) lets undrift learn all three along the way.

## How it is described

The whole robot, from [phone.py](../examples/phone/phone.py):

```py
class StandingStill(Sensor):
    dim = 6
    noise = 0.01

    @staticmethod
    def h(x):
        return np.concatenate([x.velocity_w(), x.angular_velocity_b])


Robot(
    IMU(
        "/imu",
        at=MIDDLE,
        rpy_deg=(0, 0, -90),
        gyro_noise=1e-2,
        accel_noise=1e-2,
        gyro_bias=0.02,
        accel_bias=Vector(3, start=0.1, drift=1e-3),
    ),
    GPS("/fix", at=MIDDLE, offset=1.5),
    Compass("/compass", bias_deg=10.0, bias_walk=0.01),
    StandingStill("/still"),
    InAHand("/hand"),
    WalkingSpeed("/speed"),
    Marker("/marker"),
    max_delay=3.0,
)
```

Everything else in that file deals with browsers. iPhones report the acceleration with the opposite sign, and documents
disagree about which turn rate is which. Instead of asking for the model, the program finds out: the phone
also reports its orientation, and only one way to read the sensors fits to that.

## Without the warning, and outdoors

Browsers give sensor data only to pages with https. If the phone does not let you pass the warning, or is not in the same network:

- **Hotspot.** Let the computer join the Wi-Fi of the phone and start again. Works anywhere, also where a guest network keeps
  devices apart. It needs no mobile data.
- **Cable, Android only.** Switch on USB debugging, then run `adb reverse tcp:8443 tcp:8443` and
  `uv run examples/phone/serve.py --plain`. Open the printed address on the phone. No warning.
- **Tunnel.** Run `uv run examples/phone/serve.py --plain`, and in a second terminal
  `cloudflared tunnel --url http://localhost:8443`. Open its address on the phone, with the end of the printed one (`/...`).
  No warning, and it works over mobile data. Your position then passes through the servers of Cloudflare.

## If it does not work

- **The phone cannot open the page:** the firewall of the computer may block it. Allow Python for private networks. If the address is not the
  one of your computer, for example because of a VPN, set it: `--address 192.168.1.23`. In WSL, run it in
  Windows instead.
- **"No motion data":** some browsers hide the sensors. Try Chrome or Safari.
- **The heading is wrong:** metal and magnets, also those in a case, mislead the compass. Press 2 to switch it off.
- **The marker is not found:** go closer, avoid reflections on the screen, and make it brighter. The white border has to be visible.
- **The position jumps while the marker is in view:** measure the square again. If the camera sees a second marker, for example on
  the projector, hide that one.
- **GPS says "unused":** indoors it is often 20 m off or more. undrift is better without it then.
- **No phone at hand:** `uv run examples/phone/serve.py --pretend table`, `walk` or `stage`.
- **You want to look into it:** `--record my.jsonl` writes everything undrift gets to a file, and `--replay my.jsonl` plays it again. Pictures
  are not in it, but your position is, if GPS was allowed.
