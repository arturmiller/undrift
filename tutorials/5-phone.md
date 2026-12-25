# 5. Your phone as a robot

Your phone has an IMU, a compass and GPS. Send them to your computer, and watch undrift find out where the phone is.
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
3. **Wave it around for ten seconds.** The position runs away, by metres. The IMU measures acceleration, and undrift has to add that up
   twice, together with every small error. *Expected error* tells you so.
4. **Press 3 to switch "Standing still" off** and do the second experiment again. It is not a device but something undrift
   *knows*: a phone at rest has no speed. See how much that is worth.
5. **Go for a walk.** Outdoors GPS holds the position in place. The yellow dots are what GPS says. The phone needs a connection, see
   [below](#without-the-warning-and-outdoors), and its page has to stay open.

## How it is described

The whole robot, from [phone.py](../examples/phone/phone.py):

```py
@sensor(dim=6, noise=0.01)
def standing_still(x):
    return np.concatenate([x.velocity, x.angular_velocity])


Robot(
    IMU(
        "/imu",
        at=MIDDLE,
        rpy_deg=(0, 0, -90),
        gyro_noise=1e-2,
        accel_noise=1e-2,
        gyro_bias=0.02,
        accel_bias=0.1,
        accel_bias_walk=1e-3,
    ),
    GPS("/fix", at=MIDDLE, offset=1.5),
    Compass("/compass", bias_deg=10.0, bias_walk=0.01),
    standing_still("/still"),
    walking_speed("/speed"),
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
- **GPS says "unused":** indoors it is often 20 m off or more. undrift is better without it then.
- **No phone at hand:** `uv run examples/phone/serve.py --pretend table`, or `walk`.
