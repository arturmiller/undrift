"""Runs robot_localization on a dive with many settings and compares it with undrift.

usage: python3 compare.py <bag> [speed of the replay]

The settings are chosen afterwards by the smallest error against the truth. In
real life one could not do that, so the numbers favour robot_localization.
undrift runs once, as described in rexrov.py.
"""

import itertools
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import prepare  # noqa: E402
import rexrov  # noqa: E402
from undrift_ros import replay  # noqa: E402
from undrift_ros.convert import seconds  # noqa: E402
from undrift_ros.replay import read  # noqa: E402

# The defaults of robot_localization: position, rotation, velocities, accelerations
NOISE = np.array([0.05, 0.05, 0.06, 0.03, 0.03, 0.06, 0.025, 0.025, 0.04, 0.01, 0.01, 0.02,
                  0.01, 0.01, 0.015])  # fmt: skip


def settings(magnetometer, calibration, pose_noise, velocity_noise):
    noise = NOISE.copy()
    noise[:6] *= pose_noise
    noise[6:] *= velocity_noise
    s = rexrov.start
    state = np.zeros(15)
    state[:3], state[5] = s.position, np.radians(s.yaw_deg)
    std = np.full(15, 0.3)
    std[:3], std[3:5] = s.position_std, np.radians(s.tilt_std_deg)
    std[5], std[6:9] = np.radians(s.yaw_std_deg), s.velocity_std

    def use(*names):
        order = "x y z roll pitch yaw vx vy vz vroll vpitch vyaw ax ay az".split()
        return [n in names for n in order]

    angles = ["roll", "pitch"] + ["yaw"] * magnetometer
    return {
        "use_sim_time": True,
        "frequency": 50.0,
        "sensor_timeout": 0.2,
        "smooth_lagged_data": True,  # needed for the late GNSS
        "history_length": 1.0,
        "publish_tf": False,
        "map_frame": "map",
        "odom_frame": "odom",
        "base_link_frame": "base_link",
        "world_frame": "map",
        "imu0": f"/imu_{calibration}",
        "imu0_config": use(*angles, "vroll", "vpitch", "vyaw"),
        "imu0_queue_size": 100,
        "twist0": "/dvl",
        "twist0_config": use("vx", "vy", "vz"),
        "twist0_queue_size": 50,
        "pose0": "/depth",
        "pose0_config": use("z"),
        "pose0_queue_size": 50,
        "pose1": "/gps",
        "pose1_config": use("x", "y"),
        "pose1_queue_size": 50,
        "initial_state": state.tolist(),
        "initial_estimate_covariance": np.diag(std**2).ravel().tolist(),
        "process_noise_covariance": np.diag(noise).ravel().tolist(),
    }


def run(bag, options, speed, domain):
    """The path that robot_localization publishes: time and position."""
    env = {**os.environ, "ROS_DOMAIN_ID": str(domain)}
    with tempfile.TemporaryDirectory() as folder:
        config = Path(folder) / "ekf.yaml"
        config.write_text(yaml.dump({"ekf_node": {"ros__parameters": options}}))
        quiet = {"env": env, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
        mount = "--x -1.34 --y 0 --z -0.75 --qx 0 --qy 1 --qz 0 --qw 0".split()
        jobs = [
            ["ros2", "run", "tf2_ros", "static_transform_publisher", *mount,
             "--frame-id", "base_link", "--child-frame-id", "dvl"],
            ["ros2", "run", "robot_localization", "ekf_node", "--ros-args", "-r",
             "__node:=ekf_node", "--params-file", str(config)],
            ["ros2", "bag", "record", "-o", f"{folder}/out", "--topics", "/odometry/filtered"],
        ]  # fmt: skip
        running = [subprocess.Popen(j, start_new_session=True, **quiet) for j in jobs]
        time.sleep(4)
        play = ["ros2", "bag", "play", bag, "--clock", "200", "-r", str(speed)]
        subprocess.run(play, stdin=subprocess.DEVNULL, check=True, **quiet)
        time.sleep(1)
        for p in reversed(running):
            os.killpg(p.pid, 2)
            p.wait()
        rows = [
            (seconds(m.header.stamp) - prepare.SHIFT, p.x, p.y, p.z)
            for _, _, m, _ in read(f"{folder}/out", ["/odometry/filtered"])
            for p in [m.pose.pose.position]
        ]
    return np.array(sorted(rows))


def errors(t, position, true):
    path = np.array([np.interp(t, true[:, 0], true[:, i]) for i in (1, 2, 3)]).T
    e = np.linalg.norm(position - path, axis=1)[t > 20]
    return np.sqrt(np.mean(e**2)), e.max()


if __name__ == "__main__":
    source, speed = sys.argv[1], float((sys.argv[2:] or [5])[0])
    true = rexrov.truth(source)
    bag = tempfile.mkdtemp() + "/input"
    prepare.main(source, bag)
    results = {}
    calibrations = [(True, c) for c in ("raw", "gyro_calibrated", "all_calibrated")]
    calibrations += [(False, c) for c in ("raw", "gyro_calibrated")]
    noises = itertools.product((1, 1e-2, 1e-4), (1, 10))
    grid = [(*c, *n) for c, n in itertools.product(calibrations, noises)]

    def job(i):
        path = run(bag, settings(*grid[i]), speed, 10 + i)
        return len(path), *errors(path[:, 0], path[:, 1:], true)

    with ThreadPoolExecutor(2) as pool:
        for case, (n, rms, most) in zip(grid, pool.map(job, range(len(grid))), strict=True):
            name = f"magnetometer {case[0]}, {case[1]}, noise {case[2]:g} {case[3]:g}"
            print(f"{name}: {rms:.2f} m RMS, {most:.2f} m at most, {n} estimates", flush=True)
            results[case] = rms, most

    print("\nerror after 20 s                              RMS   at most")
    for magnetometer in (True, False):
        print("with magnetometer" if magnetometer else "without")
        for calibration in [c for m, c in calibrations if m == magnetometer]:
            cases = {c: r for c, r in results.items() if c[:2] == (magnetometer, calibration)}
            name = calibration.replace("_", " ")
            for label, r in (
                ("default noise", cases[(magnetometer, calibration, 1, 1)]),
                ("best noise", min(cases.values())),
            ):
                print(f"  robot_localization, {name + ', ' + label:32}{r[0]:6.2f} {r[1]:7.2f}")
        for filter in ("ekf", "ukf"):
            track = replay(rexrov.rexrov(magnetometer), source, rexrov.start, filter)
            r = errors(track.t, track.position, true)
            print(f"  undrift, {filter:43}{r[0]:6.2f} {r[1]:7.2f}")
