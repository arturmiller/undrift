"""The files of the simulation in Gazebo have to agree with each other. It needs no ROS."""

import importlib.util
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

FOLDER = Path(__file__).parent.parent / "examples/gazebo"
VEHICLE = ET.parse(FOLDER / "rov.sdf").getroot().find("model")
SENSORS = {
    "/imu": "imu",
    "/fix": "gps",
    "/dvl": "dvl",
    "/depth": "altimeter",
    "/mag": "magnetometer",
}


@pytest.fixture(scope="module")
def robot():
    spec = importlib.util.spec_from_file_location("gazebo_robot", FOLDER / "robot.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_undrift_knows_where_the_sensors_are(robot):
    sensors = {**robot.rov.imus, **robot.rov.sensors}
    assert set(sensors) == set(SENSORS)
    for topic, sensor in sensors.items():
        pose = VEHICLE.find(f"link/sensor[@name='{SENSORS[topic]}']/pose").text.split()
        np.testing.assert_allclose(sensor.at, np.array(pose[:3], dtype=float), err_msg=topic)
        np.testing.assert_allclose(sensor.R_mount, np.eye(3), err_msg=topic)


def test_undrift_knows_where_on_earth_it_is(robot):
    place = ET.parse(FOLDER / "world.sdf").getroot().find("world/spherical_coordinates")
    found = [float(place.find(n).text) for n in ("latitude_deg", "longitude_deg", "elevation")]
    np.testing.assert_allclose(robot.ZERO, found)


def test_bridge_carries_all_sensors_and_thrusters():
    bridge = (FOLDER / "bridge.yaml").read_text(encoding="utf-8")
    topics = set(re.findall(r"gz_topic_name: (\S+)", bridge))
    assert {sensor.find("topic").text for sensor in VEHICLE.iter("sensor")} <= topics
    joints = {joint.get("name") for joint in VEHICLE.findall("joint")}
    assert len(joints) == 6
    assert {f"/model/rov/joint/{name}/cmd_thrust" for name in joints} <= topics
    ros = set(re.findall(r"ros_topic_name: /thrust/(\S+)", bridge))
    assert ros == joints


def test_plots_only_show_topics_that_are_recorded():
    root = ET.parse(FOLDER / "plots.xml").getroot()
    topics = root.find(".//selected_topics").get("value").split(";")
    curves = [
        value
        for curve in root.iter("curve")
        for key, value in curve.attrib.items()
        if key != "color" and value.startswith("/")
    ]
    assert len(curves) > 10
    for name in curves:
        assert any(name.startswith(f"{topic}/") for topic in topics), name
