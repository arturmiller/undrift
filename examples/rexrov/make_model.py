"""Adapts the RexROV of POSIM for this demo and prints the new model file.

The original floats up with 5.9 kN, has a perfect IMU and no GNSS. Its thrusters
do not push where they should: the pose of each thruster is applied twice, once
for the link and once for the joint. They also have no propeller diameter, so
Gazebo takes 2 cm, and the propellers spin so fast that the vehicle tumbles.

This fixes the thrusters, adds ballast and realistic IMU errors, switches the
GNSS on, and drops the camera.
"""

import sys
import xml.etree.ElementTree as ET

BALLAST = 590.0  # kg, leaves it slightly buoyant
PROPELLER = 0.3  # m
IMU_RATE = 100.0  # Hz
# Per axis: noise of one reading, and size of the bias. A typical MEMS IMU.
GYRO = (2e-4 * IMU_RATE**0.5, 1.5e-3, 5e-4)  # rad/s
ACCEL = (1.5e-3 * IMU_RATE**0.5, 3e-2, 1e-2)  # m/s^2


# Of the magnetometer, in gauss, where the earth has 0.5. The bias is the field of the vehicle.
MAGNETOMETER = (0.003, 0.012, 0.004)
MAGNETOMETER_RATE = 10.0  # Hz


def noise(parent, name, stddev, bias, bias_stddev):
    group = ET.SubElement(parent, name) if name else parent
    for axis in "xyz":
        element = ET.SubElement(ET.SubElement(group, axis), "noise", type="gaussian")
        values = {"mean": 0, "stddev": stddev, "bias_mean": bias, "bias_stddev": bias_stddev}
        for key, value in values.items():
            ET.SubElement(element, key).text = str(value)


def adapt(path):
    ET.register_namespace("gz", "http://gazebosim.org")
    tree = ET.parse(path)
    model = tree.getroot().find("model")

    mass = model.find("link[@name='base_link']/inertial/mass")
    mass.text = str(float(mass.text) + BALLAST)

    for thruster in model.findall("plugin[@name='gz::sim::systems::Thruster']"):
        ET.SubElement(thruster, "propeller_diameter").text = str(PROPELLER)
        joint = thruster.find("joint_name").text
        model.find(f"joint[@name='{joint}']/pose").text = "0 0 0 0 0 0"

    imu = model.find(".//sensor[@type='imu']")
    imu.find("update_rate").text = str(IMU_RATE)
    errors = ET.SubElement(imu, "imu")
    noise(errors, "angular_velocity", *GYRO)
    noise(errors, "linear_acceleration", *ACCEL)

    magnetometer = model.find(".//sensor[@type='magnetometer']")
    magnetometer.find("update_rate").text = str(MAGNETOMETER_RATE)
    magnetometer.remove(magnetometer.find("magnetometer"))  # had a noise of twice the field
    noise(ET.SubElement(magnetometer, "magnetometer"), None, *MAGNETOMETER)

    model.find("plugin[@name='posim::Gnss']/enabled").text = "true"

    for link in model.findall("link"):
        for camera in link.findall("sensor[@type='rgbd_camera']"):
            link.remove(camera)
    for visualize in model.iter("visualize"):
        visualize.text = "false"
    return tree


if __name__ == "__main__":
    adapt(sys.argv[1]).write(sys.stdout, encoding="unicode")
