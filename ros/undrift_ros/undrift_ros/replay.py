"""Run undrift on a recording, as fast as possible and without a node."""

from __future__ import annotations

from rclpy.serialization import deserialize_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
from rosidl_runtime_py.utilities import get_message

from .convert import to_message


def read(path, topics=None):
    """Yields topic, type name, message and time of arrival in seconds."""
    reader = SequentialReader()
    reader.open(StorageOptions(uri=str(path)), ConverterOptions("", ""))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    wanted = {t: get_message(n) for t, n in types.items() if topics is None or t in topics}
    while reader.has_next():
        topic, data, t = reader.read_next()[:3]
        if topic in wanted:
            yield topic, types[topic], deserialize_message(data, wanted[topic]), 1e-9 * t


def replay(robot, path, start, filter="ekf"):
    """The track for a bag. All sensors need a mounting position, TF is not used here."""
    sensors = {**robot.imus, **robot.sensors, **robot.inputs}
    messages = (
        to_message(topic, name, msg, sensors[topic], now)
        for topic, name, msg, now in read(path, sensors)
    )
    return robot.run(messages, start, filter)
