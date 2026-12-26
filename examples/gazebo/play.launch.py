"""Starts everything. From the folder of the repository:

ros2 launch examples/gazebo/play.launch.py [demo:=true] [filter:=ukf]
"""

import os
from pathlib import Path

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    RegisterEventHandler,
    Shutdown,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def script(name, *arguments):
    return ExecuteProcess(cmd=["python3", str(HERE / name), *arguments], output="screen")


def generate_launch_description():
    # undrift and its node are used from this folder, so nothing has to be built
    paths = [ROOT / "src", ROOT / "ros/undrift_ros", os.environ.get("PYTHONPATH", "")]
    os.environ["PYTHONPATH"] = os.pathsep.join(map(str, paths))
    os.environ["GZ_SIM_RESOURCE_PATH"] = str(HERE)

    demo, plots, name = (LaunchConfiguration(n) for n in ("demo", "plots", "filter"))
    first_message = ExecuteProcess(
        cmd=["ros2", "topic", "echo", "--once", "/undrift/error", "std_msgs/msg/Float64"],
        output="log", condition=IfCondition(plots),
    )  # fmt: skip
    plotjuggler = Node(
        package="plotjuggler", executable="plotjuggler",
        arguments=["--nosplash", "--buffer_size", "120", "--layout", str(HERE / "plots.xml")],
    )  # fmt: skip
    return LaunchDescription([
        DeclareLaunchArgument("demo", default_value="false", description="drive by itself"),
        DeclareLaunchArgument("plots", default_value="true", description="open PlotJuggler"),
        DeclareLaunchArgument("filter", default_value="ekf", description="ekf, ukf or particles"),
        ExecuteProcess(cmd=["gz", "sim", "-s", "-r", str(HERE / "world.sdf")], output="screen"),
        # Window 1: Gazebo. Closing it ends everything
        ExecuteProcess(
            cmd=["gz", "sim", "-g", "--gui-config", str(HERE / "gui.config")],
            output="screen", on_exit=Shutdown(),
        ),
        # Window 2: PlotJuggler, as soon as there is something to show
        first_message,
        RegisterEventHandler(OnProcessExit(target_action=first_message, on_exit=[plotjuggler])),
        Node(package="ros_gz_bridge", executable="parameter_bridge",
             parameters=[{"config_file": str(HERE / "bridge.yaml")}]),
        script("sensors.py"),
        script("helm.py", PythonExpression(["'demo' if '", demo, "' == 'true' else 'keys'"])),
        script("robot.py", name),
        script("view.py"),
    ])  # fmt: skip
