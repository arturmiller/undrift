from setuptools import setup

name = "undrift_ros"

setup(
    name=name,
    version="0.0.1",
    packages=[name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{name}"]),
        (f"share/{name}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    author="Artur Miller",
    maintainer="Artur Miller",
    maintainer_email="noreply@github.com",
    description="ROS 2 node for undrift",
    license="MIT",
    extras_require={"test": ["pytest"]},
)
