from setuptools import find_packages, setup

package_name = "rune_detector"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages",
         ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", ["config/detector.yaml"]),
        ("share/" + package_name + "/launch", ["launch/detector.launch.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="adh-a-a",
    maintainer_email="adh-a-a@example.com",
    description="Standalone rune target detector (ROS topic or local image).",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "detector_node = rune_detector.detector_node:main",
        ],
    },
)
