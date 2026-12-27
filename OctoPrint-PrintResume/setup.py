# coding=utf-8
from setuptools import find_packages, setup

plugin_identifier = "printresume"
plugin_package = "octoprint_printresume"
plugin_name = "OctoPrint-PrintResume"
plugin_version = "0.1.0"
plugin_description = (
    "Crash & Thermal Runaway Print Recovery plugin for OctoPrint. "
    "Continuously checkpoints live G-code position, extrusion, temperatures, and Marlin "
    "planner buffer depth, then generates safe XY-only-homing recovery G-code from the "
    "exact halt point with one click."
)
plugin_author = "d0bz"
plugin_author_email = ""
plugin_url = "https://github.com/d0bz/3d_printing"
plugin_license = "AGPLv3"

plugin_requires = []

setup(
    name=plugin_name,
    version=plugin_version,
    description=plugin_description,
    author=plugin_author,
    author_email=plugin_author_email,
    url=plugin_url,
    license=plugin_license,
    packages=find_packages(exclude=["tests", "tests.*"]),
    package_data={
        plugin_package: [
            "templates/*.jinja2",
            "static/js/*.js",
            "static/css/*.css",
        ]
    },
    include_package_data=True,
    install_requires=plugin_requires,
    extras_require={
        "dev": ["pytest>=7.0.0"],
    },
    python_requires=">=3.8,<4",
    entry_points={
        "octoprint.plugin": [
            f"{plugin_identifier} = {plugin_package}"
        ]
    },
)
