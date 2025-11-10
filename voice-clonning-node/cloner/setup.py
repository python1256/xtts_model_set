import pathlib

from setuptools import find_packages, setup

this_dir = pathlib.Path(__file__).parent
with open(this_dir / "requirements.txt") as f:
    requirements = f.read().splitlines()

setup(
    name="cloner",
    version="0.1.0",
    author="Aspire Team",
    description="Worker service that connects to master via Socket.IO and processes images",
    packages=find_packages(),
    include_package_data=True,
    install_requires=requirements,
    python_requires=">=3.10,<3.11",
    entry_points={
        "console_scripts": [
            "start-cloner=cloner.cloner_server:main",
            "start-cloner-init=worker.scripts.init_project:main",
        ]
    },
)
