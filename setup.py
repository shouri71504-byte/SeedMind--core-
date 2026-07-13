from setuptools import setup, find_packages

setup(
    name="seedmind",
    version="0.1.0",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "pyyaml>=6.0",
    ],
    author="SeedMind Research Initiative",
    description="PyTorch implementation of the SeedMind architecture",
)