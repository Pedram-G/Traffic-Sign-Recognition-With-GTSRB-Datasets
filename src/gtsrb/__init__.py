"""GTSRB traffic-sign recognition with leakage-free evaluation."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("gtsrb-traffic-sign-recognition")
except PackageNotFoundError:  # running from a source tree without installing
    __version__ = "1.1.0"
