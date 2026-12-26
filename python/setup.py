"""Builds a `py3-none-<platform>` wheel around the prebuilt Blood shared library.

The library has no Python extension module: it is loaded with ctypes. So one wheel per platform
serves every Python 3 version. Build the library first with `make lib` from the repository root.

On macOS the platform is `macosx_15_0_arm64`, Blood's own floor. On Linux the wheel comes out as
`linux_<arch>`, which installs locally; for publishing, `auditwheel repair` replaces that with
the `manylinux` tag the library really satisfies.
"""

import sys
from pathlib import Path

from setuptools import setup
from setuptools.dist import Distribution

try:
    from setuptools.command.bdist_wheel import bdist_wheel
except ImportError:  # setuptools older than 70.1
    from wheel.bdist_wheel import bdist_wheel

HERE = Path(__file__).parent
LIB_DIR = HERE / "src" / "blood_geometry" / "_lib"


class PlatformWheel(bdist_wheel):
    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self):
        _, _, platform = super().get_tag()
        if sys.platform == "darwin":
            platform = "macosx_15_0_arm64"
        return "py3", "none", platform

    def run(self):
        if not any(LIB_DIR.glob("libblood_geometry.*")):
            raise SystemExit(
                f"no shared library in {LIB_DIR}: run `make lib` from the repository root first"
            )
        super().run()


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


setup(distclass=BinaryDistribution, cmdclass={"bdist_wheel": PlatformWheel})
