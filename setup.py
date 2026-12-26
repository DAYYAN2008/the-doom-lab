import sys
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from Cython.Build import cythonize
import numpy as np


class BuildExt(build_ext):
    """Apply compiler-appropriate optimization flags across Windows and POSIX."""

    def build_extensions(self):
        ctype = self.compiler.compiler_type
        for ext in self.extensions:
            if sys.platform == "win32" and ctype == "mingw32":
                # MS_WIN64 is already defined in Python 3.11+ pyconfig.h; omit to avoid redefinition warning.
                ext.extra_compile_args.extend(["-D_AMD64_", "-O2"])
            elif sys.platform == "win32" and ctype == "msvc":
                ext.extra_compile_args.extend(["/O2"])
            else:
                ext.extra_compile_args.extend(["-O3"])
        super().build_extensions()


extensions = [
    Extension(
        name="agent_logic",
        sources=["agent_logic.pyx"],
        include_dirs=[np.get_include()],
        define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")],
    )
]

setup(
    ext_modules=cythonize(extensions, language_level=3),
    cmdclass={"build_ext": BuildExt},
)
