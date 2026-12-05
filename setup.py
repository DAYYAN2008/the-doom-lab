import sys
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from Cython.Build import cythonize
import numpy as np


class BuildExt(build_ext):
   """Apply 64-bit MinGW-w64 flags only when building with mingw32 on Windows."""

   def build_extensions(self):
      if sys.platform == "win32" and self.compiler.compiler_type == "mingw32":
         for ext in self.extensions:
            ext.extra_compile_args.extend(["-DMS_WIN64", "-D_AMD64_", "-O2"])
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
