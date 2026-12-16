from pathlib import Path

from setuptools import Extension, setup

import numpy
from Cython.Build import cythonize


Path("monotonic_align").mkdir(exist_ok=True)
extension = Extension("monotonic_align.core", ["core.pyx"], include_dirs=[numpy.get_include()])
setup(name="monotonic_align", packages=[], ext_modules=cythonize([extension], language_level=3))
