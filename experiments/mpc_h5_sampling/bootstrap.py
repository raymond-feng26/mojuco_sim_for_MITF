"""Resolve NumPy LAPACK before loading other native robotics libraries on Windows."""
import sys
import os,ctypes
if os.name=='nt':ctypes.windll.kernel32.SetErrorMode(0x0001|0x0002)
from pathlib import Path
import numpy as np
np.linalg.inv(np.eye(3))
import runpy
script=Path(__file__).with_name('run.py')
sys.argv[0]=str(script)
runpy.run_path(str(script),run_name='__main__')
