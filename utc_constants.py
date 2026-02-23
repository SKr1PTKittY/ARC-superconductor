"""
UTC Constants - Single Source of Truth
All constants derived from: cosh(delta_h) = pi/sqrt(3)
"""
import math
import numpy as np

PI = math.pi
SQRT3 = math.sqrt(3)
COSH_DELTA = PI / SQRT3
DELTA_H = math.acosh(COSH_DELTA)
SINH_DELTA = math.sinh(DELTA_H)
TANH_DELTA = math.tanh(DELTA_H)
SECH_DELTA = 1.0 / COSH_DELTA
CSCH_DELTA = 1.0 / SINH_DELTA
COTH_DELTA = 1.0 / TANH_DELTA

TANH_SQUARED = TANH_DELTA ** 2
SECH_SQUARED = SECH_DELTA ** 2
SINH_SQUARED = SINH_DELTA ** 2
COSH_SQUARED = COSH_DELTA ** 2
