"""Custom-equation example: saturation with a tighter finite-depth envelope.

Select with --teacher-cost depth_models.teacher_plugin_example:SaturatingTeacher.
Standard experiments use --teacher-cost saturating. This example inherits the
canonical cost/parameter implementation and overrides only the certified bounds.
It supports the same fixed/bilevel/joint modes, initial values and parameter LRs.
"""
import math
from .teacher_equations import SaturatingTeacher as BuiltinSaturatingTeacher


class SaturatingTeacher(BuiltinSaturatingTeacher):
    def raw_bounds(self, K, ranges):
        lower = -ranges["gamma"][1] * (1-math.exp(-ranges["eta"][1]*(K-1)))
        return lower, 1.

