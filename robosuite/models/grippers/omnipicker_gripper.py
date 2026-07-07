"""
AgiBot G2 OmniPicker gripper.

Single active DOF driving the inner finger. The remaining linkage joints are
coupled in omnipicker.xml using the mimic ratios from GenieSim's xacro.
"""
import numpy as np

from robosuite.models.grippers.gripper_model import GripperModel
from robosuite.utils.mjcf_utils import xml_path_completion


class OmniPickerGripperBase(GripperModel):
    """OmniPicker gripper base class."""

    def __init__(self, idn=0):
        super().__init__(xml_path_completion("grippers/omnipicker.xml"), idn=idn)

    def format_action(self, action):
        return action

    @property
    def init_qpos(self):
        # start open (inner1 = 0); the other joints are equality-coupled
        return np.array([0.0])

    @property
    def _important_geoms(self):
        return {
            "left_finger": ["op_inner1_col", "op_inner2_col"],
            "right_finger": ["op_outer1_col", "op_outer2_col"],
            "left_fingerpad": ["op_inner2_col"],
            "right_fingerpad": ["op_outer2_col"],
        }


class OmniPickerGripper(OmniPickerGripperBase):
    """1-DOF driver variant used by the Phantom pipeline."""

    def format_action(self, action):
        """
        Incremental open/close, matching the SwiftPicker convention.
        -1 => open, +1 => closed.
        """
        assert len(action) == 1
        self.current_action = np.clip(self.current_action + self.speed * np.sign(action), -1.0, 1.0)
        return self.current_action

    @property
    def speed(self):
        return 0.01

    @property
    def dof(self):
        return 1
