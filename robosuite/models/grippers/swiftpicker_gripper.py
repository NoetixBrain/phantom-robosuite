"""
AgiBot G2 SwiftPicker gripper.

Single active DOF (sp_inner1) driving the finger; the opposing finger and outer
links are coupled via <equality> constraints in swiftpicker.xml. Joint range is
[-0.91, 0] rad (0 = open, -0.91 = closed).
"""
import numpy as np

from robosuite.models.grippers.gripper_model import GripperModel
from robosuite.utils.mjcf_utils import xml_path_completion


class SwiftPickerGripperBase(GripperModel):
    """
    SwiftPicker gripper (base). Exposes the raw actuated joints.

    Args:
        idn (int or str): unique identification string for this gripper instance
    """

    def __init__(self, idn=0):
        super().__init__(xml_path_completion("grippers/swiftpicker.xml"), idn=idn)

    def format_action(self, action):
        return action

    @property
    def init_qpos(self):
        # start open (inner1 = 0); the other joints are equality-coupled
        return np.array([0.0])

    @property
    def _important_geoms(self):
        return {
            "left_finger": ["sp_lfinger_col", "sp_louter_col"],
            "right_finger": ["sp_rfinger_col", "sp_router_col"],
            "left_fingerpad": ["sp_lfinger_col"],
            "right_fingerpad": ["sp_rfinger_col"],
        }


class SwiftPickerGripper(SwiftPickerGripperBase):
    """1-DOF driver variant used by the Phantom pipeline."""

    def format_action(self, action):
        """
        Incremental open/close, matching the Robotiq real-kinova convention.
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
