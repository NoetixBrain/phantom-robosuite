import numpy as np

from robosuite.models.robots.manipulators.manipulator_model import ManipulatorModel
from robosuite.utils.mjcf_utils import xml_path_completion


class AgiBotG2(ManipulatorModel):
    """
    AgiBot G2 — CRS 7-DOF single arm from the G2 bimanual platform.

    Built for the Phantom overlay pipeline so generated data matches the
    AgiBotWorld2026 dataset (G2 + SwiftPicker). robosuite instantiates one
    right-arm model for idn=0 and one left-arm model for idn=1 in the
    "g2_shoulders" setup.

    Args:
        idn (int or str): Number or some other unique identification string for this robot instance
    """

    def __init__(self, idn=0):
        xml = "robots/agibot_g2/robot_right.xml" if int(idn) == 0 else "robots/agibot_g2/robot.xml"
        super().__init__(xml_path_completion(xml), idn=idn)

    @property
    def default_mount(self):
        return "PhantomMount"

    @property
    def default_gripper(self):
        return "SwiftPicker"

    @property
    def default_controller_config(self):
        # Reuse the generic Kinova3 OSC_POSE config (7-DOF arm, same control scheme).
        return "default_kinova3"

    @property
    def init_qpos(self):
        # "Ready" pose reaching down-forward toward the table workspace, near the
        # numerical-IK solutions for both arms' first targets (calibrate_g2 --ik),
        # so OSC converges within the pipeline's 75-step init budget.
        return np.array([1.1, -0.77, 0.45, -1.78, -0.6, -0.34, -0.34])

    @property
    def base_xpos_offset(self):
        return {
            "bins": (-0.5, -0.1, 0),
            "empty": (-0.6, 0, 0),
            "table": lambda table_length: (-0.16 - table_length / 2, 0, 0),
        }

    @property
    def top_offset(self):
        return np.array((0, 0, 1.0))

    @property
    def _horizontal_radius(self):
        return 0.5

    @property
    def arm_type(self):
        return "single"
