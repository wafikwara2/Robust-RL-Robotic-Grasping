from dataclasses import dataclass

@dataclass(frozen=True)
class ContactDesign:
    name: str
    finger_friction_mult: float
    finger_joint_damping_mult: float
    finger_solref_time: float
    finger_solref_damp_ratio: float = 1.0
    finger_size_y_mult: float = 1.0


CONTACT_DESIGNS = {
    "rigid": ContactDesign(
        name="rigid",
        finger_friction_mult=1.00,
        finger_joint_damping_mult=1.00,
        finger_solref_time=0.0080,
        finger_solref_damp_ratio=1.0,
        finger_size_y_mult=1.00,
    ),
    "soft_pad": ContactDesign(
        name="soft_pad",
        finger_friction_mult=1.20,
        finger_joint_damping_mult=1.15,
        finger_solref_time=0.0150,
        finger_solref_damp_ratio=1.0,
        finger_size_y_mult=1.08,
    ),
    "compliant": ContactDesign(
        name="compliant",
        finger_friction_mult=1.10,
        finger_joint_damping_mult=1.35,
        finger_solref_time=0.0150,
        finger_solref_damp_ratio=1.0,
        finger_size_y_mult=1.05,
    ),
    "hybrid": ContactDesign(
        name="hybrid",
        finger_friction_mult=1.18,
        finger_joint_damping_mult=1.10,
        finger_solref_time=0.0115,
        finger_solref_damp_ratio=1.0,
        finger_size_y_mult=1.04,
    ),
}
