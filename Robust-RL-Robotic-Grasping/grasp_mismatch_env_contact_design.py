import numpy as np
import gymnasium as gym
from gymnasium import spaces
from dataclasses import dataclass
import mujoco

from contact_designs import CONTACT_DESIGNS


@dataclass
class GraspEnvConfig:
    # Simulation
    frame_skip: int = 10
    episode_length: int = 200

    # Reset
    ee_z_home: float = 0.10
    object_xy_range: float = 0.03
    object_z: float = 0.052
    reset_settle_steps: int = 80

    # v2 XML fingers are at x=+0.03, so use grasp point = ee_site + offset
    ee_grasp_offset: tuple[float, float, float] = (0.03, 0.0, 0.0)

    # Task thresholds
    reach_threshold: float = 0.08
    grip_close_threshold: float = 0.80
    grasp_release_threshold: float = 0.60
    contact_drop_tolerance: int = 3

    target_lift: float = 0.02
    hold_steps: int = 5

    # Control scaling
    stage_step: float = 0.02
    grip_speed: float = 0.25

    # Grasp strictness (train lenient, eval strict)
    require_both_fingers: bool = False

    # Reward weights (base)
    K_REACH: float = 2.0
    K_GRASP_EVENT: float = 1.0
    K_LIFT_DDELTA: float = 12.0
    SUCCESS_BONUS: float = 20.0
    SUCCESS_TIME_BONUS: float = 0.5

    LAMBDA_A: float = 0.03
    LAMBDA_DA: float = 0.01
    K_SLIP: float = 0.6

    # Fixed shaping (progress/event based only)
    close_shaping_dist: float = 0.03
    close_min_closure: float = 0.50
    K_CLOSE_PROG: float = 2.0
    K_CONTACT_EVENT: float = 0.5
    K_LIFT_NEAR: float = 6.0

    A3_PEN_SCALE: float = 0.05

    # Physics mismatch / domain randomization
    enable_domain_randomization: bool = True
    friction_scale_range: tuple[float, float] = (0.7, 1.4)
    mass_mult_range: tuple[float, float] = (0.7, 1.5)
    damping_mult_range: tuple[float, float] = (0.7, 1.5)
    solref_time_range: tuple[float, float] = (0.008, 0.015)


class GraspMismatchEnv(gym.Env):
    metadata = {"render_modes": [None]}
    VERSION = "ENV_V4_CONTACT_DESIGN"

    def __init__(
        self,
        xml_path: str,
        render_mode=None,
        config: GraspEnvConfig | None = None,
        contact_design: str = "rigid",
        finger_geom_names: tuple[str, str] = ("finger_left_geom", "finger_right_geom"),
        finger_joint_names: tuple[str, str] = ("finger_left_slide", "finger_right_slide"),
    ):
        super().__init__()
        self.xml_path = str(xml_path)
        self.render_mode = render_mode
        self.config = config or GraspEnvConfig()
        self._ee_offset = np.array(self.config.ee_grasp_offset, dtype=np.float64)

        if contact_design not in CONTACT_DESIGNS:
            raise ValueError(f"Unknown contact_design='{contact_design}'. Choices: {list(CONTACT_DESIGNS)}")

        self.contact_design_name = str(contact_design)
        self.contact_design = CONTACT_DESIGNS[self.contact_design_name]
        self.finger_geom_names = tuple(finger_geom_names)
        self.finger_joint_names = tuple(finger_joint_names)

        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)

        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(16,), dtype=np.float32)

        def jid(name): return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        def aid(name): return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        def gid(name): return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
        def bid(name): return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        def sid(name): return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)

        # joints
        self.j_slide_x = jid("slide_x")
        self.j_slide_y = jid("slide_y")
        self.j_slide_z = jid("slide_z")
        self.j_fL = jid("finger_left_slide")
        self.j_fR = jid("finger_right_slide")

        # actuators
        self.a_slide_x = aid("act_slide_x")
        self.a_slide_y = aid("act_slide_y")
        self.a_slide_z = aid("act_slide_z")
        self.a_fL = aid("act_finger_left")
        self.a_fR = aid("act_finger_right")

        # ids
        self.ee_site = sid("ee")
        self.object_body = bid("object")
        self.object_free_joint = jid("object_free")
        self.g_obj = gid("object_geom")
        self.g_fL = gid(self.finger_geom_names[0])
        self.g_fR = gid(self.finger_geom_names[1])

        required = [
            ("slide_x", self.j_slide_x), ("slide_y", self.j_slide_y), ("slide_z", self.j_slide_z),
            ("finger_left_slide", self.j_fL), ("finger_right_slide", self.j_fR),
            ("act_slide_x", self.a_slide_x), ("act_slide_y", self.a_slide_y), ("act_slide_z", self.a_slide_z),
            ("act_finger_left", self.a_fL), ("act_finger_right", self.a_fR),
            ("ee", self.ee_site), ("object", self.object_body), ("object_free", self.object_free_joint),
            ("object_geom", self.g_obj), (self.finger_geom_names[0], self.g_fL), (self.finger_geom_names[1], self.g_fR),
        ]
        for name, idx in required:
            if idx < 0:
                raise RuntimeError(f"XML mismatch: missing '{name}' in {self.xml_path}")

        # ranges
        self.stage_joint_ids = (self.j_slide_x, self.j_slide_y, self.j_slide_z)
        self.stage_ranges = [tuple(self.model.jnt_range[j]) for j in self.stage_joint_ids]
        self.finger_range = tuple(self.model.jnt_range[self.j_fL])

        # free joint addresses
        self.obj_qpos_adr = int(self.model.jnt_qposadr[self.object_free_joint])
        self.obj_dof_adr = int(self.model.jnt_dofadr[self.object_free_joint])

        def joint_dof_count(j: int) -> int:
            jt = int(self.model.jnt_type[j])
            if jt == int(mujoco.mjtJoint.mjJNT_FREE):
                return 6
            if jt == int(mujoco.mjtJoint.mjJNT_BALL):
                return 3
            return 1

        self.ctrl_joint_ids = [self.j_slide_x, self.j_slide_y, self.j_slide_z, self.j_fL, self.j_fR]
        self.ctrl_dof_ids = []
        for j in self.ctrl_joint_ids:
            dof_adr = int(self.model.jnt_dofadr[j])
            for k in range(joint_dof_count(j)):
                self.ctrl_dof_ids.append(dof_adr + k)

        self.finger_joint_ids = [jid(n) for n in self.finger_joint_names]
        self.finger_dof_ids = [int(self.model.jnt_dofadr[j]) for j in self.finger_joint_ids]

        # nominal full-model baselines
        self._nom_geom_friction = self.model.geom_friction.copy()
        self._nom_geom_solref = self.model.geom_solref.copy()
        self._nom_geom_size = self.model.geom_size.copy()
        self._nom_body_mass = self.model.body_mass.copy()
        self._nom_body_inertia = self.model.body_inertia.copy()
        self._nom_dof_damping = self.model.dof_damping.copy()

        # convenient nominal subsets
        self._nom_fric_obj = self.model.geom_friction[self.g_obj].copy()
        self._nom_fric_fL = self.model.geom_friction[self.g_fL].copy()
        self._nom_fric_fR = self.model.geom_friction[self.g_fR].copy()

        self._nom_solref_obj = self.model.geom_solref[self.g_obj].copy()
        self._nom_solref_fL = self.model.geom_solref[self.g_fL].copy()
        self._nom_solref_fR = self.model.geom_solref[self.g_fR].copy()

        self._nom_mass = float(self.model.body_mass[self.object_body])
        self._nom_inertia = self.model.body_inertia[self.object_body].copy()

        # Apply contact design once, then save "design baseline"
        self._apply_contact_design()

        self._design_geom_friction = self.model.geom_friction.copy()
        self._design_geom_solref = self.model.geom_solref.copy()
        self._design_geom_size = self.model.geom_size.copy()
        self._design_body_mass = self.model.body_mass.copy()
        self._design_body_inertia = self.model.body_inertia.copy()
        self._design_dof_damping = self.model.dof_damping.copy()

        # state
        self._rng = np.random.default_rng(0)
        self._step_count = 0
        self._stage_target = np.zeros(3, dtype=np.float32)
        self._grip_closure = 0.0
        self._object_z0 = float(self.config.object_z)

        self._hold_count = 0
        self._prev_action = np.zeros(4, dtype=np.float32)
        self._prev_lift = 0.0

        self._grasp_latched = False
        self._contact_drop_count = 0
        self._prev_grasped = False
        self._prev_contact_ok = False

        self._manual_mechanics: dict | None = None
        self._theta = {
            "fric_scale": 1.0,
            "mass_mult": 1.0,
            "damp_mult": 1.0,
            "solref_time": float(self._design_geom_solref[self.g_obj][0]),
            "contact_design": self.contact_design_name,
        }

    # ---------------------------
    # model helpers
    # ---------------------------
    def _set_joint_qpos(self, joint_id: int, value: float):
        adr = int(self.model.jnt_qposadr[joint_id])
        self.data.qpos[adr] = float(value)

    def _joint_qpos(self, joint_id: int) -> float:
        adr = int(self.model.jnt_qposadr[joint_id])
        return float(self.data.qpos[adr])

    def _set_object_pose(self, pos_xyz: np.ndarray, quat_wxyz=None):
        if quat_wxyz is None:
            quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.data.qpos[self.obj_qpos_adr:self.obj_qpos_adr + 3] = pos_xyz.astype(np.float64)
        self.data.qpos[self.obj_qpos_adr + 3:self.obj_qpos_adr + 7] = np.asarray(quat_wxyz, dtype=np.float64)

    def _zero_object_vel(self):
        self.data.qvel[self.obj_dof_adr:self.obj_dof_adr + 6] = 0.0

    def _ee_pos(self):
        return self.data.site_xpos[self.ee_site].copy() + self._ee_offset

    def _obj_pos(self):
        return self.data.xpos[self.object_body].copy()

    def _dist(self) -> float:
        return float(np.linalg.norm(self._ee_pos() - self._obj_pos()))

    def _lift(self) -> float:
        return float(self._obj_pos()[2] - self._object_z0)

    def _contact_flags(self) -> tuple[bool, bool]:
        left = False
        right = False
        for i in range(int(self.data.ncon)):
            c = self.data.contact[i]
            g1 = int(c.geom1)
            g2 = int(c.geom2)
            if (g1 == self.g_obj and g2 == self.g_fL) or (g2 == self.g_obj and g1 == self.g_fL):
                left = True
            if (g1 == self.g_obj and g2 == self.g_fR) or (g2 == self.g_obj and g1 == self.g_fR):
                right = True
        return left, right

    # ---------------------------
    # mechanics / contact design
    # ---------------------------
    def _apply_contact_design(self):
        # reset whole model to nominal first
        self.model.geom_friction[:] = self._nom_geom_friction
        self.model.geom_solref[:] = self._nom_geom_solref
        self.model.geom_size[:] = self._nom_geom_size
        self.model.body_mass[:] = self._nom_body_mass
        self.model.body_inertia[:] = self._nom_body_inertia
        self.model.dof_damping[:] = self._nom_dof_damping

        cfg = self.contact_design

        for gid in [self.g_fL, self.g_fR]:
            self.model.geom_friction[gid, :] = self._nom_geom_friction[gid, :] * cfg.finger_friction_mult
            self.model.geom_solref[gid, 0] = cfg.finger_solref_time
            self.model.geom_solref[gid, 1] = cfg.finger_solref_damp_ratio

            # only thicken the finger along the closing axis (y-size)
            self.model.geom_size[gid, :] = self._nom_geom_size[gid, :]
            self.model.geom_size[gid, 1] = self._nom_geom_size[gid, 1] * cfg.finger_size_y_mult

        for dof_id in self.finger_dof_ids:
            self.model.dof_damping[dof_id] = self._nom_dof_damping[dof_id] * cfg.finger_joint_damping_mult

    def _reset_to_design_baseline(self):
        self.model.geom_friction[:] = self._design_geom_friction
        self.model.geom_solref[:] = self._design_geom_solref
        self.model.geom_size[:] = self._design_geom_size
        self.model.body_mass[:] = self._design_body_mass
        self.model.body_inertia[:] = self._design_body_inertia
        self.model.dof_damping[:] = self._design_dof_damping

    def _apply_mechanics_from_design_baseline(
        self,
        fric_scale: float,
        mass_mult: float,
        damp_mult: float,
        solref_time: float,
    ):
        self._reset_to_design_baseline()

        fric_scale = float(fric_scale)
        mass_mult = float(mass_mult)
        damp_mult = float(damp_mult)
        solref_time = float(solref_time)

        # friction: object + both fingers scale from design baseline
        for gid in [self.g_obj, self.g_fL, self.g_fR]:
            self.model.geom_friction[gid, :] = self._design_geom_friction[gid, :] * fric_scale

        # solref: preserve relative design softness by scaling from nominal object solref time
        nominal_obj_time = float(self._nom_solref_obj[0])
        solref_scale = solref_time / nominal_obj_time
        for gid in [self.g_obj, self.g_fL, self.g_fR]:
            self.model.geom_solref[gid, 0] = self._design_geom_solref[gid, 0] * solref_scale
            self.model.geom_solref[gid, 1] = self._design_geom_solref[gid, 1]

        # mass/inertia: object only
        self.model.body_mass[self.object_body] = self._design_body_mass[self.object_body] * mass_mult
        self.model.body_inertia[self.object_body] = self._design_body_inertia[self.object_body] * mass_mult

        # damping: all controlled joints scale from design baseline
        self.model.dof_damping[self.ctrl_dof_ids] = self._design_dof_damping[self.ctrl_dof_ids] * damp_mult

        self._theta = {
            "fric_scale": fric_scale,
            "mass_mult": mass_mult,
            "damp_mult": damp_mult,
            "solref_time": solref_time,
            "contact_design": self.contact_design_name,
        }

    def set_manual_mechanics(
        self,
        fric_scale: float = 1.0,
        mass_mult: float = 1.0,
        damp_mult: float = 1.0,
        solref_time: float | None = None,
    ):
        if solref_time is None:
            solref_time = float(self._nom_solref_obj[0])
        self._manual_mechanics = {
            "fric_scale": float(fric_scale),
            "mass_mult": float(mass_mult),
            "damp_mult": float(damp_mult),
            "solref_time": float(solref_time),
        }

    def clear_manual_mechanics(self):
        self._manual_mechanics = None

    def _apply_domain_randomization(self):
        cfg = self.config
        self._reset_to_design_baseline()

        if self._manual_mechanics is not None:
            self._apply_mechanics_from_design_baseline(
                fric_scale=self._manual_mechanics["fric_scale"],
                mass_mult=self._manual_mechanics["mass_mult"],
                damp_mult=self._manual_mechanics["damp_mult"],
                solref_time=self._manual_mechanics["solref_time"],
            )
            return

        if not cfg.enable_domain_randomization:
            self._theta = {
                "fric_scale": 1.0,
                "mass_mult": 1.0,
                "damp_mult": 1.0,
                "solref_time": float(self._design_geom_solref[self.g_obj][0]),
                "contact_design": self.contact_design_name,
            }
            return

        fric_scale = float(self._rng.uniform(*cfg.friction_scale_range))
        mass_mult = float(self._rng.uniform(*cfg.mass_mult_range))
        damp_mult = float(self._rng.uniform(*cfg.damping_mult_range))
        solref_time = float(self._rng.uniform(*cfg.solref_time_range))

        self._apply_mechanics_from_design_baseline(
            fric_scale=fric_scale,
            mass_mult=mass_mult,
            damp_mult=damp_mult,
            solref_time=solref_time,
        )

    # ---------------------------
    # RL API
    # ---------------------------
    def _update_grasp_latch(self, dist: float, contact_ok: bool):
        cfg = self.config

        if self._grasp_latched:
            if not contact_ok:
                self._contact_drop_count += 1
            else:
                self._contact_drop_count = 0

            if (
                (self._grip_closure < cfg.grasp_release_threshold)
                or (self._contact_drop_count >= int(cfg.contact_drop_tolerance))
                or (dist > cfg.reach_threshold * 1.5)
            ):
                self._grasp_latched = False
        else:
            if (self._grip_closure >= cfg.grip_close_threshold) and contact_ok and (dist <= cfg.reach_threshold):
                self._grasp_latched = True
                self._contact_drop_count = 0

        return bool(self._grasp_latched)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))

        cfg = self.config
        self._step_count = 0
        self._hold_count = 0
        self._prev_action[:] = 0.0
        self._prev_lift = 0.0

        self._grasp_latched = False
        self._contact_drop_count = 0
        self._prev_grasped = False
        self._prev_contact_ok = False

        self._apply_domain_randomization()

        self._stage_target[:] = np.array([0.0, 0.0, cfg.ee_z_home], dtype=np.float32)
        self._grip_closure = 0.0

        ox = float(self._rng.uniform(-cfg.object_xy_range, cfg.object_xy_range))
        oy = float(self._rng.uniform(-cfg.object_xy_range, cfg.object_xy_range))
        oz = float(cfg.object_z)
        self._object_z0 = oz
        self._set_object_pose(np.array([ox, oy, oz], dtype=np.float64))
        self._zero_object_vel()

        self._set_joint_qpos(self.j_slide_x, float(self._stage_target[0]))
        self._set_joint_qpos(self.j_slide_y, float(self._stage_target[1]))
        self._set_joint_qpos(self.j_slide_z, float(self._stage_target[2]))

        f_lo, _ = float(self.finger_range[0]), float(self.finger_range[1])
        self._set_joint_qpos(self.j_fL, f_lo)
        self._set_joint_qpos(self.j_fR, f_lo)

        self.data.ctrl[self.a_slide_x] = float(self._stage_target[0])
        self.data.ctrl[self.a_slide_y] = float(self._stage_target[1])
        self.data.ctrl[self.a_slide_z] = float(self._stage_target[2])
        self.data.ctrl[self.a_fL] = float(f_lo)
        self.data.ctrl[self.a_fR] = float(f_lo)

        mujoco.mj_forward(self.model, self.data)
        for _ in range(int(cfg.reset_settle_steps)):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

        obs = self._get_obs()
        info = {
            "dist": self._dist(),
            "grasped": False,
            "lift": self._lift(),
            "is_success": False,
            "env_version": self.VERSION,
            **self._theta,
        }
        return obs, info

    def step(self, action):
        cfg = self.config
        a = np.asarray(action, dtype=np.float32).clip(-1.0, 1.0)

        prev_closure = float(self._grip_closure)

        for i, (lo, hi) in enumerate(self.stage_ranges):
            self._stage_target[i] = np.clip(
                self._stage_target[i] + float(a[i]) * cfg.stage_step,
                float(lo), float(hi)
            )

        # negative closes
        self._grip_closure = float(np.clip(prev_closure + (-float(a[3])) * cfg.grip_speed, 0.0, 1.0))
        f_lo, f_hi = float(self.finger_range[0]), float(self.finger_range[1])
        f_target = f_lo + self._grip_closure * (f_hi - f_lo)

        for _ in range(int(cfg.frame_skip)):
            self.data.ctrl[self.a_slide_x] = float(self._stage_target[0])
            self.data.ctrl[self.a_slide_y] = float(self._stage_target[1])
            self.data.ctrl[self.a_slide_z] = float(self._stage_target[2])
            self.data.ctrl[self.a_fL] = float(f_target)
            self.data.ctrl[self.a_fR] = float(f_target)
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1
        mujoco.mj_forward(self.model, self.data)

        dist = self._dist()
        lift = self._lift()

        left_touch, right_touch = self._contact_flags()
        contact_ok = (left_touch and right_touch) if cfg.require_both_fingers else (left_touch or right_touch)
        grasped = self._update_grasp_latch(dist=dist, contact_ok=contact_ok)

        if grasped and (lift >= cfg.target_lift):
            self._hold_count += 1
        else:
            self._hold_count = 0
        is_success = self._hold_count >= int(cfg.hold_steps)

        # reward
        r_reach = -cfg.K_REACH * float(dist)
        r_grasp_event = cfg.K_GRASP_EVENT if (grasped and not self._prev_grasped) else 0.0
        dlift = float(lift) - float(self._prev_lift)
        r_lift_latched = (cfg.K_LIFT_DDELTA * max(0.0, dlift)) if grasped else 0.0

        r_close_prog = 0.0
        if dist < cfg.close_shaping_dist:
            r_close_prog = cfg.K_CLOSE_PROG * max(0.0, float(self._grip_closure) - prev_closure)

        r_contact_event = 0.0
        if (dist < cfg.close_shaping_dist) and contact_ok and (not self._prev_contact_ok):
            r_contact_event = cfg.K_CONTACT_EVENT

        r_lift_near = 0.0
        if (dist < cfg.close_shaping_dist) and (float(self._grip_closure) > cfg.close_min_closure):
            r_lift_near = cfg.K_LIFT_NEAR * max(0.0, dlift)

        r_success = 0.0
        if is_success:
            remaining = max(0, int(cfg.episode_length) - int(self._step_count))
            r_success = cfg.SUCCESS_BONUS + cfg.SUCCESS_TIME_BONUS * float(remaining)

        r_act = -cfg.LAMBDA_A * float(np.sum(a[:3] * a[:3]) + cfg.A3_PEN_SCALE * (a[3] * a[3]))
        r_smooth = -cfg.LAMBDA_DA * float(
            np.sum((a[:3] - self._prev_action[:3]) ** 2) + cfg.A3_PEN_SCALE * ((a[3] - self._prev_action[3]) ** 2)
        )
        slip_pen = (-cfg.K_SLIP * float(abs(a[0]) + abs(a[1]))) if grasped else 0.0

        reward = float(
            r_reach
            + r_grasp_event
            + r_lift_latched
            + r_close_prog
            + r_contact_event
            + r_lift_near
            + r_success
            + r_act
            + r_smooth
            + slip_pen
        )

        self._prev_action = a.copy()
        self._prev_lift = float(lift)
        self._prev_grasped = bool(grasped)
        self._prev_contact_ok = bool(contact_ok)

        terminated = bool(is_success)
        truncated = bool(self._step_count >= int(cfg.episode_length))

        obs = self._get_obs()
        info = {
            "dist": float(dist),
            "lift": float(lift),
            "grasped": bool(grasped),
            "grasp_latched": bool(self._grasp_latched),
            "contact_drop_count": int(self._contact_drop_count),
            "is_success": bool(is_success),
            "left_touch": bool(left_touch),
            "right_touch": bool(right_touch),
            "slide_xyz": (
                self._joint_qpos(self.j_slide_x),
                self._joint_qpos(self.j_slide_y),
                self._joint_qpos(self.j_slide_z)
            ),
            "finger_qpos": (self._joint_qpos(self.j_fL), self._joint_qpos(self.j_fR)),
            "env_version": self.VERSION,
            **self._theta,
        }
        return obs, reward, terminated, truncated, info

    def _get_obs(self) -> np.ndarray:
        ee = self._ee_pos().astype(np.float32)
        ob = self._obj_pos().astype(np.float32)
        rel = (ob - ee).astype(np.float32)

        stage = np.array([
            self._joint_qpos(self.j_slide_x),
            self._joint_qpos(self.j_slide_y),
            self._joint_qpos(self.j_slide_z)
        ], dtype=np.float32)

        dist = np.float32(np.linalg.norm(ee - ob))
        lift = np.float32(ob[2] - self._object_z0)
        grasp_soft = np.float32(
            1.0 if (self._grip_closure >= self.config.grip_close_threshold and dist <= self.config.reach_threshold) else 0.0
        )

        obs = np.concatenate([
            ee, ob, rel, stage,
            np.array([np.float32(self._grip_closure), dist, lift, grasp_soft], dtype=np.float32)
        ], axis=0)

        if obs.shape != (16,):
            raise RuntimeError(f"Obs shape mismatch: {obs.shape}")
        return obs
