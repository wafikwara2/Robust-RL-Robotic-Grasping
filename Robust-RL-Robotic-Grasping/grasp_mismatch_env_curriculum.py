import numpy as np
import gymnasium as gym
from gymnasium import spaces
from dataclasses import dataclass
import mujoco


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

    # IMPORTANT: v2 XML fingers are at x=+0.03, so use grasp point = ee_site + offset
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
    K_GRASP_EVENT: float = 1.0          # reward only when latch happens
    K_LIFT_DDELTA: float = 12.0         # lift progress reward WHEN grasped
    SUCCESS_BONUS: float = 20.0

    # Optional: makes early success always better than stalling
    SUCCESS_TIME_BONUS: float = 0.5     # bonus per remaining step at success (0.0 to disable)

    LAMBDA_A: float = 0.03
    LAMBDA_DA: float = 0.01
    K_SLIP: float = 0.6                 # penalty for XY motion while grasped

    # Fixed shaping (NO per-step farming)
    close_shaping_dist: float = 0.03     # shaping active if dist < this
    close_min_closure: float = 0.50      # lift-near shaping requires closure > this

    K_CLOSE_PROG: float = 2.0            # reward for Δclosure when near (progress-based)
    K_CONTACT_EVENT: float = 0.5         # reward when contact becomes True (event-based, once per contact onset)
    K_LIFT_NEAR: float = 6.0             # reward for Δlift when near & closed (progress-based)

    A3_PEN_SCALE: float = 0.05           # penalize gripper action much less than stage

    # Physics mismatch / domain randomization
    enable_domain_randomization: bool = True
    friction_scale_range: tuple[float, float] = (0.7, 1.4)
    mass_mult_range: tuple[float, float] = (0.7, 1.5)
    damping_mult_range: tuple[float, float] = (0.7, 1.5)
    solref_time_range: tuple[float, float] = (0.008, 0.015)


class GraspMismatchEnv(gym.Env):
    metadata = {"render_modes": [None]}
    VERSION = "ENV_V4_CURRICULUM_PROFILE"

    def __init__(self, xml_path: str, render_mode=None, config: GraspEnvConfig | None = None):
        super().__init__()
        self.xml_path = str(xml_path)
        self.render_mode = render_mode
        self.config = config or GraspEnvConfig()
        self._ee_offset = np.array(self.config.ee_grasp_offset, dtype=np.float64)

        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)

        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(16,), dtype=np.float32)

        def jid(name):
            return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)

        def aid(name):
            return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)

        def gid(name):
            return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)

        def bid(name):
            return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)

        def sid(name):
            return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)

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
        self.g_fL = gid("finger_left_geom")
        self.g_fR = gid("finger_right_geom")

        required = [
            ("slide_x", self.j_slide_x), ("slide_y", self.j_slide_y), ("slide_z", self.j_slide_z),
            ("finger_left_slide", self.j_fL), ("finger_right_slide", self.j_fR),
            ("act_slide_x", self.a_slide_x), ("act_slide_y", self.a_slide_y), ("act_slide_z", self.a_slide_z),
            ("act_finger_left", self.a_fL), ("act_finger_right", self.a_fR),
            ("ee", self.ee_site), ("object", self.object_body), ("object_free", self.object_free_joint),
            ("object_geom", self.g_obj), ("finger_left_geom", self.g_fL), ("finger_right_geom", self.g_fR),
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

        # nominal physics
        self._nom_fric_obj = self.model.geom_friction[self.g_obj].copy()
        self._nom_fric_fL = self.model.geom_friction[self.g_fL].copy()
        self._nom_fric_fR = self.model.geom_friction[self.g_fR].copy()

        self._nom_solref_obj = self.model.geom_solref[self.g_obj].copy()
        self._nom_solref_fL = self.model.geom_solref[self.g_fL].copy()
        self._nom_solref_fR = self.model.geom_solref[self.g_fR].copy()

        self._nom_mass = float(self.model.body_mass[self.object_body])
        self._nom_inertia = self.model.body_inertia[self.object_body].copy()
        self._nom_damp = self.model.dof_damping[self.ctrl_dof_ids].copy()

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

        # profile-driven DR
        self._dr_profile = {
            "label": "static_full",
            "enabled": bool(self.config.enable_domain_randomization),
            "friction_scale_range": tuple(map(float, self.config.friction_scale_range)),
            "mass_mult_range": tuple(map(float, self.config.mass_mult_range)),
            "damping_mult_range": tuple(map(float, self.config.damping_mult_range)),
            "solref_time_range": tuple(map(float, self.config.solref_time_range)),
            "coupled_prob": 0.0,
        }

        self._theta = {
            "profile_label": "static_full",
            "fric_scale": 1.0,
            "mass_mult": 1.0,
            "damp_mult": 1.0,
            "solref_time": float(self._nom_solref_obj[0]),
        }

    def set_randomization_profile(self, profile: dict | None):
        base = {
            "label": "static_full",
            "enabled": bool(self.config.enable_domain_randomization),
            "friction_scale_range": tuple(map(float, self.config.friction_scale_range)),
            "mass_mult_range": tuple(map(float, self.config.mass_mult_range)),
            "damping_mult_range": tuple(map(float, self.config.damping_mult_range)),
            "solref_time_range": tuple(map(float, self.config.solref_time_range)),
            "coupled_prob": 0.0,
        }
        if profile is not None:
            base.update(profile)

        base["friction_scale_range"] = tuple(map(float, base["friction_scale_range"]))
        base["mass_mult_range"] = tuple(map(float, base["mass_mult_range"]))
        base["damping_mult_range"] = tuple(map(float, base["damping_mult_range"]))
        base["solref_time_range"] = tuple(map(float, base["solref_time_range"]))
        base["coupled_prob"] = float(base.get("coupled_prob", 0.0))
        self._dr_profile = base

    def get_randomization_profile(self):
        return dict(self._dr_profile)

    # helpers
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

    def _apply_domain_randomization(self):
        # restore nominal first
        self.model.geom_friction[self.g_obj] = self._nom_fric_obj.copy()
        self.model.geom_friction[self.g_fL] = self._nom_fric_fL.copy()
        self.model.geom_friction[self.g_fR] = self._nom_fric_fR.copy()

        self.model.geom_solref[self.g_obj] = self._nom_solref_obj.copy()
        self.model.geom_solref[self.g_fL] = self._nom_solref_fL.copy()
        self.model.geom_solref[self.g_fR] = self._nom_solref_fR.copy()

        self.model.body_mass[self.object_body] = self._nom_mass
        self.model.body_inertia[self.object_body] = self._nom_inertia.copy()
        self.model.dof_damping[self.ctrl_dof_ids] = self._nom_damp.copy()

        prof = self._dr_profile
        if not prof.get("enabled", True):
            self._theta = {
                "profile_label": prof.get("label", "disabled"),
                "fric_scale": 1.0,
                "mass_mult": 1.0,
                "damp_mult": 1.0,
                "solref_time": float(self._nom_solref_obj[0]),
            }
            return

        fr_lo, fr_hi = map(float, prof["friction_scale_range"])
        ms_lo, ms_hi = map(float, prof["mass_mult_range"])
        dp_lo, dp_hi = map(float, prof["damping_mult_range"])
        sr_lo, sr_hi = map(float, prof["solref_time_range"])
        coupled_prob = float(prof.get("coupled_prob", 0.0))

        # hard coupled corner sampling for difficult episodes
        if float(self._rng.uniform(0.0, 1.0)) < coupled_prob:
            fric_scale = fr_lo
            mass_mult = ms_hi
            damp_mult = dp_hi
            solref_time = sr_hi
        else:
            fric_scale = float(self._rng.uniform(fr_lo, fr_hi))
            mass_mult = float(self._rng.uniform(ms_lo, ms_hi))
            damp_mult = float(self._rng.uniform(dp_lo, dp_hi))
            solref_time = float(self._rng.uniform(sr_lo, sr_hi))

        self.model.geom_friction[self.g_obj] = self._nom_fric_obj * fric_scale
        self.model.geom_friction[self.g_fL] = self._nom_fric_fL * fric_scale
        self.model.geom_friction[self.g_fR] = self._nom_fric_fR * fric_scale

        self.model.geom_solref[self.g_obj][0] = solref_time
        self.model.geom_solref[self.g_fL][0] = solref_time
        self.model.geom_solref[self.g_fR][0] = solref_time

        self.model.body_mass[self.object_body] = self._nom_mass * mass_mult
        self.model.body_inertia[self.object_body] = self._nom_inertia * mass_mult
        self.model.dof_damping[self.ctrl_dof_ids] = self._nom_damp * damp_mult

        self._theta = {
            "profile_label": prof.get("label", "unknown"),
            "fric_scale": float(fric_scale),
            "mass_mult": float(mass_mult),
            "damp_mult": float(damp_mult),
            "solref_time": float(solref_time),
        }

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

        # hold logic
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
                self._joint_qpos(self.j_slide_z),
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
            self._joint_qpos(self.j_slide_z),
        ], dtype=np.float32)

        dist = np.float32(np.linalg.norm(ee - ob))
        lift = np.float32(ob[2] - self._object_z0)
        grasp_soft = np.float32(
            1.0 if (self._grip_closure >= self.config.grip_close_threshold and dist <= self.config.reach_threshold) else 0.0
        )

        obs = np.concatenate([
            ee,
            ob,
            rel,
            stage,
            np.array([np.float32(self._grip_closure), dist, lift, grasp_soft], dtype=np.float32),
        ], axis=0)

        if obs.shape != (16,):
            raise RuntimeError(f"Obs shape mismatch: {obs.shape}")
        return obs
