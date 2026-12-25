# train_ppo.py (UPDATED: PPO that actually learns lift on your GraspMismatchEnv)
import os
import time
import argparse
from pathlib import Path
from dataclasses import replace
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, CallbackList
from stable_baselines3.common.utils import set_random_seed

from grasp_mismatch_env import GraspMismatchEnv, GraspEnvConfig


# -----------------------------
# Defaults
# -----------------------------
DEFAULT_RUN_NAME = "ppo_q1"
DEFAULT_SEEDS = [0, 1, 2]
DEFAULT_TOTAL_TIMESTEPS = 1_000_000

# PPO likes parallel envs + long rollouts
N_ENVS = 8
N_STEPS = 2048
BATCH_SIZE = 512
N_EPOCHS = 5

EVAL_FREQ_STEPS = 10_000
N_EVAL_EPISODES = 40

# DR curriculum (don’t enable too early)
DR_START_STEPS = 250_000
DR_FORCE_STEPS = 500_000
MIN_LENIENT_SR_FOR_DR = 0.15

# Lift/latch curriculum ramp (make PPO discover lift early)
CURR_RAMP_START = 0
CURR_RAMP_END = 300_000


# -----------------------------
# Env factory
# -----------------------------
def make_env(cfg: GraspEnvConfig):
    return GraspMismatchEnv(
        xml_path=str(Path(__file__).parent / "assets" / "grasp_lift_stage_gripper_v2.xml"),
        render_mode=None,
        config=cfg,
    )


def _unwrap_envs(vec_env):
    """Get underlying gym envs from VecNormalize/VecMonitor/DummyVecEnv stacks."""
    e = vec_env
    if hasattr(e, "venv"):
        e = e.venv
    if hasattr(e, "venv"):
        e = e.venv
    if hasattr(e, "envs"):
        return list(e.envs)
    return []


# -----------------------------
# Eval
# -----------------------------
def eval_success_vec(model: PPO, vec_env, n_episodes: int, seed: int, deterministic: bool = True):
    """
    vec_env must be VecEnv with n_envs=1 (can be VecNormalize-wrapped).
    Returns: (sr, mean_max_lift, any_contact_rate, mean_action_z)
    """
    rng = np.random.default_rng(seed)
    successes = 0
    max_lifts = []
    any_contacts = []
    mean_a2s = []

    for _ in range(n_episodes):
        try:
            vec_env.seed(int(rng.integers(0, 1_000_000_000)))
        except Exception:
            pass

        obs = vec_env.reset()
        done = False
        ep_success = False
        ep_max_lift = -1e9
        ep_any_contact = False
        a2_sum = 0.0
        a2_n = 0

        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, dones, infos = vec_env.step(action)
            info = infos[0] if isinstance(infos, (list, tuple)) and len(infos) else {}

            # Your env: terminated == is_success
            ep_success = ep_success or bool(info.get("is_success", False))

            lift = float(info.get("lift", 0.0))
            ep_max_lift = max(ep_max_lift, lift)

            if bool(info.get("left_touch", False)) or bool(info.get("right_touch", False)):
                ep_any_contact = True

            # track z-action (a[2]) to see if it ever tries to lift
            try:
                a2_sum += float(np.asarray(action).reshape(-1)[2])
                a2_n += 1
            except Exception:
                pass

            done = bool(dones[0])

        successes += int(ep_success)
        max_lifts.append(ep_max_lift)
        any_contacts.append(1.0 if ep_any_contact else 0.0)
        mean_a2s.append(a2_sum / max(1, a2_n))

    sr = successes / max(1, n_episodes)
    return sr, float(np.mean(max_lifts)), float(np.mean(any_contacts)), float(np.mean(mean_a2s))


# -----------------------------
# Callbacks
# -----------------------------
class LiftLatchCurriculumCallback(BaseCallback):
    """
    Make PPO discover lift early by easing:
      - grip_close_threshold
      - close_min_closure
      - target_lift
      - hold_steps
    Then ramp to real task by CURR_RAMP_END.
    """
    def __init__(self, ramp_start=0, ramp_end=300_000, verbose=1):
        super().__init__(verbose)
        self.ramp_start = int(ramp_start)
        self.ramp_end = int(ramp_end)

        self.easy = dict(
            grip_close_threshold=0.65,
            close_min_closure=0.30,
            target_lift=0.006,   # 6mm early
            hold_steps=2,
        )
        self.hard = dict(
            grip_close_threshold=0.80,
            close_min_closure=0.50,
            target_lift=0.02,    # 2cm final (your env)
            hold_steps=5,
        )

    @staticmethod
    def _lerp(a, b, t):
        return a + (b - a) * t

    def _apply(self, frac):
        envs = _unwrap_envs(self.training_env)
        for e in envs:
            cfg = getattr(e, "config", None)
            if cfg is None:
                continue

            cfg.grip_close_threshold = float(self._lerp(self.easy["grip_close_threshold"], self.hard["grip_close_threshold"], frac))
            cfg.close_min_closure = float(self._lerp(self.easy["close_min_closure"], self.hard["close_min_closure"], frac))
            cfg.target_lift = float(self._lerp(self.easy["target_lift"], self.hard["target_lift"], frac))

            hs = self._lerp(float(self.easy["hold_steps"]), float(self.hard["hold_steps"]), frac)
            cfg.hold_steps = int(round(hs))

    def _on_step(self) -> bool:
        t = int(self.num_timesteps)
        if t <= self.ramp_start:
            frac = 0.0
        elif t >= self.ramp_end:
            frac = 1.0
        else:
            frac = (t - self.ramp_start) / max(1, (self.ramp_end - self.ramp_start))

        self._apply(frac)
        self.logger.record("curriculum/frac", float(frac))
        return True


class DomainRandomizationCurriculumCallback(BaseCallback):
    """
    Enable DR after:
      - DR_START_STEPS AND lenient SR >= MIN_LENIENT_SR_FOR_DR
      OR
      - DR_FORCE_STEPS regardless.
    """
    def __init__(self, eval_env_lenient_vec, dr_start_steps: int, dr_force_steps: int, verbose: int = 1):
        super().__init__(verbose)
        self.eval_env_lenient_vec = eval_env_lenient_vec
        self.dr_start_steps = int(dr_start_steps)
        self.dr_force_steps = int(dr_force_steps)
        self._enabled = False
        self._last_check = 0
        self._check_every = 20_000

        self.dr_ranges = dict(
            friction_scale_range=(0.7, 1.4),
            mass_mult_range=(0.7, 1.5),
            damping_mult_range=(0.7, 1.5),
            solref_time_range=(0.008, 0.015),
        )

    def _enable_dr(self):
        for e in _unwrap_envs(self.training_env):
            cfg = getattr(e, "config", None)
            if cfg is None:
                continue
            cfg.enable_domain_randomization = True
            for k, v in self.dr_ranges.items():
                if hasattr(cfg, k):
                    setattr(cfg, k, v)

        self._enabled = True
        if self.verbose:
            print(f"\n[CURRICULUM] Enabled domain randomization at steps={self.num_timesteps}\n")
        try:
            self.training_env.reset()
        except Exception:
            pass

    def _on_step(self) -> bool:
        if self._enabled:
            return True
        if self.num_timesteps < self.dr_start_steps:
            return True

        if (self.num_timesteps - self._last_check) < self._check_every and self.num_timesteps < self.dr_force_steps:
            return True
        self._last_check = int(self.num_timesteps)

        if self.num_timesteps >= self.dr_force_steps:
            self._enable_dr()
            return True

        sr_len, max_lift, any_contact, mean_a2 = eval_success_vec(
            self.model,
            self.eval_env_lenient_vec,
            n_episodes=15,
            seed=self.num_timesteps,
            deterministic=False
        )
        self.logger.record("curriculum/lenient_sr_stoch_check", float(sr_len))
        self.logger.record("curriculum/max_lift_check", float(max_lift))
        self.logger.record("curriculum/any_contact_rate_check", float(any_contact))
        self.logger.record("curriculum/mean_action_z_check", float(mean_a2))

        if self.verbose:
            print(f"[DR-CHECK] steps={self.num_timesteps} "
                  f"lenient_sr(stoch)={sr_len:.3f} max_lift={max_lift:.4f} contact={any_contact:.2f} mean_a2={mean_a2:.3f}")

        if sr_len >= MIN_LENIENT_SR_FOR_DR:
            self._enable_dr()

        return True


class BestByTwoMetricsCallback(BaseCallback):
    def __init__(self, eval_env_lenient_vec, eval_env_strict_vec, save_dir: Path,
                 eval_freq_steps: int, n_eval_episodes: int, verbose: int = 1):
        super().__init__(verbose)
        self.eval_env_lenient_vec = eval_env_lenient_vec
        self.eval_env_strict_vec = eval_env_strict_vec
        self.save_dir = save_dir
        self.eval_freq_steps = int(eval_freq_steps)
        self.n_eval_episodes = int(n_eval_episodes)
        self.best_lenient = -1.0
        self.best_strict = -1.0
        self._last_eval_step = 0

    def _sync_vecnorm(self):
        train_env = self.training_env
        if isinstance(train_env, VecNormalize):
            for ev in (self.eval_env_lenient_vec, self.eval_env_strict_vec):
                if isinstance(ev, VecNormalize):
                    ev.obs_rms = train_env.obs_rms
                    ev.ret_rms = train_env.ret_rms

    def _save_best(self, tag: str, sr: float):
        zip_path = self.save_dir / f"best_{tag}.zip"
        self.model.save(str(zip_path))
        snap = self.save_dir / f"best_{tag}_{self.num_timesteps}_steps.zip"
        self.model.save(str(snap))
        if self.verbose:
            print(f"✅ Saved BEST {tag.upper()}: {zip_path.resolve()} (sr={sr:.3f})")

    def _on_step(self) -> bool:
        if (self.num_timesteps - self._last_eval_step) < self.eval_freq_steps:
            return True
        self._last_eval_step = int(self.num_timesteps)

        self._sync_vecnorm()

        sr_len_det, maxlift_len, contact_len, mean_a2_len = eval_success_vec(
            self.model, self.eval_env_lenient_vec, self.n_eval_episodes,
            seed=self.num_timesteps, deterministic=True
        )
        sr_str_det, maxlift_str, contact_str, mean_a2_str = eval_success_vec(
            self.model, self.eval_env_strict_vec, self.n_eval_episodes,
            seed=self.num_timesteps + 12345, deterministic=True
        )

        sr_len_sto, _, _, _ = eval_success_vec(
            self.model, self.eval_env_lenient_vec, max(10, self.n_eval_episodes // 3),
            seed=self.num_timesteps + 7, deterministic=False
        )
        sr_str_sto, _, _, _ = eval_success_vec(
            self.model, self.eval_env_strict_vec, max(10, self.n_eval_episodes // 3),
            seed=self.num_timesteps + 777, deterministic=False
        )

        self.logger.record("eval/lenient_success_det", float(sr_len_det))
        self.logger.record("eval/strict_success_det", float(sr_str_det))
        self.logger.record("eval/lenient_success_stoch", float(sr_len_sto))
        self.logger.record("eval/strict_success_stoch", float(sr_str_sto))

        self.logger.record("eval/lenient_max_lift", float(maxlift_len))
        self.logger.record("eval/strict_max_lift", float(maxlift_str))
        self.logger.record("eval/lenient_any_contact_rate", float(contact_len))
        self.logger.record("eval/strict_any_contact_rate", float(contact_str))
        self.logger.record("eval/lenient_mean_action_z", float(mean_a2_len))
        self.logger.record("eval/strict_mean_action_z", float(mean_a2_str))

        if self.verbose:
            print(f"[EVAL] steps={self.num_timesteps} "
                  f"len_det={sr_len_det:.3f} str_det={sr_str_det:.3f} "
                  f"len_sto={sr_len_sto:.3f} str_sto={sr_str_sto:.3f} | "
                  f"maxlift(len/str)={maxlift_len:.4f}/{maxlift_str:.4f} "
                  f"contact(len/str)={contact_len:.2f}/{contact_str:.2f} "
                  f"mean_a2(len/str)={mean_a2_len:.3f}/{mean_a2_str:.3f}")

        if sr_len_det > self.best_lenient:
            self.best_lenient = sr_len_det
            self._save_best("lenient", sr_len_det)

        if sr_str_det > self.best_strict:
            self.best_strict = sr_str_det
            self._save_best("strict", sr_str_det)

        return True


# -----------------------------
# Seed parsing
# -----------------------------
def parse_seeds(seed_args):
    if len(seed_args) == 1 and "," in seed_args[0]:
        return [int(x.strip()) for x in seed_args[0].split(",") if x.strip()]
    return [int(x) for x in seed_args]


# -----------------------------
# Train
# -----------------------------
def train_one_seed(seed: int, run_name: str, total_timesteps: int, dr_start_steps: int, dr_force_steps: int):
    set_random_seed(seed)
    np.random.seed(seed)

    root = Path(__file__).parent
    stamp = time.strftime("ppo_%Y%m%d_%H%M%S")
    run_dir = root / "runs" / f"{run_name}_seed{seed}_{stamp}"
    models_dir = run_dir / "models"
    tb_dir = run_dir / "tb"
    models_dir.mkdir(parents=True, exist_ok=True)

    # Train env: lenient, DR off initially
    base_train_cfg = GraspEnvConfig(require_both_fingers=False, enable_domain_randomization=False)

    def make_train_thunk(rank: int):
        def _thunk():
            cfg = replace(base_train_cfg)
            env = make_env(cfg)
            try:
                env.reset(seed=seed + rank)
            except Exception:
                pass
            return env
        return _thunk

    venv = DummyVecEnv([make_train_thunk(i) for i in range(N_ENVS)])
    venv = VecMonitor(venv)

    # ✅ PPO stability booster
    train_env = VecNormalize(
        venv,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0,
        gamma=0.99,
    )

    # Eval envs: DR off, same obs norm stats (synced in callback)
    def make_eval_vec(cfg: GraspEnvConfig):
        v = DummyVecEnv([lambda: make_env(cfg)])
        v = VecMonitor(v)
        v = VecNormalize(v, training=False, norm_obs=True, norm_reward=False, clip_obs=10.0)
        return v

    eval_env_lenient_vec = make_eval_vec(GraspEnvConfig(require_both_fingers=False, enable_domain_randomization=False))
    eval_env_strict_vec  = make_eval_vec(GraspEnvConfig(require_both_fingers=True,  enable_domain_randomization=False))

    # PPO: FIX the KL early-stopping issue (your earlier target_kl was too low)
    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=1e-4,      # ✅ smaller + stable (prevents KL blow-up)
        n_steps=N_STEPS,
        batch_size=BATCH_SIZE,
        n_epochs=N_EPOCHS,       # ✅ fewer epochs -> less KL spikes
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.02,           # ✅ keep exploration alive so it tries lifting
        vf_coef=0.5,
        max_grad_norm=0.5,
        target_kl=0.08,          # ✅ raise it so it doesn't early-stop every iter
        policy_kwargs=dict(
            net_arch=dict(pi=[256, 256], vf=[256, 256]),
            log_std_init=-0.5,
        ),
        use_sde=True,
        sde_sample_freq=4,
        verbose=1,
        device="auto",
        seed=seed,
        tensorboard_log=str(tb_dir),
    )

    ckpt_cb = CheckpointCallback(save_freq=50_000, save_path=str(models_dir), name_prefix="ppo_ckpt")

    curr_cb = LiftLatchCurriculumCallback(ramp_start=CURR_RAMP_START, ramp_end=CURR_RAMP_END, verbose=1)

    dr_cb = DomainRandomizationCurriculumCallback(
        eval_env_lenient_vec=eval_env_lenient_vec,
        dr_start_steps=dr_start_steps,
        dr_force_steps=dr_force_steps,
        verbose=1,
    )

    best_cb = BestByTwoMetricsCallback(
        eval_env_lenient_vec=eval_env_lenient_vec,
        eval_env_strict_vec=eval_env_strict_vec,
        save_dir=models_dir,
        eval_freq_steps=EVAL_FREQ_STEPS,
        n_eval_episodes=N_EVAL_EPISODES,
        verbose=1,
    )

    callbacks = CallbackList([ckpt_cb, curr_cb, dr_cb, best_cb])

    print("\n===============================================")
    print("Training PPO (UPDATED for your env)")
    print("Seed:", seed)
    print("Run dir:", run_dir)
    print("Total timesteps:", total_timesteps)
    print("N_ENVS:", N_ENVS, "N_STEPS:", N_STEPS, "BATCH:", BATCH_SIZE, "EPOCHS:", N_EPOCHS)
    print("Lift curriculum ramp:", CURR_RAMP_START, "->", CURR_RAMP_END)
    print("DR starts at:", dr_start_steps, "force at:", dr_force_steps)
    print("===============================================")

    model.learn(total_timesteps=int(total_timesteps), callback=callbacks, progress_bar=True)

    # Save VecNormalize stats + final model
    norm_path = models_dir / "vecnormalize.pkl"
    try:
        train_env.save(str(norm_path))
        print(f"Saved VecNormalize stats to: {norm_path.resolve()}")
    except Exception as e:
        print("⚠️ Could not save VecNormalize stats:", repr(e))

    final_path = models_dir / "ppo_final.zip"
    model.save(str(final_path))
    print(f"Saved final PPO model to: {final_path.resolve()}")

    try:
        eval_env_lenient_vec.close()
        eval_env_strict_vec.close()
        train_env.close()
    except Exception:
        pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_name", type=str, default=DEFAULT_RUN_NAME)
    p.add_argument("--seeds", nargs="+", default=[str(s) for s in DEFAULT_SEEDS])
    p.add_argument("--total_timesteps", type=int, default=DEFAULT_TOTAL_TIMESTEPS)
    p.add_argument("--dr_start_steps", type=int, default=DR_START_STEPS)
    p.add_argument("--dr_force_steps", type=int, default=DR_FORCE_STEPS)
    args = p.parse_args()

    seeds = parse_seeds(args.seeds)
    for s in seeds:
        train_one_seed(
            seed=int(s),
            run_name=args.run_name,
            total_timesteps=int(args.total_timesteps),
            dr_start_steps=int(args.dr_start_steps),
            dr_force_steps=int(args.dr_force_steps),
        )


if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    main()