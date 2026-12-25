# train_td3.py  (multi-seed baseline: seeds 0-4)
import os
import time
import argparse
from pathlib import Path
from dataclasses import replace
import numpy as np

from stable_baselines3 import TD3
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, CallbackList
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.utils import set_random_seed

from grasp_mismatch_env import GraspMismatchEnv, GraspEnvConfig


# -------------------------
# Defaults
# -------------------------
DEFAULT_SEEDS = [0, 1, 2, 3, 4]   # now 5 seeds
DEFAULT_RUN_NAME = "td3_q1"

N_ENVS = 4
TOTAL_TIMESTEPS = 300_000

LEARNING_STARTS = 5_000
LR = 2e-4
GAMMA = 0.99
TAU = 0.005

BATCH_SIZE = 256
BUFFER_SIZE = 1_000_000
TRAIN_FREQ = 1
GRADIENT_STEPS = N_ENVS  # match vec env

POLICY_DELAY = 2
TARGET_POLICY_NOISE = 0.2
TARGET_NOISE_CLIP = 0.5

# exploration noise on actions
ACTION_NOISE_STD = 0.15

EVAL_FREQ_STEPS = 10_000
N_EVAL_EPISODES = 30

DR_START_STEPS = 120_000  # DR OFF -> ON


def make_env(cfg: GraspEnvConfig):
    return GraspMismatchEnv(
        xml_path=str(Path(__file__).parent / "assets" / "grasp_lift_stage_gripper_v2.xml"),
        render_mode=None,
        config=cfg,
    )


def eval_success(model: TD3, env: GraspMismatchEnv, n_episodes: int, seed: int, deterministic: bool = True) -> float:
    rng = np.random.default_rng(seed)
    successes = 0
    for _ in range(n_episodes):
        obs, _ = env.reset(seed=int(rng.integers(0, 1_000_000_000)))
        done = False
        ep_success = False
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_success = ep_success or bool(info.get("is_success", False))
            done = bool(terminated or truncated)
        successes += int(ep_success)
    return successes / max(1, n_episodes)


class DomainRandomizationCurriculumCallback(BaseCallback):
    """Turn DR ON after dr_start_steps (applies to all envs)."""
    def __init__(self, dr_start_steps: int, dr_ranges: dict, verbose: int = 1):
        super().__init__(verbose)
        self.dr_start_steps = int(dr_start_steps)
        self.dr_ranges = dr_ranges
        self._switched = False

    def _on_step(self) -> bool:
        if (not self._switched) and (self.num_timesteps >= self.dr_start_steps):
            for e in self.training_env.envs:
                cfg = e.config
                cfg.enable_domain_randomization = True
                for k, v in self.dr_ranges.items():
                    if hasattr(cfg, k):
                        setattr(cfg, k, v)

            self._switched = True
            if self.verbose:
                print(f"\n[CURRICULUM] Enabled domain randomization at steps={self.num_timesteps}")
                print(f"[CURRICULUM] Ranges: {self.dr_ranges}\n")

            try:
                self.training_env.reset()
            except Exception:
                pass
        return True


class BestByTwoMetricsCallback(BaseCallback):
    """
    Evaluates lenient + strict and saves best for BOTH.
    Skips eval until after learning_starts.
    """
    def __init__(
        self,
        eval_env_lenient: GraspMismatchEnv,
        eval_env_strict: GraspMismatchEnv,
        save_dir: Path,
        eval_freq_steps: int,
        n_eval_episodes: int,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.eval_env_lenient = eval_env_lenient
        self.eval_env_strict = eval_env_strict
        self.save_dir = save_dir
        self.eval_freq_steps = int(eval_freq_steps)
        self.n_eval_episodes = int(n_eval_episodes)

        self.best_lenient = -1.0
        self.best_strict = -1.0
        self._last_eval_step = 0

    def _save_best(self, tag: str, sr: float):
        zip_path = self.save_dir / f"best_{tag}.zip"
        self.model.save(str(zip_path))
        snap = self.save_dir / f"best_{tag}_{self.num_timesteps}_steps.zip"
        self.model.save(str(snap))
        if self.verbose:
            print(f"✅ Saved BEST {tag.upper()}: {zip_path.resolve()} (sr={sr:.3f})")
            print(f"   Snapshot: {snap.resolve()}")

    def _on_step(self) -> bool:
        if self.num_timesteps < int(self.model.learning_starts):
            return True

        if (self.num_timesteps - self._last_eval_step) < self.eval_freq_steps:
            return True
        self._last_eval_step = int(self.num_timesteps)

        sr_len = eval_success(
            self.model,
            self.eval_env_lenient,
            self.n_eval_episodes,
            seed=self.num_timesteps,
            deterministic=True,
        )
        sr_str = eval_success(
            self.model,
            self.eval_env_strict,
            self.n_eval_episodes,
            seed=self.num_timesteps + 12345,
            deterministic=True,
        )

        self.logger.record("eval/lenient_success_det", float(sr_len))
        self.logger.record("eval/strict_success_det", float(sr_str))

        if self.verbose:
            print(
                f"[EVAL] steps={self.num_timesteps} "
                f"lenient={sr_len:.3f} (best {self.best_lenient:.3f}) "
                f"strict={sr_str:.3f} (best {self.best_strict:.3f})"
            )

        if sr_len > self.best_lenient:
            self.best_lenient = sr_len
            self._save_best("lenient", sr_len)

        if sr_str > self.best_strict:
            self.best_strict = sr_str
            self._save_best("strict", sr_str)

        return True


def parse_seeds(seed_args):
    if len(seed_args) == 1 and "," in seed_args[0]:
        return [int(x.strip()) for x in seed_args[0].split(",") if x.strip() != ""]
    return [int(x) for x in seed_args]


def train_one_seed(seed: int, run_name: str):
    global N_ENVS, TOTAL_TIMESTEPS, LEARNING_STARTS, LR, GRADIENT_STEPS
    global EVAL_FREQ_STEPS, N_EVAL_EPISODES, DR_START_STEPS

    set_random_seed(seed)
    np.random.seed(seed)

    root = Path(__file__).parent.resolve()   # RL_Grasp_Project
    runs_root = root / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)

    stamp = time.strftime("td3_%Y%m%d_%H%M%S")
    run_dir = runs_root / f"{run_name}_seed{seed}_{stamp}"
    models_dir = run_dir / "models"
    tb_dir = run_dir / "tb"
    models_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)

    # ---- train env config (Phase A: DR off, lenient) ----
    base_train_cfg = GraspEnvConfig(
        require_both_fingers=False,
        enable_domain_randomization=False
    )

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

    train_env = VecMonitor(DummyVecEnv([make_train_thunk(i) for i in range(N_ENVS)]))

    # ---- eval envs (DR off always) ----
    eval_env_lenient = make_env(
        GraspEnvConfig(require_both_fingers=False, enable_domain_randomization=False)
    )
    eval_env_strict = make_env(
        GraspEnvConfig(require_both_fingers=True, enable_domain_randomization=False)
    )

    # Action noise (TD3 needs it)
    action_dim = train_env.action_space.shape[0]
    action_noise = NormalActionNoise(
        mean=np.zeros(action_dim),
        sigma=ACTION_NOISE_STD * np.ones(action_dim),
    )

    model = TD3(
        "MlpPolicy",
        train_env,
        learning_rate=LR,
        buffer_size=BUFFER_SIZE,
        batch_size=BATCH_SIZE,
        gamma=GAMMA,
        tau=TAU,
        train_freq=TRAIN_FREQ,
        gradient_steps=GRADIENT_STEPS,
        learning_starts=LEARNING_STARTS,
        policy_delay=POLICY_DELAY,
        target_policy_noise=TARGET_POLICY_NOISE,
        target_noise_clip=TARGET_NOISE_CLIP,
        action_noise=action_noise,
        policy_kwargs=dict(net_arch=[256, 256]),
        verbose=1,
        device="auto",
        seed=seed,
        tensorboard_log=str(tb_dir),
    )

    ckpt_cb = CheckpointCallback(
        save_freq=20_000,
        save_path=str(models_dir),
        name_prefix="td3_ckpt"
    )

    dr_ranges = dict(
        friction_scale_range=(0.7, 1.4),
        mass_mult_range=(0.7, 1.5),
        damping_mult_range=(0.7, 1.5),
        solref_time_range=(0.008, 0.015),
    )
    dr_cb = DomainRandomizationCurriculumCallback(
        dr_start_steps=DR_START_STEPS,
        dr_ranges=dr_ranges,
        verbose=1
    )

    best_cb = BestByTwoMetricsCallback(
        eval_env_lenient=eval_env_lenient,
        eval_env_strict=eval_env_strict,
        save_dir=models_dir,
        eval_freq_steps=EVAL_FREQ_STEPS,
        n_eval_episodes=N_EVAL_EPISODES,
        verbose=1,
    )

    callbacks = CallbackList([ckpt_cb, dr_cb, best_cb])

    print("\n===============================================")
    print("Training TD3 (multi-seed 0-4)")
    print("Seed:", seed)
    print("Project root:", root)
    print("Run dir:", run_dir)
    print("Models dir:", models_dir)
    print("TensorBoard dir:", tb_dir)
    print("===============================================")

    try:
        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            callback=callbacks,
            progress_bar=True
        )
    except KeyboardInterrupt:
        interrupt_path = models_dir / "td3_interrupt.zip"
        model.save(str(interrupt_path))
        print(f"\nSaved interrupt model to: {interrupt_path.resolve()}")
        raise

    final_path = models_dir / "td3_final.zip"
    model.save(str(final_path))
    print(f"Saved final model to: {final_path.resolve()}")

    try:
        eval_env_lenient.close()
        eval_env_strict.close()
        train_env.close()
    except Exception:
        pass


def main():
    global N_ENVS, TOTAL_TIMESTEPS, LEARNING_STARTS, LR, GRADIENT_STEPS
    global EVAL_FREQ_STEPS, N_EVAL_EPISODES, DR_START_STEPS

    p = argparse.ArgumentParser()
    p.add_argument("--run_name", type=str, default=DEFAULT_RUN_NAME)
    p.add_argument(
        "--seeds",
        nargs="+",
        default=[str(s) for s in DEFAULT_SEEDS],
        help='Seeds like: --seeds 0 1 2 3 4 OR --seeds "0,1,2,3,4"',
    )

    p.add_argument("--total_timesteps", type=int, default=TOTAL_TIMESTEPS)
    p.add_argument("--n_envs", type=int, default=N_ENVS)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--learning_starts", type=int, default=LEARNING_STARTS)
    p.add_argument("--eval_freq_steps", type=int, default=EVAL_FREQ_STEPS)
    p.add_argument("--n_eval_episodes", type=int, default=N_EVAL_EPISODES)
    p.add_argument("--dr_start_steps", type=int, default=DR_START_STEPS)

    args = p.parse_args()

    N_ENVS = int(args.n_envs)
    TOTAL_TIMESTEPS = int(args.total_timesteps)
    LR = float(args.lr)
    LEARNING_STARTS = int(args.learning_starts)
    EVAL_FREQ_STEPS = int(args.eval_freq_steps)
    N_EVAL_EPISODES = int(args.n_eval_episodes)
    DR_START_STEPS = int(args.dr_start_steps)

    GRADIENT_STEPS = N_ENVS

    seeds = parse_seeds(args.seeds)

    print("===============================================")
    print("TD3 TRAIN LAUNCH")
    print("Run name:", args.run_name)
    print("Seeds:", seeds)
    print("Total timesteps:", TOTAL_TIMESTEPS)
    print("N_ENVS:", N_ENVS)
    print("LR:", LR)
    print("learning_starts:", LEARNING_STARTS)
    print("Save root:", Path(__file__).parent.resolve() / "runs")
    print("===============================================")

    for s in seeds:
        train_one_seed(seed=s, run_name=args.run_name)


if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    main()
    