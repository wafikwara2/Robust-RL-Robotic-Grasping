from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv

from grasp_mismatch_env_curriculum import GraspMismatchEnv, GraspEnvConfig
from mechanics_curriculum import MechanicsCurriculumCallback, build_default_schedule


class BestStrictEvalCallback(BaseCallback):
    def __init__(
        self,
        eval_env,
        eval_freq: int,
        n_eval_episodes: int,
        save_path: str,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = int(eval_freq)
        self.n_eval_episodes = int(n_eval_episodes)
        self.save_path = Path(save_path)
        self.best_score = -np.inf

    def _evaluate(self):
        scores = []
        for ep in range(self.n_eval_episodes):
            obs, info = self.eval_env.reset(seed=10000 + ep)
            terminated = False
            truncated = False
            while not (terminated or truncated):
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = self.eval_env.step(action)
            scores.append(float(info.get("is_success", False)))
        return float(np.mean(scores))

    def _on_step(self) -> bool:
        if self.eval_freq <= 0 or (self.n_calls % self.eval_freq) != 0:
            return True

        sr = self._evaluate()
        self.logger.record("eval/strict_sr_det", sr)

        if self.verbose:
            print(f"[Eval] strict deterministic success = {sr:.4f}")

        if sr > self.best_score:
            self.best_score = sr
            out = self.save_path / "best_strict"
            self.model.save(str(out))
            if self.verbose:
                print(f"[Eval] new best saved -> {out}.zip")

        return True


def make_train_env(xml_path: str, seed: int):
    def _init():
        cfg = GraspEnvConfig(
            require_both_fingers=False,
            enable_domain_randomization=True,
        )
        env = GraspMismatchEnv(xml_path=xml_path, config=cfg)
        env.reset(seed=seed)
        return Monitor(env)

    return _init


def make_eval_env(xml_path: str):
    cfg = GraspEnvConfig(
        require_both_fingers=True,
        enable_domain_randomization=False,
    )
    return GraspMismatchEnv(xml_path=xml_path, config=cfg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--xml_path", type=str, default="assets/grasp_lift_stage_gripper_v2.xml")
    parser.add_argument("--timesteps", type=int, default=300_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--run_root", type=str, default="runs")
    parser.add_argument("--run_name", type=str, default="q1_curriculum_sac")
    parser.add_argument("--eval_freq", type=int, default=10_000)
    parser.add_argument("--n_eval_episodes", type=int, default=30)
    parser.add_argument("--init_model", type=str, default="")
    args = parser.parse_args()

    set_random_seed(args.seed)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.run_root) / f"{args.run_name}_seed{args.seed}_{ts}"
    model_dir = run_dir / "models"
    tb_dir = run_dir / "tb"
    model_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)

    env = DummyVecEnv([make_train_env(args.xml_path, args.seed)])
    eval_env = make_eval_env(args.xml_path)

    schedule = build_default_schedule()
    with open(run_dir / "curriculum_schedule.json", "w", encoding="utf-8") as f:
        json.dump(
            [{"end_frac": end_frac, **profile.to_dict()} for end_frac, profile in schedule],
            f,
            indent=2,
        )

    curriculum_cb = MechanicsCurriculumCallback(
        total_timesteps=args.timesteps,
        schedule=schedule,
        verbose=1,
    )

    checkpoint_cb = CheckpointCallback(
        save_freq=25_000,
        save_path=str(model_dir),
        name_prefix="ckpt",
        save_replay_buffer=False,
        save_vecnormalize=False,
    )

    best_eval_cb = BestStrictEvalCallback(
        eval_env=eval_env,
        eval_freq=args.eval_freq,
        n_eval_episodes=args.n_eval_episodes,
        save_path=str(model_dir),
        verbose=1,
    )

    callbacks = CallbackList([curriculum_cb, checkpoint_cb, best_eval_cb])

    if args.init_model:
        print(f"[INFO] warm-starting from: {args.init_model}")
        model = SAC.load(args.init_model, env=env, device=args.device)
    else:
        model = SAC(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            buffer_size=300_000,
            learning_starts=10_000,
            batch_size=256,
            tau=0.005,
            gamma=0.99,
            train_freq=1,
            gradient_steps=1,
            ent_coef="auto",
            policy_kwargs=dict(net_arch=[256, 256]),
            tensorboard_log=str(tb_dir),
            seed=args.seed,
            verbose=1,
            device=args.device,
        )

    model.learn(
        total_timesteps=args.timesteps,
        callback=callbacks,
        progress_bar=True,
        tb_log_name="sac_curriculum",
    )

    final_path = model_dir / "final_model"
    model.save(str(final_path))
    print(f"[DONE] saved final model -> {final_path}.zip")


if __name__ == "__main__":
    main()
  
  