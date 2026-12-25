# Mechanics-Aware Robustness Analysis of Reinforcement Learning for Robotic Grasping

MuJoCo-based grasp-and-lift research comparing SAC, TD3 and PPO under contact mechanics mismatch. The simulation uses a Cartesian stage and two-finger gripper. This repository contains the available training code, simulation assets and curriculum/contact-design environment variants.

## Research scope

- Compare reinforcement learning controllers under friction, object mass, joint damping and contact solver parameter variations.
- Investigate static domain randomization and mechanics-aware curriculum training.
- Explore simulated contact-response designs and object geometry transfer.

## Setup

Python 3.10 or 3.11 is recommended. From the repository root:

```bash
python -m venv .venv
```

Activate on Windows PowerShell with `.\.venv\Scripts\Activate.ps1`, or on Linux/macOS with `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
python smoke_test.py
```

## Training

Run from the repository root. Example single-seed commands using the supplied scripts:

```bash
python train_sac.py --seeds 0 --total_timesteps 300000
python train_td3.py --seeds 0 --total_timesteps 300000
python train_ppo.py --seeds 0 --total_timesteps 1000000
python train_sac_curriculum.py --seed 0 --timesteps 300000 --device cpu
```

These are example training commands, not a complete reproduction protocol for the manuscript. Use `--help` to inspect options. Training outputs are written under `runs/` by default. PPO uses observation normalization; retain its normalization statistics with its checkpoint.

## Repository contents

| File | Purpose |
| --- | --- |
| `grasp_mismatch_env.py` | Base Gymnasium grasping environment |
| `grasp_mismatch_env_curriculum.py` | Curriculum-compatible environment |
| `grasp_mismatch_env_contact_design.py` | Simulated contact-design environment |
| `contact_designs.py` | Contact-design parameter definitions |
| `mechanics_curriculum.py` | Domain randomization schedule and callback |
| `train_sac.py`, `train_td3.py`, `train_ppo.py` | Baseline training scripts |
| `train_sac_curriculum.py` | Curriculum SAC training |
| `assets/` | MuJoCo XML models and object variants |
| `eval_runs_variant.py` | SAC checkpoint evaluation across domain-randomization training variants |
| `smoke_test.py` | Basic environment reset/step check |

## Reproducibility status

This is a partial research-code release. Standalone robustness-map evaluation, geometry-transfer experiment drivers, safety-cost training, final checkpoints and plotting scripts are not included in the supplied files. The manuscript experiments cannot yet be reproduced end to end from this repository alone. Dependency versions are suggested rather than recovered from the original training environment. The smoke test must be run locally before relying on the setup.

The study is simulation-based; no physical-robot validation is claimed.

## Recorded experimental results

This curated portfolio release includes four selected figures from the original simulation experiments. Raw episode logs, intermediate studies and spreadsheets are retained in the original research archive, not distributed here. The figures are historical outputs and have not been independently regenerated.

## Experimental figures

Original research figures supplied with the project. These are archived experimental outputs, not regenerated or independently validated in this release.

![Final evaluation comparison](figures/final_eval_bars.png)

![Learning curves](figures/learning_curve_compare_q1.png)

![SAC friction–mass strict success](figures/heatmap_sac_friction_mass_strict.png)

![SAC damping–solref strict success](figures/heatmap_sac_damping_solref_strict.png)



## SAC variant evaluation

The supplied evaluator discovers run directories containing `models/best_strict.zip` and identifies training variants and contact designs using run names or `models/run_config.txt`. Example (replace `runs` with your checkpoint directory):

```bash
python eval_runs_variant.py --variant full_static --run_roots runs --xml_path assets/grasp_lift_stage_gripper_v2.xml --contact_design compliant --episodes 100 --policy_mode det --out_dir evaluation_outputs/nominal
```

Add `--enable_domain_randomization` and use a separate output directory for randomized evaluation. This evaluates SAC only; the variant argument selects training runs, not the evaluation randomization dimensions. Randomized evaluation varies all four mechanics parameters. The script reports episode success and episode lengths across all episodes, including failures. Checkpoints are not included; runtime compatibility has not been verified.
