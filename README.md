# Robust Reinforcement Learning for Robotic Grasping

A MuJoCo-based investigation of reinforcement learning policy robustness and generalization in contact-rich robotic manipulation.

## Research Overview

Reinforcement learning policies trained under nominal simulation conditions may experience performance degradation when physical properties or contact dynamics change. This research investigates how variations in object mass, friction, damping and contact parameters affect robotic grasping performance.

The study compares three reinforcement learning algorithms:

- Soft Actor-Critic (SAC)
- Twin Delayed Deep Deterministic Policy Gradient (TD3)
- Proximal Policy Optimization (PPO)

The objective is to understand policy sensitivity to physical uncertainties and investigate approaches for improving robustness and generalization beyond nominal training conditions.

## Research Methodology

- Development of a custom robotic grasping and lifting environment using MuJoCo and Gymnasium.
- Training and comparison of SAC, TD3 and PPO using Stable-Baselines3.
- Systematic evaluation under variations in friction, object mass, damping and contact parameters.
- Investigation of static domain randomization and mechanics-aware curriculum learning.
- Evaluation of rigid and compliant contact configurations.
- Investigation of zero-shot generalization and fine-tuning across different object geometries.

## Experimental Results

### Algorithm Comparison

The trained policies were evaluated using grasping success rates, learning performance and sensitivity to changes in physical parameters.
![Algorithm Comparison](Robust-RL-Robotic-Grasping/figures/final_eval_bars.png)

*Figure 1. Grasping performance comparison of SAC, TD3 and PPO.*

### Mechanics-Aware Robustness

Two-dimensional parameter sweeps were conducted to investigate the combined effects of:

- Friction and object mass.
- Damping and contact solver parameters.

These experiments help identify operating conditions under which learned grasping policies remain effective or experience performance degradation.
![Friction and Mass](Robust-RL-Robotic-Grasping/figures/heatmap_sac_friction_mass_strict.png)

*Figure 2. SAC policy robustness under friction and mass variations.*

![Damping and Solref](Robust-RL-Robotic-Grasping/figures/heatmap_sac_damping_solref_strict.png)

*Figure 3. SAC policy robustness under contact mechanics variations.*

### Geometry Transfer

Policy generalization was investigated across different object geometries, including an L-shaped object.

| Evaluation approach   | Nominal grasping success rate |
| --------------------- | ----------------------------: |
| Training from scratch |                         39.2% |
| Zero-shot transfer    |                        52.25% |
| Fine-tuned policy     |                         80.6% |

The results demonstrate the potential of transferring and adapting previously learned grasping policies to unfamiliar object geometries. These values represent the corresponding experimental configurations rather than a controlled comparison under identical training budgets.

## Technologies

- Python
- MuJoCo
- Gymnasium
- Stable-Baselines3
- PyTorch
- NumPy

## Installation

```bash
git clone https://github.com/wafikwara2/Robust-RL-Robotic-Grasping.git
cd Robust-RL-Robotic-Grasping/Robust-RL-Robotic-Grasping
pip install -r requirements.txt
```

## Environment Validation

```bash
python smoke_test.py
```

## Repository Scope

This repository contains the core simulation environments, reinforcement learning training scripts, selected evaluation utilities, object models and representative experimental figures.

The complete experimental dataset and trained model checkpoints are not included in this release. Full experimental reproduction has not yet been independently verified.

## Research Interests

- Reinforcement learning for robotic manipulation
- Robust and adaptive autonomous systems
- Decision-making under uncertainty
- Contact-rich manipulation
- Policy generalization and transfer learning

## Author

**Wafik Uddin Wara**

Department of Mechanical Engineering
Khulna University of Engineering & Technology (KUET), Bangladesh

[GitHub Profile](https://github.com/wafikwara2)
