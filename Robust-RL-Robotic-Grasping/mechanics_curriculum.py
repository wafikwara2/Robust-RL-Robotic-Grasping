from __future__ import annotations

from dataclasses import dataclass, asdict
from stable_baselines3.common.callbacks import BaseCallback


@dataclass
class DRProfile:
    label: str
    enabled: bool = True
    friction_scale_range: tuple[float, float] = (1.0, 1.0)
    mass_mult_range: tuple[float, float] = (1.0, 1.0)
    damping_mult_range: tuple[float, float] = (1.0, 1.0)
    solref_time_range: tuple[float, float] = (0.01, 0.01)
    coupled_prob: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def build_default_schedule():
    return [
        (
            0.10,
            DRProfile(
                label="nominal_warmup",
                enabled=True,
                friction_scale_range=(1.00, 1.00),
                mass_mult_range=(1.00, 1.00),
                damping_mult_range=(1.00, 1.00),
                solref_time_range=(0.010, 0.010),
                coupled_prob=0.00,
            ),
        ),
        (
            0.30,
            DRProfile(
                label="friction_only",
                enabled=True,
                friction_scale_range=(0.70, 1.40),
                mass_mult_range=(1.00, 1.00),
                damping_mult_range=(1.00, 1.00),
                solref_time_range=(0.010, 0.010),
                coupled_prob=0.00,
            ),
        ),
        (
            0.50,
            DRProfile(
                label="mass_only",
                enabled=True,
                friction_scale_range=(0.95, 1.05),
                mass_mult_range=(0.70, 1.50),
                damping_mult_range=(1.00, 1.00),
                solref_time_range=(0.010, 0.010),
                coupled_prob=0.00,
            ),
        ),
        (
            0.70,
            DRProfile(
                label="damping_solref",
                enabled=True,
                friction_scale_range=(0.95, 1.05),
                mass_mult_range=(0.90, 1.10),
                damping_mult_range=(0.70, 1.50),
                solref_time_range=(0.008, 0.015),
                coupled_prob=0.00,
            ),
        ),
        (
            1.00,
            DRProfile(
                label="full_coupled",
                enabled=True,
                friction_scale_range=(0.70, 1.40),
                mass_mult_range=(0.70, 1.50),
                damping_mult_range=(0.70, 1.50),
                solref_time_range=(0.008, 0.015),
                coupled_prob=0.35,
            ),
        ),
    ]


class MechanicsCurriculumCallback(BaseCallback):
    def __init__(self, total_timesteps: int, schedule=None, verbose: int = 1):
        super().__init__(verbose)
        self.total_timesteps_target = int(total_timesteps)
        self.schedule = schedule if schedule is not None else build_default_schedule()
        self.current_label = None

    def _profile_for_progress(self, frac: float):
        for end_frac, profile in self.schedule:
            if frac <= end_frac:
                return profile
        return self.schedule[-1][1]

    def _apply_profile(self, profile):
        self.training_env.env_method("set_randomization_profile", profile.to_dict())
        self.current_label = profile.label
        if self.verbose:
            print(f"[Curriculum] stage -> {profile.label}")

    def _on_training_start(self) -> None:
        profile = self._profile_for_progress(0.0)
        self._apply_profile(profile)

    def _on_step(self) -> bool:
        frac = min(1.0, float(self.num_timesteps) / max(1, self.total_timesteps_target))
        profile = self._profile_for_progress(frac)

        if profile.label != self.current_label:
            self._apply_profile(profile)

        self.logger.record("curriculum/progress_frac", frac)
        return True
