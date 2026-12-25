"""Check basic environment construction, reset and stepping; not a performance test."""
from pathlib import Path
import numpy as np
from grasp_mismatch_env import GraspMismatchEnv
from grasp_mismatch_env_curriculum import GraspMismatchEnv as CurriculumEnv
from grasp_mismatch_env_contact_design import GraspMismatchEnv as ContactEnv


def main():
    xml = Path(__file__).resolve().parent / 'assets' / 'grasp_lift_stage_gripper_v2.xml'
    for cls in (GraspMismatchEnv, CurriculumEnv, ContactEnv):
        env = cls(xml_path=str(xml))
        try:
            obs, info = env.reset(seed=0)
            assert env.observation_space.contains(obs), 'Invalid reset observation'
            env.action_space.seed(0)
            for _ in range(20):
                obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
                assert env.observation_space.contains(obs), 'Invalid step observation'
                assert np.isfinite(reward), 'Nonfinite reward'
                if terminated or truncated:
                    obs, info = env.reset()
            print(f'{cls.__module__}: PASS')
        finally:
            env.close()


if __name__ == '__main__':
    main()
