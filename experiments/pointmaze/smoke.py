"""Check the simulator and numerical runtime inside the experiment image."""
import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np
import torch


def main():
    gym.register_envs(gymnasium_robotics)
    with gym.make('PointMaze_Medium-v3', continuing_task=False) as env:
        obs, _ = env.reset(seed=17)
        assert obs['observation'].shape == (4,)
        obs, *_ = env.step(np.zeros(2, dtype=env.action_space.dtype))
        assert np.isfinite(obs['observation']).all()
        print('MuJoCo', mujoco.__version__, 'native dt', env.unwrapped.point_env.dt,
              'NumPy', np.__version__, 'Torch', torch.__version__, flush=True)


if __name__ == '__main__':
    main()
