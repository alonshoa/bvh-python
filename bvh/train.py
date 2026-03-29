from __future__ import annotations

import argparse
import json
import os
from datetime import datetime

from .gym_env import BvhImitationEnv


def train_ppo(
    manifest_path: str,
    total_timesteps: int = 10_000,
    num_envs: int = 1,
    output_dir: str = 'output/bvh_ppo',
) -> str:
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.env_util import make_vec_env
    except ImportError as exc:
        raise RuntimeError('stable-baselines3 is required to train. Install it with "pip install stable-baselines3 gymnasium".') from exc

    os.makedirs(output_dir, exist_ok=True)
    run_id = datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')
    run_dir = os.path.abspath(os.path.join(output_dir, run_id))
    os.makedirs(run_dir, exist_ok=True)

    def env_factory():
        return BvhImitationEnv(manifest_path=manifest_path, render_mode=None)

    vec_env = make_vec_env(env_factory, n_envs=num_envs)
    model = PPO('MlpPolicy', vec_env, verbose=1)
    model.learn(total_timesteps=total_timesteps)
    model_path = os.path.join(run_dir, 'ppo_bvh_model')
    model.save(model_path)

    with open(os.path.join(run_dir, 'metrics.json'), 'w') as target:
        json.dump(
            {
                'manifest_path': os.path.abspath(manifest_path),
                'total_timesteps': int(total_timesteps),
                'num_envs': int(num_envs),
                'model_path': model_path + '.zip',
            },
            target,
            indent=2,
        )

    vec_env.close()
    return model_path + '.zip'


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Train a PPO policy on the BVH imitation environment.')
    parser.add_argument('manifest', help='Path to the BVH manifest JSON file.')
    parser.add_argument('--timesteps', type=int, default=10_000, help='Number of PPO timesteps.')
    parser.add_argument('--num-envs', type=int, default=1, help='Number of vectorized env instances.')
    parser.add_argument('--output-dir', default='output/bvh_ppo', help='Directory for checkpoints and metrics.')
    args = parser.parse_args(argv)

    model_path = train_ppo(
        manifest_path=args.manifest,
        total_timesteps=args.timesteps,
        num_envs=args.num_envs,
        output_dir=args.output_dir,
    )
    print(model_path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

