import json
import os
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from reinforcement.train_rl import train_rl_agent
from reinforcement.train_multi_run import evaluate_on_fixed_test_set


def main() -> None:
    seed = 42
    episodes = 200
    n_clients = 20

    _, history = train_rl_agent(
        num_episodes=episodes,
        config_path='config/config.yaml',
        save_dir='results/models/rl_agent_scalability_20clients',
        verbose=True,
        seed=seed,
        n_clients=n_clients,
    )

    eval_metrics = evaluate_on_fixed_test_set(
        seed=seed,
        run_id=1,
        dataset='edge_iiotset',
    )

    convergence_episode = -1
    for idx, acc in enumerate(history.get('episode_accuracy', []), 1):
        if acc >= 0.99:
            convergence_episode = idx
            break

    payload = {
        'seed': seed,
        'episodes': episodes,
        'n_clients': n_clients,
        'accuracy': float(eval_metrics['accuracy']),
        'macro_f1': float(eval_metrics['macro_f1']),
        'weighted_f1': float(eval_metrics['weighted_f1']),
        'privacy_used': float(np.mean(history.get('episode_privacy_used', [0.0]))),
        'rdp_epsilon': float(history.get('rdp_epsilon', np.nan)),
        'avg_reward': float(np.mean(history.get('episode_rewards', [0.0]))),
        'convergence_episode': int(convergence_episode),
    }

    out_path = Path('results/tables/scalability_20clients.json')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as file:
        json.dump(payload, file, indent=2)

    print(f"Saved scalability result to {out_path}")
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
