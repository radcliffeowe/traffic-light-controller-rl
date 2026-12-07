from tqdm import tqdm
import os
import numpy as np
import pandas as pd

from metrics import MetricsCollector

def test_agent(agent, env, num_episodes=5, seed: int | list=42, output_path=None, route_filename=None):
    print("Testing agent...")
    # metrics_collector = MetricsCollector(env)
    total_rewards = []
    metrics_df = None
    if isinstance(seed, int):
        seed = [seed] * num_episodes
    for episode in tqdm(range(num_episodes)):
        truncated=False
        terminated=False
        episode_rewards = []
        state = env.reset(seed[episode])
        metrics_collector = MetricsCollector(env)

        while not terminated and not truncated:
            if isinstance(state, tuple):
                state = state[0]  # first observation sometimes includes info dict
            action = agent.make_action(state, test=True)
            if isinstance(action, tuple):
                action = action[0]
            state, reward, terminated, truncated, info = env.step(action)
            episode_rewards.append(reward)
            metrics_collector.record_metrics()
        total_rewards.append(np.mean(episode_rewards))
        df = metrics_collector.get_summary()
        df['episode'] = episode
        df['seed'] = seed[episode]
        if metrics_df is None:
            metrics_df = df
        else:
            metrics_df = pd.concat([metrics_df, df], axis=0, ignore_index=True)
    if output_path:
        metrics_df.to_csv(f"{os.path.dirname(output_path)}/{agent.__class__.__name__}_eval{f'_{route_filename}' if route_filename else None}.csv")
    return np.nanmean(total_rewards), total_rewards


