import argparse
import json

from test_agent import test_agent
from rewards import get_mean_queued

import sumo_rl
import torch

STANDARD_ROUTE = 'networks/two-way-single-intersection/scenario-normal.rou.xml'
IMBALANCED_ROUTE = 'networks/two-way-single-intersection/scenario-imbalanced.rou.xml'
HEAVY_ROUTE = 'networks/two-way-single-intersection/scenario-heavy.rou.xml'
TIME_VARYING_ROUTE = 'networks/two-way-single-intersection/scenario-time-varying.rou.xml'
AGENT_NAMES = ["reinforce", "reinforce_baseline", "ppo"]

environments = [STANDARD_ROUTE, IMBALANCED_ROUTE, HEAVY_ROUTE, TIME_VARYING_ROUTE]

def parse():
    parser = argparse.ArgumentParser(description="Sumo RL Agents")
    # parser.add_argument('--agent_name', required=True)
    parser.add_argument('--net_file', default='networks/two-way-single-intersection/single-intersection.net.xml')
    parser.add_argument('--output_path', default=None)
    parser.add_argument('--use_gui', action='store_true')
    parser.add_argument('--num_seconds', default=3600)
    parser.add_argument('--num_episodes', type=int, default=10)
    parser.add_argument('--seed', type=int, default=1000)
    try:
        from argument import add_arguments
        parser = add_arguments(parser)
    except:
        pass
    args = parser.parse_args()
    return args

def eval_agent(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    try:
        for agent_name in AGENT_NAMES:
            rewards = {}
            for route_file in environments:
                filename = route_file.split('/')[-1].split('.')[0]
                env = sumo_rl.SumoEnvironment(
                            net_file=args.net_file,
                            route_file=route_file,
                            single_agent=True,
                            use_gui=args.use_gui,
                            num_seconds=int(args.num_seconds),
                            reward_fn=get_mean_queued
                            )
                if agent_name == "fixed":
                    from agents.fixed_time_agent import FixedTimeAgent
                    agent = FixedTimeAgent(env)
                    print("initializing fixed agent")
                elif agent_name == "random":
                    from agents.random_agent import RandomAgent
                    agent = RandomAgent(env)
                elif agent_name == "greedy":
                    from agents.greedy_agent import GreedyAgent
                    agent = GreedyAgent(env)
                elif agent_name == "reinforce":
                    from agents.reinforce_agent import ReinforceAgent
                    agent = ReinforceAgent(env)
                    agent.load_state_dict(torch.load("results/reinforce/normal/seed0/best_model.pth", map_location="cpu", weights_only=True))
                    agent.eval()
                elif agent_name == "reinforce_baseline":
                    from agents.reinforce_baseline_agent import ReinforceBaselineAgent
                    agent = ReinforceBaselineAgent(env)
                    agent.load_state_dict(torch.load('results/reinforce_baseline/normal/seed0/best_model.pth', map_location="cpu", weights_only=True))
                    agent.eval()
                elif agent_name == "ppo":
                    from agents.ppo.ppo_agent import PPOAgent
                    agent = PPOAgent(env)
                    agent.load_agent()
                else:
                    print("Agent not found, exiting...")
                    raise Exception("Agent not found")
                test_seeds = [i for i in range(1000, 1000+args.num_episodes)]
                mean_reward, all_rewards = test_agent(agent, env, num_episodes=args.num_episodes, seed=test_seeds, output_path=args.output_path, route_filename=filename)
                rewards[filename] = all_rewards
                env.close()
            with open(f"{args.output_path}{agent.__class__.__name__}_eval_rewards.json", "w") as f:
                json.dump(rewards, f)
    except Exception as e:
        raise e

if __name__ == '__main__':
    args = parse()
    eval_agent(args)