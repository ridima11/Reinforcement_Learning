import numpy as np
import gymnasium as gym
from gymnasium import spaces
from pettingzoo import ParallelEnv
import functools
from stable_baselines3 import PPO
from sb3_contrib import RecurrentPPO
from supersuit import pettingzoo_env_to_vec_env_v1, concat_vec_envs_v1

GRID = 15
MAX_STEPS = 200
N_AGENTS = 3
N_CLUSTERS = 3
WASTE_PER_CLUSTER = 4

class MultiDroneOceanEnv(ParallelEnv):
    metadata = {"render_modes": ["human"], "name": "multi_drone_v0"}

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.possible_agents = [f"drone_{i}" for i in range(N_AGENTS)]
        self.agents = self.possible_agents[:]

        self.action_spaces = {agent: spaces.Discrete(4) for agent in self.possible_agents}
        self.observation_spaces = {agent: spaces.Box(low=0, high=1, shape=(11,), dtype=np.float32) for agent in self.possible_agents}

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        return self.observation_spaces[agent]

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return self.action_spaces[agent]

    def reset(self, seed=None, options=None):
        self.agents = self.possible_agents[:]
        self.step_count = 0
        self.base = [0, 0]
        
        # Initialize drones near base
        self.drones = {agent: [np.random.randint(0, 3), np.random.randint(0, 3)] for agent in self.agents}
        self.has_waste = {agent: False for agent in self.agents}

        self.waste = []
        for _ in range(N_CLUSTERS):
            cr = int(np.random.randint(4, GRID-2))
            cc = int(np.random.randint(4, GRID-2))
            for _ in range(WASTE_PER_CLUSTER):
                wr = int(np.clip(cr + np.random.choice([-1, 0, 1]), 0, GRID-1))
                wc = int(np.clip(cc + np.random.choice([-1, 0, 1]), 0, GRID-1))
                if [wr, wc] != [0, 0] and [wr, wc] not in self.waste:
                    self.waste.append([wr, wc])
                    
        # Ensure we have enough waste if overlaps happened
        while len(self.waste) < N_CLUSTERS * WASTE_PER_CLUSTER:
            wr = int(np.random.randint(1, GRID))
            wc = int(np.random.randint(1, GRID))
            if [wr, wc] not in self.waste:
                self.waste.append([wr, wc])

        observations = {a: self._get_obs(a) for a in self.agents}
        infos = {a: {} for a in self.agents}
        return observations, infos

    def _get_obs(self, agent):
        r, c = self.drones[agent]
        if len(self.waste) > 0:
            nearest = min(self.waste, key=lambda w: np.linalg.norm(np.array(w) - np.array(self.drones[agent])))
            wr, wc = nearest
        else:
            wr, wc = 0, 0
            
        others = []
        for a in self.possible_agents:
            if a != agent:
                if a in self.agents:
                    others.extend([self.drones[a][0] / GRID, self.drones[a][1] / GRID])
                else:
                    others.extend([0, 0])
                
        return np.array([
            r / GRID, c / GRID,
            wr / GRID, wc / GRID,
            self.base[0] / GRID, self.base[1] / GRID,
            1.0 if self.has_waste[agent] else 0.0
        ] + others, dtype=np.float32)

    def step(self, actions):
        self.step_count += 1
        rewards = {a: -0.01 for a in self.agents}
        
        old_drones = {a: np.array(self.drones[a]) for a in self.agents}
        
        # Move drones
        for a, act in actions.items():
            if act == 0: self.drones[a][0] -= 1
            elif act == 1: self.drones[a][0] += 1
            elif act == 2: self.drones[a][1] -= 1
            elif act == 3: self.drones[a][1] += 1
            self.drones[a][0] = int(np.clip(self.drones[a][0], 0, GRID-1))
            self.drones[a][1] = int(np.clip(self.drones[a][1], 0, GRID-1))
            
        # Waste drift
        for w in self.waste:
            if np.random.rand() < 0.2:
                w[0] = int(np.clip(w[0] + np.random.choice([-1, 0, 1]), 0, GRID-1))
                w[1] = int(np.clip(w[1] + np.random.choice([-1, 0, 1]), 0, GRID-1))

        # Collisions
        for i, a1 in enumerate(self.agents):
            for a2 in self.agents[i+1:]:
                if self.drones[a1] == self.drones[a2] and self.drones[a1] != self.base:
                    rewards[a1] -= 2.0
                    rewards[a2] -= 2.0

        # Rewards & Logic
        for a in self.agents:
            old_pos = old_drones[a]
            new_pos = np.array(self.drones[a])
            
            if len(self.waste) > 0:
                nearest = min(self.waste, key=lambda w: np.linalg.norm(np.array(w) - old_pos))
            else:
                nearest = [0, 0]
                
            target = np.array(nearest) if not self.has_waste[a] else np.array(self.base)
            
            old_dist = np.linalg.norm(target - old_pos)
            new_dist = np.linalg.norm(target - new_pos)
            rewards[a] += (old_dist - new_dist) * 1.2
            
            # Collect
            if not self.has_waste[a]:
                for w in self.waste:
                    if w == self.drones[a]:
                        self.waste.remove(w)
                        self.has_waste[a] = True
                        rewards[a] += 5.0
                        break
            
            # Deposit
            if self.has_waste[a] and self.drones[a] == self.base:
                rewards[a] += 20.0
                self.has_waste[a] = False

        terminated = False
        if len(self.waste) == 0 and not any(self.has_waste.values()):
            terminated = True
            for a in self.agents:
                rewards[a] += 100.0  # Shared finish bonus
                
        truncated = self.step_count >= MAX_STEPS
        
        terminations = {a: terminated for a in self.agents}
        truncations = {a: truncated for a in self.agents}
        infos = {a: {} for a in self.agents}
        observations = {a: self._get_obs(a) for a in self.agents}
        
        if terminated or truncated:
            self.agents = []
            
        return observations, rewards, terminations, truncations, infos

if __name__ == "__main__":
    print("[INFO] Setting up Multi-Drone Environment...")
    env = MultiDroneOceanEnv()
    env_vec = pettingzoo_env_to_vec_env_v1(env)
    env_vec = concat_vec_envs_v1(env_vec, 4, num_cpus=1, base_class="stable_baselines3")

    model = RecurrentPPO(
        "MlpLstmPolicy",
        env_vec,
        verbose=1,
        learning_rate=3e-4,
        n_steps=256,
        batch_size=128,
        ent_coef=0.05,
        policy_kwargs=dict(
            lstm_hidden_size=256,
            net_arch=[256, 128]
        )
    )

    print("[INFO] Starting training! This will take about 2-3 minutes locally...")
    model.learn(total_timesteps=10_000)
    print("[INFO] Training finished!")
    
    model.save("multi_drone_model")
    print("[INFO] Saved model to multi_drone_model.zip")
