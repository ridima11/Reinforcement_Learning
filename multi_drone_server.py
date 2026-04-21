import os
from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from pettingzoo import ParallelEnv
import functools
from sb3_contrib import RecurrentPPO

app = Flask(__name__)
CORS(app)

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
        
        for a, act in actions.items():
            if act == 0: self.drones[a][0] -= 1
            elif act == 1: self.drones[a][0] += 1
            elif act == 2: self.drones[a][1] -= 1
            elif act == 3: self.drones[a][1] += 1
            self.drones[a][0] = int(np.clip(self.drones[a][0], 0, GRID-1))
            self.drones[a][1] = int(np.clip(self.drones[a][1], 0, GRID-1))
            
        for w in self.waste:
            if np.random.rand() < 0.2:
                w[0] = int(np.clip(w[0] + np.random.choice([-1, 0, 1]), 0, GRID-1))
                w[1] = int(np.clip(w[1] + np.random.choice([-1, 0, 1]), 0, GRID-1))

        for i, a1 in enumerate(self.agents):
            for a2 in self.agents[i+1:]:
                if self.drones[a1] == self.drones[a2] and self.drones[a1] != self.base:
                    rewards[a1] -= 2.0
                    rewards[a2] -= 2.0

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
            
            if not self.has_waste[a]:
                for w in self.waste:
                    if w == self.drones[a]:
                        self.waste.remove(w)
                        self.has_waste[a] = True
                        rewards[a] += 5.0
                        break
            
            if self.has_waste[a] and self.drones[a] == self.base:
                rewards[a] += 20.0
                self.has_waste[a] = False

        terminated = False
        if len(self.waste) == 0 and not any(self.has_waste.values()):
            terminated = True
            for a in self.agents:
                rewards[a] += 100.0
                
        truncated = self.step_count >= MAX_STEPS
        
        terminations = {a: terminated for a in self.agents}
        truncations = {a: truncated for a in self.agents}
        infos = {a: {} for a in self.agents}
        observations = {a: self._get_obs(a) for a in self.agents}
        
        if terminated or truncated:
            self.agents = []
            
        return observations, rewards, terminations, truncations, infos

print("[INFO] Loading Multi-Agent RecurrentPPO model...")
model = RecurrentPPO.load("multi_drone_model")
print("[INFO] Model loaded! Server ready.")

# Per-session State
env = MultiDroneOceanEnv()
obs_dict, _ = env.reset()
lstm_state = None
total_reward = {a: 0.0 for a in env.possible_agents}
deposits = 0
pickups = 0

def get_state(events=None, rewards_this_step=None, terminated=False, truncated=False):
    if events is None: events = []
    if rewards_this_step is None: rewards_this_step = {a: 0.0 for a in env.possible_agents}
    
    return {
        "drones":      {a: env.drones.get(a, [0,0]) for a in env.possible_agents},
        "has_waste":   {a: env.has_waste.get(a, False) for a in env.possible_agents},
        "base":        env.base,
        "waste":       env.waste,
        "step_count":  env.step_count,
        "total_reward": round(sum(total_reward.values()), 3),
        "drone_rewards": {a: round(total_reward[a], 3) for a in env.possible_agents},
        "pickups":     pickups,
        "deposits":    deposits,
        "events":      events,
        "terminated":  terminated,
        "truncated":   truncated,
        "grid":        GRID,
        "max_steps":   MAX_STEPS,
    }

@app.route("/")
def index():
    html_path = os.path.join(os.path.dirname(__file__), "multi_drone_ui.html")
    return send_file(html_path)

@app.route("/reset", methods=["POST"])
def reset():
    global obs_dict, lstm_state, total_reward, deposits, pickups
    obs_dict, _ = env.reset()
    lstm_state = None
    total_reward = {a: 0.0 for a in env.possible_agents}
    deposits = 0
    pickups = 0
    return jsonify(get_state(events=["Mission reset!"]))

@app.route("/step", methods=["POST"])
def step():
    global obs_dict, lstm_state, total_reward, deposits, pickups
    
    # Check if env is done
    if not env.agents:
        return jsonify(get_state(terminated=True))

    agents = env.agents[:]
    obs_array = np.array([obs_dict[a] for a in agents])
    
    actions_array, lstm_state = model.predict(obs_array, state=lstm_state, deterministic=True)
    actions_dict = {a: int(act) for a, act in zip(agents, actions_array)}

    # Track before state for events
    prev_has_waste = {a: env.has_waste[a] for a in agents}
    prev_waste_count = len(env.waste)

    obs_dict, rewards_dict, terms_dict, truncs_dict, infos_dict = env.step(actions_dict)
    
    events = []
    
    # If environment just terminated/truncated
    terminated = all(terms_dict.values()) if terms_dict else True
    truncated = all(truncs_dict.values()) if truncs_dict else True
    if len(env.waste) == 0 and not any(env.has_waste.values()):
        terminated = True
    
    if not terminated and not truncated:
        for a in agents:
            total_reward[a] += rewards_dict[a]
            if prev_has_waste[a] and not env.has_waste[a]:
                deposits += 1
                events.append(f"🏠 {a} deposited waste! (+20)")
            elif not prev_has_waste[a] and env.has_waste[a]:
                pickups += 1
                events.append(f"✅ {a} picked up waste!")
    
    if terminated:
        events.append("🎉 All waste cleared! Team bonus (+100) awarded!")
        # Add final rewards
        for a in agents:
            total_reward[a] += rewards_dict.get(a, 0.0)
    elif truncated:
        events.append("⚠️ Max steps reached. Mission ended.")

    return jsonify(get_state(events=events, rewards_this_step=rewards_dict, terminated=terminated, truncated=truncated))

@app.route("/status", methods=["GET"])
def status():
    return jsonify({"status": "ok", "model": "Multi-Agent IPPO"})

if __name__ == "__main__":
    print("[INFO] Multi-Drone RL Server running at http://localhost:5055")
    app.run(host="0.0.0.0", port=5055, debug=False)
