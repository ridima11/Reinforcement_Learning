from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
import numpy as np
import gymnasium as gym
import os
from gymnasium import spaces
from sb3_contrib import RecurrentPPO

app = Flask(__name__)
CORS(app)  # allows the HTML page to talk to this server

# ── Environment constants (must match training) ──────────────────────────────
GRID = 10
MAX_STEPS = 100
N_WASTE = 3

# ── Re-define the same environment class used during training ─────────────────
class OceanEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(low=0, high=1, shape=(7,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.drone = [0, 0]
        self.base  = [0, 0]
        self.has_waste = False
        self.step_count = 0
        self.waste = []
        while len(self.waste) < N_WASTE:
            r = int(np.random.randint(0, GRID))
            c = int(np.random.randint(0, GRID))
            if [r, c] != [0, 0]:
                self.waste.append([r, c])
        return self._get_obs(), {}

    def step(self, action):
        reward = -0.01
        self.step_count += 1
        old_pos = np.array(self.drone)

        if action == 0: self.drone[0] -= 1
        elif action == 1: self.drone[0] += 1
        elif action == 2: self.drone[1] -= 1
        elif action == 3: self.drone[1] += 1
        self.drone[0] = int(np.clip(self.drone[0], 0, GRID - 1))
        self.drone[1] = int(np.clip(self.drone[1], 0, GRID - 1))
        new_pos = np.array(self.drone)

        for w in self.waste:
            if np.random.rand() < 0.3:
                w[0] += np.random.choice([-1, 0, 1])
                w[1] += np.random.choice([-1, 0, 1])
                w[0] = int(np.clip(w[0], 0, GRID - 1))
                w[1] = int(np.clip(w[1], 0, GRID - 1))

        if len(self.waste) > 0:
            nearest = min(self.waste, key=lambda w: np.linalg.norm(np.array(w) - old_pos))
        else:
            nearest = [0, 0]

        target = np.array(nearest) if not self.has_waste else np.array(self.base)
        old_dist = np.linalg.norm(target - old_pos)
        new_dist = np.linalg.norm(target - new_pos)
        reward += (old_dist - new_dist) * 1.2

        terminated = False

        if not self.has_waste:
            for w in self.waste:
                if w == self.drone:
                    self.waste.remove(w)
                    self.has_waste = True
                    reward += 5
                    break

        if self.has_waste and self.drone == self.base:
            reward += 20
            self.has_waste = False

        if len(self.waste) == 0 and not self.has_waste:
            reward += 50
            terminated = True

        truncated = self.step_count >= MAX_STEPS
        return self._get_obs(), reward, terminated, truncated, {}

    def _get_obs(self):
        row, col = self.drone
        if len(self.waste) > 0:
            nearest = min(self.waste, key=lambda w: np.linalg.norm(np.array(w) - self.drone))
            wr, wc = nearest
        else:
            wr, wc = 0, 0
        return np.array([
            row / GRID, col / GRID,
            wr / GRID, wc / GRID,
            self.base[0] / GRID, self.base[1] / GRID,
            1.0 if self.has_waste else 0.0
        ], dtype=np.float32)

# ── Load the trained model once at startup ────────────────────────────────────
print("[INFO] Loading RecurrentPPO model...")
model = RecurrentPPO.load("ocean_cleanup_model")
print("[INFO] Model loaded! Server ready.")

# ── Per-session state ─────────────────────────────────────────────────────────
env = OceanEnv()
obs, _ = env.reset()
lstm_state   = None
total_reward = 0.0
deposits     = 0          # number of successful deposits
pickups      = 0          # number of waste pieces picked up
prev_waste_count = N_WASTE
prev_has_waste   = False

# ── Helper ────────────────────────────────────────────────────────────────────
def get_state(event="none", reward_this_step=0.0, terminated=False, truncated=False):
    return {
        "drone":        list(env.drone),
        "base":         list(env.base),
        "waste":        [list(w) for w in env.waste],
        "has_waste":    bool(env.has_waste),
        "step_count":   env.step_count,
        "total_reward": round(total_reward, 3),
        "reward_step":  round(reward_this_step, 3),
        "pickups":      pickups,
        "deposits":     deposits,
        "event":        event,        # "collect" | "deposit" | "finish" | "none"
        "terminated":   terminated,
        "truncated":    truncated,
        "grid":         GRID,
        "max_steps":    MAX_STEPS,
    }

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    html_path = os.path.join(os.path.dirname(__file__), "ocean_cleanup_ui.html")
    return send_file(html_path)

@app.route("/reset", methods=["POST"])
def reset():
    global obs, lstm_state, total_reward, deposits, pickups
    global prev_waste_count, prev_has_waste
    obs, _ = env.reset()
    lstm_state       = None
    total_reward     = 0.0
    deposits         = 0
    pickups          = 0
    prev_waste_count = N_WASTE
    prev_has_waste   = False
    return jsonify(get_state())

@app.route("/step", methods=["POST"])
def step():
    global obs, lstm_state, total_reward, deposits, pickups
    global prev_waste_count, prev_has_waste

    action, lstm_state = model.predict(obs, state=lstm_state, deterministic=True)

    obs, reward, terminated, truncated, _ = env.step(int(action))
    total_reward += reward

    # Detect what happened this step by comparing before/after
    cur_waste_count = len(env.waste)
    cur_has_waste   = env.has_waste

    event = "none"
    if terminated:
        event = "finish"
        deposits += 1       # final deposit always precedes finish
        pickups  += 1
    elif prev_has_waste and not cur_has_waste:
        # has_waste flipped True→False → deposit happened
        event = "deposit"
        deposits += 1
    elif not prev_has_waste and cur_has_waste:
        # has_waste flipped False→True → pickup happened
        event = "collect"
        pickups += 1

    prev_has_waste   = cur_has_waste
    prev_waste_count = cur_waste_count

    return jsonify(get_state(event=event, reward_this_step=reward,
                             terminated=terminated, truncated=truncated))

@app.route("/status", methods=["GET"])
def status():
    return jsonify({"status": "ok", "model": "RecurrentPPO LSTM"})

if __name__ == "__main__":
    print("[INFO] Ocean Cleanup RL Server running at http://localhost:5050")
    print("[INFO] Open ocean_cleanup_ui.html in your browser to play!")
    app.run(host="0.0.0.0", port=5050, debug=False)
