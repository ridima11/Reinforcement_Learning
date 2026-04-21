# Ocean Cleanup RL 🌊🚁

This project features Reinforcement Learning agents trained to autonomously navigate a simulated ocean environment to collect and deposit waste.

It features two distinct architectures:
1. **Single-Drone System** (10x10 Grid, Single RecurrentPPO Agent)
2. **Multi-Drone Swarm System** (15x15 Grid, 3-Drone Swarm using IPPO and PettingZoo)

Both projects come with completely custom, highly-polished HTML5 visual interfaces that run via local Flask servers.

## Installation

First, clone the repository and navigate to the project directory.

Install the required Python packages:
```bash
pip install -r requirements.txt
```

---

## 1. Single-Drone Version
A single drone clearing 3 random pieces of waste on a 10x10 grid.

**To run the visualization:**
1. Start the Flask server:
```bash
python server.py
```
2. Open your web browser and go to: [http://localhost:5050](http://localhost:5050)

**To train the model yourself:**
You can upload the `RL_MINIPROJ_SINGLE_DRONE.ipynb` notebook to Google Colab to retrain the `ocean_cleanup_model.zip` file.

---

## 2. Multi-Drone Swarm Version
A coordinated team of 3 drones using a shared policy to clean up clustered waste on a 15x15 grid.

**To run the visualization:**
1. Start the multi-agent Flask server:
```bash
python multi_drone_server.py
```
2. Open your web browser and go to: [http://localhost:5055](http://localhost:5055)

**To train the model yourself:**
You can upload the `RL_MULTIAGENT_DRONE.ipynb` notebook to Google Colab to retrain the `multi_drone_model.zip` file.

---

## Tech Stack
- **Algorithms:** PPO, RecurrentPPO (sb3-contrib)
- **Environments:** Gymnasium, PettingZoo, SuperSuit
- **Backend:** Python, Flask
- **Frontend:** Vanilla HTML, CSS, JavaScript (Canvas API)
