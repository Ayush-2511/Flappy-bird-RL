# Flappy Bird Reinforcement Learning

A Deep Q-Network (DQN) agent that learns to play
[Flappy Bird Gymnasium](https://github.com/markub3327/flappy-bird-gymnasium)
through interaction with the environment.

The project uses PyTorch for the neural network and replay buffer, and
Gymnasium as the reinforcement-learning interface. It currently trains with
the environment's non-LIDAR observation data and a two-action output:
`0` for no flap and `1` for flap.

## Features

- PyTorch DQN with separate online and target networks
- Epsilon-greedy exploration with configurable decay
- Experience replay using a deque-based replay buffer
- Periodic target-network updates
- Model checkpoint saving during training
- Human-rendered evaluation mode

## Project Structure

| File | Description |
| --- | --- |
| `train.py` | Creates the Flappy Bird environment, trains the agent, and periodically saves `flappy_dqn.pth`. |
| `test.py` | Loads `flappy_dqn.pth` and demonstrates the trained policy with human rendering. |
| `agent.py` | Implements action selection, experience collection support, DQN updates, epsilon decay, and target-network synchronization. |
| `model.py` | Defines the 12-input, two-hidden-layer DQN with a 2-output action head. |
| `replay_buffer.py` | Stores transitions and provides random batches for training. |
| `flappy_dqn.pth` | Saved PyTorch weights for the Flappy Bird agent, when present. |
| `cartpole_dqn.pth` | Existing saved weights included in the repository; it is not used by the Flappy Bird scripts. |

## Requirements

- Python 3.12 is recommended
- PyTorch
- Gymnasium
- `flappy-bird-gymnasium`
- NumPy

A CUDA-enabled PyTorch installation is optional. The agent automatically uses
CUDA when `torch.cuda.is_available()` returns `True`; otherwise, it uses the CPU.

## Setup

Clone the repository and create a virtual environment:

```powershell
git clone https://github.com/Ayush-2511/Flappy-bird-RL.git
cd Flappy-bird-RL
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the required packages:

```powershell
python -m pip install --upgrade pip
python -m pip install torch gymnasium flappy-bird-gymnasium numpy
```

If CUDA support is needed, install the PyTorch build that matches your NVIDIA
driver and CUDA toolkit from the
[official PyTorch installation page](https://pytorch.org/get-started/locally/).

## Training

Start training from the repository root:

```powershell
python train.py
```

The training loop uses:

- **Environment:** `FlappyBird-v0`
- **LIDAR:** disabled (`use_lidar=False`)
- **Replay capacity:** 500,000 transitions
- **Batch size:** 256
- **Initial epsilon:** 1.0
- **Minimum epsilon:** 0.01
- **Epsilon decay:** 0.998 per episode
- **Discount factor:** 0.995
- **Learning rate:** 0.005
- **Target-network update:** every 10 episodes
- **Checkpoint interval:** every 100 episodes

Weights are saved to `flappy_dqn.pth` every 100 episodes. Training continues
until epsilon reaches its minimum or the episode loop is otherwise stopped.

## Testing a Trained Agent

Run the visual evaluation script:

```powershell
python test.py
```

This script loads `flappy_dqn.pth`, disables exploration, and runs the policy
for 20 episodes with Pygame rendering. It prints the accumulated reward for
each episode and closes the environment automatically at the end.

For a clean first run, make sure a checkpoint exists in the repository root.
Training produces this file under the names and intervals configured in
`train.py`.

## How It Works

1. The environment provides a 12-value state when LIDAR is disabled.
2. The DQN converts the state into estimated Q-values for `flap` and `no flap`.
3. An epsilon-greedy policy sometimes chooses a random action during training.
4. Each transition is stored in the replay buffer.
5. Random replay batches update the online network by minimizing MSE between
   predicted Q-values and target values from the target network.
6. The target network is synchronized with the online network periodically.
7. The greedy policy can then be evaluated without random exploration.

## Notes

- Training results and learning stability depend on the environment, random
  seed, PyTorch version, and available hardware.
- The repository's virtual environment (`.venv`) and common generated assets
  are excluded by `.gitignore`.
- Model checkpoint files are excluded by `.gitignore`, although existing local
  checkpoint files may already be present in the working tree.
