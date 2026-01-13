# MachineLearning2048

A 2048 game implementation with Deep Q-Network (DQN) reinforcement learning AI that learns to play the game autonomously.

## Description

This project combines the classic 2048 puzzle game with deep reinforcement learning using PyTorch. The AI agent learns to play 2048 through experience, gradually improving its strategy over thousands of episodes. The game features a graphical interface built with Pygame that visualizes both the game state and the AI's learning progress in real-time.

## Features

- Full 2048 game implementation with Pygame visualization
- Deep Q-Network (DQN) reinforcement learning agent
- Experience replay memory for training stability
- Epsilon-greedy exploration strategy with decay
- Automatic model checkpointing every 50 episodes
- Score tracking and results logging
- Persistent high score storage

## Prerequisites

### Dependencies
- Python 3.7 or higher
- PyTorch
- Pygame
- Pandas
- NumPy

## Installation

1. Clone the repository
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the main script to start training the DQN agent:

```bash
python main.py
```

The program will:
- Display a Pygame window showing the game board
- Train the AI agent continuously through episodes
- Save model checkpoints every 50 episodes as `dqn_model_episode_X.pth`
- Log results to `results.csv`
- Update and save the high score to `hiscore.txt`

To stop training, close the Pygame window.

## How It Works

### DQN Architecture
- Input layer: 16 nodes (4x4 game board flattened)
- Hidden layer 1: 256 nodes with ReLU activation
- Hidden layer 2: 128 nodes with ReLU activation
- Output layer: 4 nodes (up, down, left, right actions)

### Training Details
- **Learning rate**: 0.001
- **Discount factor (gamma)**: 0.99
- **Replay memory size**: 2000 experiences
- **Batch size**: 32
- **Initial epsilon**: 1.0 (100% exploration)
- **Minimum epsilon**: 0.01 (1% exploration)
- **Epsilon decay**: 0.995 per episode

### Reward Structure
- Positive reward: Score gained from merging tiles
- Negative reward: -0.5 for each occupied tile (encourages keeping the board clear)
- Penalty: -10 for invalid moves

## Results

The `results.xlsx` file contains training data with the following metrics per episode:
- Episode number
- Final score achieved
- Current high score
- Highest tile reached

## Project Structure

```
MachineLearning2048/
├── main.py              # Main game and DQN implementation
├── results.xlsx         # Training results and statistics
├── requirements.txt     # Python dependencies
├── hiscore.txt         # Persistent high score (created on first run)
└── README.md           # This file
```

## Model Checkpoints

The training process automatically saves model checkpoints every 50 episodes. These `.pth` files contain the learned neural network weights and can be loaded to:
- Resume training from a checkpoint
- Evaluate a trained model's performance
- Compare different training stages

To load a saved model:
```python
model.load_state_dict(torch.load('dqn_model_episode_X.pth'))
```

## Customization

You can modify training parameters in `main.py`:
- Network architecture (hidden layer sizes)
- Learning rate, gamma, epsilon parameters
- Reward structure
- Replay memory size
- Model checkpoint frequency

## License

[Add your license information here]

## Author

[Add your information here]
