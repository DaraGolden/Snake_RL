# README: Snake AI

This project contains a simple implementation of the classic game Snake, along with a Q-learning agent to train an AI to play the game autonomously.

### Project Files

* **`Snake.py`**: This file defines the `SnakeGame` class, which handles the game's core logic. It manages the snake's movement, growth, collisions, and fruit placement. It also includes a rendering function to visualize the game board using `matplotlib`.
* **`Q_Learning.py`**: This is the heart of the AI. It uses a tabular Q-learning algorithm to train an agent to play the game. The agent learns the optimal policy by associating different game states with the best actions to take. The script can train a new agent, evaluate a trained one, and save the Q-table and training progress plots.
* **`Play.py`**: This script provides an interactive way to play the Snake game manually using keyboard controls. It's built on the `SnakeGame` class and uses `matplotlib` for a live, animated display.

### Getting Started

To run the AI training or play the game manually, you need to have `numpy` and `matplotlib` installed. You can run `Q_Learning.py` to train the AI or `Play.py` to play the game yourself. The Q-learning script will save the trained model and a progress plot to the `Q_Learning_snake_results` directory.