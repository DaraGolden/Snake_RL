import numpy as np
import random
import pickle
from collections import defaultdict
from Snake import SnakeGame
import matplotlib.pyplot as plt
import os

# -----------------------------
# State representation with danger awareness
# -----------------------------
def get_compact_state(game):
    head_r, head_c = game.snake[0]
    fruit_r, fruit_c = game.fruit
    
    # Relative fruit position
    dr = int(np.sign(fruit_r - head_r))
    dc = int(np.sign(fruit_c - head_c))
    
    # Encode direction
    dir_map = {(-1,0):0, (1,0):1, (0,-1):2, (0,1):3}
    direction_id = dir_map[tuple(game.direction)]
    
    # Direction vectors
    dir_vecs = [(-1,0), (1,0), (0,-1), (0,1)]
    dvec = dir_vecs[direction_id]
    
    # Rotate to get left and right
    left = (-dvec[1], dvec[0])
    right = (dvec[1], -dvec[0])
    
    # Danger checks (body collision if moving there)
    ahead = ((head_r + dvec[0]) % game.size, (head_c + dvec[1]) % game.size)
    left_pos = ((head_r + left[0]) % game.size, (head_c + left[1]) % game.size)
    right_pos = ((head_r + right[0]) % game.size, (head_c + right[1]) % game.size)

    danger_ahead = int(ahead in game.snake)
    danger_left = int(left_pos in game.snake)
    danger_right = int(right_pos in game.snake)

    return (dr, dc, direction_id, danger_ahead, danger_left, danger_right)


def train_snake_qlearning(episodes=1000, alpha=0.1, gamma=0.9,
                          epsilon=0.1, step_penalty=-0.01,
                          render_every=0, print_every=100,
                          save_path="results",   # now a folder
                          load_existing=True,
                          game_size=10):
    """
    Train snake using tabular Q-learning with danger-aware compact state.
    Q-table and plots are saved inside `save_path` folder.
    """
    # Ensure the folder exists
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    # --- 1. Load existing Q-table if available ---
    q_table_file = os.path.join(save_path, "q_table.pkl")
    if load_existing and os.path.exists(q_table_file):
        print(f"Loading Q-table from {q_table_file}...")
        with open(q_table_file, "rb") as f:
            loaded = pickle.load(f)
        Q = defaultdict(lambda: np.zeros(4), loaded)
    else:
        Q = defaultdict(lambda: np.zeros(4))

    all_scores = []
    actions = [(-1,0),(1,0),(0,-1),(0,1)]

    for ep in range(1, episodes+1):
        game = SnakeGame(size=game_size)
        state = get_compact_state(game)
        total_reward = 0

        if render_every and ep % render_every == 0:
            fig, ax = plt.subplots()

        while not game.done:
            if random.random() < epsilon:
                action = random.choice(actions)
            else:
                best_a = np.argmax(Q[state])
                action = actions[best_a]

            _, reward, done, _ = game.step(action)

            if done:
                reward = -1
            elif reward == 0:
                reward += step_penalty

            total_reward += reward
            next_state = get_compact_state(game)

            action_idx = actions.index(action)
            best_next = np.max(Q[next_state])
            Q[state][action_idx] += alpha * (reward + gamma * best_next - Q[state][action_idx])

            state = next_state

            if render_every and ep % render_every == 0:
                ax.clear()
                game.render(ax)
                plt.pause(0.1)

        if render_every and ep % render_every == 0:
            plt.close(fig)

        all_scores.append(game.score)

        if ep % print_every == 0:
            avg_score = np.mean(all_scores[-print_every:])
            print(f"Episode {ep}/{episodes}, avg score (last {print_every}): {avg_score:.2f}, high score: {max(all_scores[-print_every:])}")

    # --- Save Q-table ---
    with open(q_table_file, "wb") as f:
        pickle.dump(dict(Q), f)
    print(f"Q-table saved to {q_table_file}")

    # --- Save score plot ---
    max_score = game_size * game_size
    plt.figure(figsize=(8,5))
    plt.plot(range(1, len(all_scores)+1), all_scores, label="Score per Episode")
    plt.ylim(0, max_score)
    plt.xlabel("Episodes")
    plt.ylabel("Score")
    plt.title("Snake Q-learning Training Progress")
    plt.legend()
    plt.grid(True)

    plot_file = os.path.join(save_path, "training_progress.png" if epsilon > 0 else "evaluation_progress.png")
    plt.savefig(plot_file)
    plt.close()
    print(f"Score plot saved to {plot_file}")

    return Q, all_scores



if __name__ == "__main__":
    # Specify the folder for all outputs
    output_folder = "Q_Learning_snake_results"

    # --- Training with exploration ---
    Q, scores = train_snake_qlearning(
        episodes=1000,        # total episodes
        alpha=0.2,            # learning rate
        gamma=0.6,            # discount factor
        epsilon=0.1,          # exploration rate
        step_penalty=-0.01,   # small penalty per step
        render_every=0,       # adjust if you want live render
        print_every=100,      
        save_path=output_folder,
        load_existing=True,
        game_size=7
    )
    print("Training complete. Final high score:", max(scores))

    # --- Evaluation without exploration ---
    Q_eval, scores_eval = train_snake_qlearning(
        episodes=1000,        # total episodes
        alpha=0,              # no learning during evaluation
        gamma=0.6,
        epsilon=0,            # fully greedy
        step_penalty=-0.01,
        render_every=1000,    # render occasionally
        print_every=100,
        save_path=output_folder,
        load_existing=True,   # load the trained Q-table
        game_size=7
    )
    print("Evaluation complete. Final high score:", max(scores_eval))


