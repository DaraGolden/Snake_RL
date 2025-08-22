import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
import matplotlib.animation as animation
import random

# ------------------------------------------------------------
# Snake Game environment class
# ------------------------------------------------------------
class SnakeGame:
    def __init__(self, size=15):
        self.size = size
        self.high_score = 0
        self.reset()

    def reset(self):
        self.board = np.zeros((self.size, self.size), dtype=int)

        # Place fruit
        self.fruit = (random.randrange(self.size), random.randrange(self.size))
        
        # Place head
        while True:
            head = (random.randrange(self.size), random.randrange(self.size))
            if abs(head[0] - self.fruit[0]) + abs(head[1] - self.fruit[1]) > 1:
                break

        # Place one body segment next to head
        neighbors = self._neighbors(head)
        random.shuffle(neighbors)
        for n in neighbors:
            if self.board[n] == 0:
                tail = n
                break
        else:  # fallback
            empties = list(zip(*np.where(self.board == 0)))
            tail = random.choice(empties)

        # Snake = [head, tail]
        self.snake = [head, tail]

        # Build board
        self.board[:] = 0
        self.board[self.fruit] = 3
        self.board[head] = 2
        self.board[tail] = 1

        # Initial direction (head → tail)
        dr = head[0] - tail[0]
        dc = head[1] - tail[1]
        dr = (dr > 0) - (dr < 0)
        dc = (dc > 0) - (dc < 0)
        self.direction = (dr, dc) if (dr, dc) != (0, 0) else (0, 1)

        self.score = 0
        self.done = False

        return self.board

    def step(self, action=None):
        """Perform one step of the game.
        action: (dr, dc) direction tuple or None to continue in current direction
        returns (board, reward, done, info)
        """
        if self.done:
            return self.board, 0, True, {}

        if action is not None:
            if not((self.direction[0] + action[0]) == 0 or (self.direction[1] + action[1]) == 0):
            # check if direction would turn the snake back on itself and if so do nothing.

                self.direction = action

        head = self.snake[0]
        new_head = ((head[0] + self.direction[0]) % self.size,
                    (head[1] + self.direction[1]) % self.size)
        

        reward = 0
        growing = (self.board[new_head] == 3)

        # collision
        if new_head in (self.snake if growing else self.snake[:-1]):
            self.done = True
            self.high_score = max(self.high_score, self.score)
            return self.board, -1, True, {}

        # move snake
        self.snake.insert(0, new_head)
        if not growing:
            tail = self.snake.pop()
            self.board[tail] = 0
        else:
            reward = 1
            self.score += 1

        # rebuild board
        self.board[:] = 0
        for segment in self.snake[1:]:
            self.board[segment] = 1
        self.board[self.snake[0]] = 2
        self.board[self.fruit] = 3

        # place fruit if eaten
        if growing:
            empties = list(zip(*np.where(self.board == 0)))
            if empties:
                self.fruit = random.choice(empties)
                self.board[self.fruit] = 3

        return self.board, reward, self.done, {}

    def render(self, ax):
        cmap = colors.ListedColormap(['white', 'green', 'darkgreen', 'red'])
        bounds = [0, 1, 2, 3, 4]
        norm = colors.BoundaryNorm(bounds, cmap.N)
        ax.clear()
        ax.imshow(self.board, cmap=cmap, norm=norm)

        # grid
        ax.set_xticks(np.arange(-0.5, self.board.shape[1], 1), minor=True)
        ax.set_yticks(np.arange(-0.5, self.board.shape[0], 1), minor=True)
        ax.grid(which="minor", color="black", linestyle='-', linewidth=0.5)
        ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)

        ax.set_title(f"Score: {self.score}", loc="right")

    def _neighbors(self, pos):
        r, c = pos
        out = []
        if r > 0: out.append((r-1, c))
        if r < self.size-1: out.append((r+1, c))
        if c > 0: out.append((r, c-1))
        if c < self.size-1: out.append((r, c+1))
        return out



