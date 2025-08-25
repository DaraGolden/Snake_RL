from Snake import SnakeGame
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
import matplotlib.animation as animation
import random
import time

# ------------------------------------------------------------
# Interactive loop with animation
# ------------------------------------------------------------
game = SnakeGame(size=10)
fig, ax = plt.subplots()

direction_map = {
    "up": (-1, 0),
    "down": (1, 0),
    "left": (0, -1),
    "right": (0, 1)
}

quit_game = False
restart_flag = False

def on_key(event):
    global quit_game, restart_flag
    if event.key in direction_map:
        game.step(direction_map[event.key])  # RL step
    elif event.key == " ":  # restart
        restart_flag = True
    elif event.key.lower() == "q":  # quit
        quit_game = True

def update(_frame):
    global restart_flag, quit_game
    if quit_game:
        ax.clear()
        ax.text(0.5, 0.5, f"High Score: {game.high_score}",
                ha="center", va="center", fontsize=16, transform=ax.transAxes)
        plt.draw()
        plt.pause(3)
        plt.close(fig)
        ani.event_source.stop()
        return

    if restart_flag:
        game.reset()
        restart_flag = False

    if not game.done:
        game.step()  # continue in current direction

    game.render(ax)

fig.canvas.mpl_connect("key_press_event", on_key)
ani = animation.FuncAnimation(fig, update, interval=300)
plt.show()