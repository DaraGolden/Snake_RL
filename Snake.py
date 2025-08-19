import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
import matplotlib.animation as animation
import random

# ------------------------------------------------------------
# Board init: returns ONLY the board (as you requested)
# 0 = empty, 1 = snake body, 2 = snake head, 3 = fruit
# ------------------------------------------------------------
def initialise_board(size=15):
    board = np.zeros((size, size), dtype=int)

    # Place fruit
    fruit = (random.randrange(size), random.randrange(size))
    board[fruit] = 3

    # Place head at least 1 manhattan step from fruit
    while True:
        head = (random.randrange(size), random.randrange(size))
        if abs(head[0] - fruit[0]) + abs(head[1] - fruit[1]) > 1:
            break
    board[head] = 2

    # Place one body segment adjacent to head (not on fruit)
    neighbors = valid_neighbors(head, size)
    random.shuffle(neighbors)
    tail = None
    for n in neighbors:
        if board[n] == 0:  # empty only
            tail = n
            break
    # Fallback (shouldn't hit): if all neighbors blocked, just pick any empty cell
    if tail is None:
        empties = list(zip(*np.where(board == 0)))
        tail = random.choice(empties)
    board[tail] = 1

    return board

def valid_neighbors(pos, size):
    r, c = pos
    out = []
    if r > 0: out.append((r-1, c))
    if r < size-1: out.append((r+1, c))
    if c > 0: out.append((r, c-1))
    if c < size-1: out.append((r, c+1))
    return out

# ------------------------------------------------------------
# Reconstruct snake [head, ..., tail] from the board
# ------------------------------------------------------------
def reconstruct_snake(board):
    size = board.shape[0]
    heads = np.argwhere(board == 2)
    if len(heads) != 1:
        raise ValueError("Board must have exactly one snake head (value 2).")
    head = tuple(heads[0])
    snake = [head]
    visited = {head}

    # Walk the body by following adjacent 1's until no more
    current = head
    prev = None
    while True:
        nbrs = valid_neighbors(current, size)
        nxt = None
        for n in nbrs:
            if board[n] == 1 and n not in visited:
                nxt = n
                break
        if nxt is None:
            break
        snake.append(nxt)
        visited.add(nxt)
        prev, current = current, nxt

    return snake

# ------------------------------------------------------------
# Rendering
# ------------------------------------------------------------
def render_board(board, ax, score):
    cmap = colors.ListedColormap(['white', 'green', 'darkgreen', 'red'])
    bounds = [0, 1, 2, 3, 4]
    norm = colors.BoundaryNorm(bounds, cmap.N)
    ax.clear()
    ax.imshow(board, cmap=cmap, norm=norm)

    # grid
    ax.set_xticks(np.arange(-0.5, board.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, board.shape[0], 1), minor=True)
    ax.grid(which="minor", color="black", linestyle='-', linewidth=0.5)
    ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)

    ax.set_title(f"Snake — Score: {score}")

# ------------------------------------------------------------
# Input handling
# ------------------------------------------------------------
direction = (0, 1)  # default movement vector (down, up, left, right) as (dr, dc)

def on_key(event):
    global direction, snake
    key = event.key
    if key == "up" and direction != (1, 0):
        direction = (-1, 0)
    elif key == "down" and direction != (-1, 0):
        direction = (1, 0)
    elif key == "left" and direction != (0, 1):
        direction = (0, -1)
    elif key == "right" and direction != (0, -1):
        direction = (0, 1)

# ------------------------------------------------------------
# Step update
# ------------------------------------------------------------
def step(_frame):
    global board, snake, direction, score, ani, game_over

    if game_over:
        return

    size = board.shape[0]

    # Get current head and fruit position from board
    head = snake[0]
    fruit_pos_arr = np.argwhere(board == 3)
    fruit_pos = tuple(fruit_pos_arr[0]) if len(fruit_pos_arr) else None

    # Compute new head with wrap-around
    new_head = ((head[0] + direction[0]) % size, (head[1] + direction[1]) % size)

    # Collision with body? (allow moving into the current tail if not growing)
    body_no_tail = set(snake[:-1])  # moving into tail is OK unless we grow
    growing = (fruit_pos is not None and new_head == fruit_pos)
    if growing:
        # tail won't move — so full body is blocked
        if new_head in set(snake):
            game_over = True
            ani.event_source.stop()
            return
    else:
        if new_head in body_no_tail:
            game_over = True
            ani.event_source.stop()
            return

    # Move snake
    snake.insert(0, new_head)
    if not growing:
        snake.pop()  # remove tail if not eating

    # Rebuild board from snake + fruit
    board[:] = 0
    for segment in snake[1:]:
        board[segment] = 1
    board[snake[0]] = 2

    # Handle fruit eat / respawn
    if growing:
        score += 1
        # Place new fruit on a random empty cell
        empties = list(zip(*np.where(board == 0)))
        if empties:
            board[random.choice(empties)] = 3
        else:
            # Filled the board — you win!
            game_over = True
            ani.event_source.stop()
            return
    else:
        # Put fruit back if it exists and wasn't eaten
        if fruit_pos is not None:
            board[fruit_pos] = 3

    render_board(board, ax, score)

# ------------------------------------------------------------
# Run game
# ------------------------------------------------------------
if __name__ == "__main__":
    size = 15
    board = initialise_board(size)

    # Build snake from the returned board (no separate head var needed)
    snake = reconstruct_snake(board)

    print(snake)
    # Choose a sensible initial direction based on head->second segment, if any
    if len(snake) >= 2:
        dr = snake[0][0] - snake[1][0]
        dc = snake[0][1] - snake[1][1]
        # Normalize to -1/0/1
        print(dr,dc, type(dr), type(dc))
        dr = int(dr > 0) - int(dr < 0)
        dc = int(dc > 0) - int(dc < 0)
        if (dr, dc) != (0, 0):
            direction = (dr, dc)

    score = 0
    game_over = False

    fig, ax = plt.subplots()
    render_board(board, ax, score)
    fig.canvas.mpl_connect("key_press_event", on_key)

    ani = animation.FuncAnimation(fig, lambda f: step(f), interval=200)
    plt.show()
