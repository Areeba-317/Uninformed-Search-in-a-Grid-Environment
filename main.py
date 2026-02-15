import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.animation import FuncAnimation
from collections import deque
import random
import time
import heapq

# ---------------------
# Maze setup
# ---------------------
maze_arr = [
    [0,0,0,0,0,0,0,0,0,0,0],
    [0,2,0,0,0,0,0,0,0,0,0],
    [0,0,0,0,0,0,-1,0,0,0,0],
    [0,0,0,0,0,0,-1,0,0,0,0],
    [0,0,0,0,0,0,-1,0,0,0,0],
    [0,0,0,0,0,0,-1,0,0,0,0],
    [0,0,0,0,0,0,-1,0,0,0,0],
    [0,0,0,-1,0,0,-1,0,0,0,0],
    [0,0,0,-1,0,0,-1,0,0,3,0],
    [0,0,0,0,0,0,0,0,0,0,0]
]

maze = np.array(maze_arr)
rows, cols = maze.shape

# ---------------------
# Utility functions
# ---------------------
def find_value(maze, value):
    pos = np.argwhere(maze == value)
    return tuple(pos[0])

start = find_value(maze, 2)
end = find_value(maze, 3)

def get_neighbors(r, c):
    return [
        (r-1, c),     # Up
        (r-1, c+1),   # Top-Right
        (r, c+1),     # Right
        (r+1, c+1),   # Bottom-Right
        (r+1, c),     # Down
        (r+1, c-1),   # Bottom-Left
        (r, c-1),     # Left
        (r-1, c-1),   # Top-Left
    ]

# ---------------------
# BFS generator
# ---------------------
def bfs_generator(maze, start, end, dynamic_prob=0.02):
    queue = deque([start])
    visited = set([start])
    parent = {start: None}

    while queue:
        node = queue.popleft()
        r, c = node

        # Random dynamic obstacle spawning
        if random.random() < dynamic_prob:
            empty_cells = list(zip(*np.where(maze == 0)))
            if empty_cells:
                dr, dc = random.choice(empty_cells)
                maze[dr, dc] = -1

                # Check if path blocked, simple heuristic: restart search if blocked
                if (dr, dc) in queue:
                    queue = deque([node])
                    visited = set([node])
                    parent = {node: None}

        yield node, queue, visited, None  # yield for animation

        if node == end:
            # reconstruct path
            path = []
            while node is not None:
                path.append(node)
                node = parent[node]
            path.reverse()
            yield None, None, visited, path
            return

        # Clockwise + diagonal order
        neighbors = [
            (r-1, c),     # Up
            (r, c+1),     # Right
            (r+1, c),     # Down
            (r+1, c+1),   # Bottom-Right
            (r, c-1),     # Left
            (r-1, c-1),   # Top-Left
        ]

        for nr, nc in neighbors:
            if 0 <= nr < rows and 0 <= nc < cols:
                if maze[nr, nc] != -1 and (nr, nc) not in visited:
                    queue.append((nr, nc))
                    visited.add((nr, nc))
                    parent[(nr, nc)] = node
                    yield None, queue, visited, None  # show frontier

#dfs 
def dfs_generator(maze, start, end, dynamic_prob=0.02):
    stack = [start]
    visited = set([start])
    parent = {start: None}

    while stack:
        node = stack.pop()
        r, c = node

        yield node, stack, visited, None

        if node == end:
            path = []
            while node:
                path.append(node)
                node = parent[node]
            path.reverse()
            yield None, None, visited, path
            return

        for nr, nc in reversed(get_neighbors(r, c)):
            if 0 <= nr < rows and 0 <= nc < cols:
                if maze[nr, nc] != -1 and (nr, nc) not in visited:
                    stack.append((nr, nc))
                    visited.add((nr, nc))
                    parent[(nr, nc)] = node

#ucs
def move_cost(a, b):
    if a[0] != b[0] and a[1] != b[1]:
        return 1.4  # diagonal
    return 1

def ucs_generator(maze, start, end, dynamic_prob=0.02):
    pq = [(0, start)]
    visited = set()
    parent = {start: None}
    cost_so_far = {start: 0}

    while pq:
        cost, node = heapq.heappop(pq)

        if node in visited:
            continue

        visited.add(node)
        r, c = node

        yield node, [n for _, n in pq], visited, None

        if node == end:
            path = []
            while node:
                path.append(node)
                node = parent[node]
            path.reverse()
            yield None, None, visited, path
            return

        for nr, nc in get_neighbors(r, c):
            if 0 <= nr < rows and 0 <= nc < cols:
                if maze[nr, nc] != -1:
                    new_cost = cost + move_cost(node, (nr, nc))

                    if (nr, nc) not in cost_so_far or new_cost < cost_so_far[(nr, nc)]:
                        cost_so_far[(nr, nc)] = new_cost
                        heapq.heappush(pq, (new_cost, (nr, nc)))
                        parent[(nr, nc)] = node


#dls
def dls_generator(maze, start, end, limit=10):
    stack = [(start, 0)]
    parent = {start: None}
    visited = set()

    while stack:
        node, depth = stack.pop()

        if depth > limit:
            continue

        visited.add(node)
        yield node, [n for n, _ in stack], visited, None

        if node == end:
            path = []
            while node:
                path.append(node)
                node = parent[node]
            path.reverse()
            yield None, None, visited, path
            return

        r, c = node
        for nr, nc in reversed(get_neighbors(r, c)):
            if 0 <= nr < rows and 0 <= nc < cols:
                if maze[nr, nc] != -1 and (nr, nc) not in visited:
                    stack.append(((nr, nc), depth + 1))
                    parent[(nr, nc)] = node

#ids
def iddfs_generator(maze, start, end, max_depth=20):
    for depth in range(max_depth):
        yield from dls_generator(maze, start, end, depth)

def bidirectional_generator(maze, start, end):
    q_start = deque([start])
    q_end = deque([end])

    visited_start = {start: None}
    visited_end = {end: None}

    while q_start and q_end:
        # expand from start
        node = q_start.popleft()
        for neighbor in get_neighbors(*node):
            if 0 <= neighbor[0] < rows and 0 <= neighbor[1] < cols:
                if maze[neighbor] != -1 and neighbor not in visited_start:
                    visited_start[neighbor] = node
                    q_start.append(neighbor)

                    if neighbor in visited_end:
                        # path found
                        path = []
                        n = neighbor
                        while n:
                            path.append(n)
                            n = visited_start[n]
                        path.reverse()

                        n = visited_end[neighbor]
                        while n:
                            path.append(n)
                            n = visited_end[n]

                        yield None, None, set(visited_start)|set(visited_end), path
                        return

        yield node, list(q_start), set(visited_start)|set(visited_end), None


algorithm = "DFS"  

if algorithm == "BFS":
    gen = bfs_generator(maze, start, end)
elif algorithm == "DFS":
    gen = dfs_generator(maze, start, end)
elif algorithm == "UCS":
    gen = ucs_generator(maze, start, end)
elif algorithm == "DLS":
    gen = dls_generator(maze, start, end, limit=10)
elif algorithm == "IDDFS":
    gen = iddfs_generator(maze, start, end)
elif algorithm == "BIDIRECTIONAL":
    gen = bidirectional_generator(maze, start, end)



# ---------------------
# Visualization setup
# ---------------------
cmap = ListedColormap(['purple', 'white', 'green', 'blue', 'yellow', 'red'])
# 0=empty, -1=wall, 2=start, 3=end, 4=explored, 5=frontier, 6=path

fig, ax = plt.subplots()
img = ax.imshow(maze, cmap=cmap, vmin=-1, vmax=6)

def update(data):
    node, queue, visited, path = data
    display = np.copy(maze)

    if queue:
        for qnode in queue:
            display[qnode] = 5  # frontier

    if visited:
        for v in visited:
            display[v] = 4  # explored

    if node:
        display[node] = 4

    if path:
        for p in path:
            display[p] = 6

    display[start] = 2
    display[end] = 3

    img.set_data(display)
    return [img]

# ---------------------
# Run animation
# ---------------------
ani = FuncAnimation(fig, update, frames=gen, interval=200, repeat=False)
plt.show()
