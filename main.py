import pandas as pd
import pygame as pg
import random
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque

pg.init()

# Create a dataframe to hold the episode results
results = pd.DataFrame(columns=['Episode', 'Score', 'Highscore', 'Highest Tile'])

highest_tile = 2

# Load Highscore
try:
    with open("hiscore.txt", "r") as hiscore_f:
        hiscore = int(hiscore_f.read().strip())
except FileNotFoundError:
    hiscore = 0

# Initialize Game Board
game_board_init = {'col1': [0, 0, 0, 0], 'col2': [0, 0, 0, 0], 'col3': [0, 0, 0, 0], 'col4': [0, 0, 0, 0]}
gameboard = pd.DataFrame(data=game_board_init)

# Pygame Setup
bg_color = (230, 224, 193)
screen = pg.display.set_mode((450, 600))
pg.display.set_caption('2048: The Knockoff with DQN')
screen.fill(bg_color)
pg.display.flip()
squarecol = (235, 207, 188)
num_col = {
    0: squarecol,
    2: (232, 183, 162),
    4: (229, 157, 142),
    8: (225, 131, 129),
    16: (217, 103, 124),
    32: (205, 74, 124),
    64: (188, 44, 130),
    128: (163, 10, 140),
    256: (151, 8, 144),
    512: (138, 11, 148),
    1024: (123, 15, 152),
    2048: (106, 20, 155),
    4096: (86, 25, 158),
    8192: (61, 29, 161)
}
edgcol = (186, 152, 128)
font = pg.font.Font(None, 36)


# Define DQN
class DQN(nn.Module):
    def __init__(self):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(16, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 4)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x


# Initialize DQN components
model = DQN()
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.MSELoss()

memory = deque(maxlen=2000)
gamma = 0.99
epsilon = 1.0
epsilon_min = 0.01
epsilon_decay = 0.995
batch_size = 32


def remember(state, action, reward, next_state, done):
    memory.append((state, action, reward, next_state, done))


def act(state):
    global epsilon
    if random.random() <= epsilon:
        return random.randrange(4)
    state = torch.FloatTensor(state).unsqueeze(0)
    with torch.no_grad():
        act_values = model(state)
    return torch.argmax(act_values[0]).item()


def replay():
    global epsilon
    if len(memory) < batch_size:
        return
    minibatch = random.sample(memory, batch_size)
    for state, action, reward, next_state, done in minibatch:
        state_tensor = torch.FloatTensor(state)
        next_state_tensor = torch.FloatTensor(next_state)
        target = reward
        if not done:
            with torch.no_grad():
                target += gamma * torch.max(model(next_state_tensor)).item()
        target_f = model(state_tensor).clone()
        target_f[action] = target
        output = model(state_tensor)
        loss = criterion(output, target_f)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    if epsilon > epsilon_min:
        epsilon *= epsilon_decay


def get_state():
    return gameboard.values.flatten()


def drawrect(row, col):
    rect = pg.Rect(75 + col * 75, 200 + row * 75, 70, 70)
    number = gameboard.iloc[row, col]
    color = num_col.get(number, squarecol)
    pg.draw.rect(screen, color, rect)
    pg.draw.rect(screen, edgcol, rect, width=5)
    if number != 0:
        text_surface = font.render(str(number), True, (0, 0, 0))
        text_rect = text_surface.get_rect()
        text_rect.center = rect.center
        screen.blit(text_surface, text_rect)


# Define move function
score = 0


def move(x, y):
    global score
    global highest_tile
    moved = False

    # Determine the range and step for the iteration based on the direction
    start_i, end_i, step_i = (0, 4, 1) if x > 0 else (3, -1, -1)
    start_j, end_j, step_j = (0, 4, 1) if y > 0 else (3, -1, -1)

    # Shift values in the desired direction
    for i in range(start_i, end_i, step_i):
        for j in range(start_j, end_j, step_j):
            if gameboard.iloc[i, j] != 0:
                new_i, new_j = i, j
                while 0 <= new_i + x < 4 and 0 <= new_j + y < 4 and gameboard.iloc[new_i + x, new_j + y] == 0:
                    new_i += x
                    new_j += y
                if (new_i, new_j) != (i, j):
                    gameboard.iat[new_i, new_j] = gameboard.iat[i, j]
                    gameboard.iat[i, j] = 0
                    moved = True

    # Merge adjacent identical values
    for i in range(start_i, end_i, step_i):
        for j in range(start_j, end_j, step_j):
            if gameboard.iloc[i, j] != 0:
                if 0 <= i + x < 4 and 0 <= j + y < 4 and gameboard.iloc[i + x, j + y] == gameboard.iloc[i, j]:
                    gameboard.iat[i + x, j + y] *= 2
                    score += gameboard.iat[i + x, j + y]
                    gameboard.iat[i, j] = 0
                    highest_tile = max(highest_tile, gameboard.iloc[i + x, j + y])
                    moved = True

    return moved


# Initialize the game board with two tiles
for _ in range(2):
    while True:
        rndrow = random.randint(0, 3)
        rndcol = random.randint(0, 3)
        if gameboard.iloc[rndrow, rndcol] == 0:
            gameboard.iat[rndrow, rndcol] = 2
            break

done = False
episode = 0

while not done:
    # Get current state
    state = get_state()

    # AI selects action
    action = act(state)

    # Map action to movement
    if action == 0:
        moved = move(-1, 0)  # Up
    elif action == 1:
        moved = move(1, 0)  # Down
    elif action == 2:
        moved = move(0, -1)  # Left
    elif action == 3:
        moved = move(0, 1)  # Right

    # Get new state
    new_state = get_state()

    # Define reward
    reward = score
    # Subtract reward for every tile that is full
    reward -= 0.5 * (gameboard != 0).sum().sum()

    if not moved:
        reward = -10

    # Check for game over
    done = not (gameboard == 0).any().any()

    # Store experience
    remember(state, action, reward, new_state, done)

    # Add a new tile if the move was successful
    if moved:
        while True:
            rndrow = random.randint(0, 3)
            rndcol = random.randint(0, 3)
            if gameboard.iloc[rndrow, rndcol] == 0:
                gameboard.iat[rndrow, rndcol] = 2
                break

    # Train the DQN
    replay()

    # Render the game
    screen.fill(bg_color)

    # Draw Highscore and Score
    pg.draw.rect(screen, squarecol, (75, 75, 125, 50))
    pg.draw.rect(screen, edgcol, (75, 75, 125, 50), width=5)
    text_surface = font.render(str(hiscore), True, (0, 0, 0))
    text_rect = text_surface.get_rect(center=(75 + 125 // 2, 75 + 50 // 2))
    screen.blit(text_surface, text_rect)
    text_surface = font.render("Highscore", True, (0, 0, 0))
    text_rect = text_surface.get_rect(center=(75 + 125 // 2, 50))
    screen.blit(text_surface, text_rect)

    pg.draw.rect(screen, squarecol, (250, 75, 125, 50))
    pg.draw.rect(screen, edgcol, (250, 75, 125, 50), width=5)
    text_surface = font.render(str(score), True, (0, 0, 0))
    text_rect = text_surface.get_rect(center=(250 + 125 // 2, 75 + 50 // 2))
    screen.blit(text_surface, text_rect)
    text_surface = font.render("Score", True, (0, 0, 0))
    text_rect = text_surface.get_rect(center=(250 + 125 // 2, 50))
    screen.blit(text_surface, text_rect)

    for i in range(4):
        for j in range(4):
            drawrect(i, j)

    pg.display.flip()

    if done:
        episode += 1
        print(f"Episode: {episode}, Score: {score}, Hiscore: {hiscore}, Highest tile: {highest_tile}")
        results.loc[len(results)] = [episode, score, hiscore, highest_tile]
        if score > hiscore:
            with open('hiscore.txt', 'w') as file:
                file.write(str(score))
            hiscore = score

        #  Save to csv file
        results.to_csv('results.csv', index=False)

        # Every 50 episodes, save the model
        if episode % 50 == 0:
            torch.save(model.state_dict(), 'dqn_model_episode_' + str(episode) + '.pth')

        # Reset the game for the next episode
        score = 0
        gameboard = pd.DataFrame(data=game_board_init)
        highest_tile = 2
        for _ in range(2):
            while True:
                rndrow = random.randint(0, 3)
                rndcol = random.randint(0, 3)
                if gameboard.iloc[rndrow, rndcol] == 0:
                    gameboard.iat[rndrow, rndcol] = 2
                    break
        done = False

    # Handle quit events to allow exiting the game
    for event in pg.event.get():
        if event.type == pg.QUIT:
            done = True
            break


pg.quit()
