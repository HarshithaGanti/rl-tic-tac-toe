import random
import pickle
import numpy as np

from src.environment import TicTacToeEnv


GAMES = 1000


with open("models/q_table.pkl", "rb") as f:
    q_table = pickle.load(f)


env = TicTacToeEnv()

wins = 0
losses = 0
draws = 0


def choose_best_action(state, valid_actions):

    if state not in q_table:
        return random.choice(valid_actions)

    q_values = q_table[state]

    masked_q_values = np.full(9, -np.inf)

    for action in valid_actions:
        masked_q_values[action] = q_values[action]

    return np.argmax(masked_q_values)


for _ in range(GAMES):

    state = env.reset()

    done = False

    while not done:

        valid_actions = env.available_actions()

        action = choose_best_action(
            state,
            valid_actions
        )

        next_state, reward, done = env.step(action, 1)

        if done:

            if reward == 1:
                wins += 1

            elif reward == 0.5:
                draws += 1

            break

        opponent_action = random.choice(
            env.available_actions()
        )

        next_state, opponent_reward, done = env.step(
            opponent_action,
            -1
        )

        if done:

            if opponent_reward == 1:
                losses += 1

            elif opponent_reward == 0.5:
                draws += 1

        state = next_state


print(f"Wins: {wins}")
print(f"Losses: {losses}")
print(f"Draws: {draws}")

print(f"Win Rate: {wins / GAMES:.2f}")