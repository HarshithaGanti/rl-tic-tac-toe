import random
import pickle

from src.environment import TicTacToeEnv
from src.agent import QLearningAgent
from src.utils import save_plot


EPISODES = 50000


def random_opponent(env):
    return random.choice(env.available_actions())


env = TicTacToeEnv()
agent = QLearningAgent()

reward_history = []
win_history = []
epsilon_history = []

wins = 0


for episode in range(EPISODES):

    state = env.reset()

    done = False

    total_reward = 0

    while not done:

        valid_actions = env.available_actions()

        action = agent.choose_action(
            state,
            valid_actions
        )

        next_state, reward, done = env.step(action, 1)

        # Agent wins or draw
        if done:

            agent.update_q_table(
                state,
                action,
                reward,
                next_state,
                done
            )

            total_reward += reward

            if reward == 1:
                wins += 1

            break

        # Opponent move
        opponent_action = random_opponent(env)

        next_state, opponent_reward, done = env.step(
            opponent_action,
            -1
        )

        if done:

            if opponent_reward == 1:
                reward = -1

            elif opponent_reward == 0.5:
                reward = 0.5

        # Update Q-table
        agent.update_q_table(
            state,
            action,
            reward,
            next_state,
            done
        )

        state = next_state

        total_reward += reward

    agent.decay_epsilon()

    reward_history.append(total_reward)

    win_history.append(
        wins / (episode + 1)
    )

    epsilon_history.append(agent.epsilon)

    if episode % 5000 == 0:

        print(
            f"Episode: {episode} | "
            f"Win Rate: {win_history[-1]:.2f} | "
            f"Epsilon: {agent.epsilon:.3f}"
        )


# Save Q-table
with open("models/q_table.pkl", "wb") as f:
    pickle.dump(agent.q_table, f)


# Save plots
save_plot(
    reward_history,
    "Rewards Over Time",
    "Reward",
    "plots/rewards.png"
)

save_plot(
    win_history,
    "Win Rate Over Time",
    "Win Rate",
    "plots/winrate.png"
)

save_plot(
    epsilon_history,
    "Epsilon Decay",
    "Epsilon",
    "plots/epsilon_decay.png"
)

print("Training complete.")