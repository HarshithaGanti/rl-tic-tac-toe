import random
import numpy as np


class QLearningAgent:

    def __init__(self):

        self.q_table = {}

        self.learning_rate = 0.1
        self.gamma = 0.95

        self.epsilon = 1.0
        self.epsilon_decay = 0.9997
        self.epsilon_min = 0.01

    def get_q_values(self, state):

        if state not in self.q_table:
            self.q_table[state] = np.zeros(9)

        return self.q_table[state]

    def choose_action(self, state, valid_actions):

        if random.uniform(0, 1) < self.epsilon:
            return random.choice(valid_actions)

        q_values = self.get_q_values(state)

        masked_q_values = np.full(9, -np.inf)

        for action in valid_actions:
            masked_q_values[action] = q_values[action]

        return np.argmax(masked_q_values)

    def update_q_table(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):

        current_q = self.get_q_values(state)[action]

        max_future_q = np.max(self.get_q_values(next_state))

        if done:
            target = reward
        else:
            target = reward + self.gamma * max_future_q

        new_q = current_q + self.learning_rate * (
            target - current_q
        )

        self.q_table[state][action] = new_q

    def decay_epsilon(self):

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay