import numpy as np


class TicTacToeEnv:

    def __init__(self):
        self.reset()

    def reset(self):

        self.board = np.zeros(9, dtype=int)
        self.done = False
        self.winner = None

        return self.get_state()

    def get_state(self):
        return tuple(self.board)

    def available_actions(self):
        return [i for i, x in enumerate(self.board) if x == 0]

    def check_winner(self, player):

        wins = [
            [0, 1, 2],
            [3, 4, 5],
            [6, 7, 8],
            [0, 3, 6],
            [1, 4, 7],
            [2, 5, 8],
            [0, 4, 8],
            [2, 4, 6]
        ]

        for combo in wins:
            if all(self.board[i] == player for i in combo):
                return True

        return False

    def is_draw(self):
        return 0 not in self.board

    def step(self, action, player):

        if self.board[action] != 0:
            return self.get_state(), -2, True

        self.board[action] = player

        if self.check_winner(player):

            self.done = True
            self.winner = player

            return self.get_state(), 1, True

        if self.is_draw():

            self.done = True
            self.winner = 0

            return self.get_state(), 0.5, True

        return self.get_state(), 0, False