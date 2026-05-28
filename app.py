import pickle
import random
import numpy as np
import gradio as gr

from src.environment import TicTacToeEnv


with open("models/q_table.pkl", "rb") as f:
    q_table = pickle.load(f)


env = TicTacToeEnv()


def board_to_text(board):

    symbols = {
        1: "X",
        -1: "O",
        0: " "
    }

    rows = []

    for i in range(0, 9, 3):

        row = [
            symbols[board[i + j]]
            for j in range(3)
        ]

        rows.append(" | ".join(row))

    return "\n---------\n".join(rows)


def choose_best_action(state, valid_actions):

    if state not in q_table:
        return random.choice(valid_actions)

    q_values = q_table[state]

    masked_q_values = np.full(9, -np.inf)

    for action in valid_actions:
        masked_q_values[action] = q_values[action]

    return np.argmax(masked_q_values)


def ai_move():

    state = env.get_state()

    valid_actions = env.available_actions()

    action = choose_best_action(
        state,
        valid_actions
    )

    _, reward, done = env.step(action, -1)

    return reward, done


def play(position):

    if env.done:
        return board_to_text(env.board), "Game over."

    if env.board[position] != 0:
        return board_to_text(env.board), "Invalid move."

    _, reward, done = env.step(position, 1)

    if done:

        if reward == 1:
            return board_to_text(env.board), "You win!"

        return board_to_text(env.board), "Draw!"

    ai_reward, ai_done = ai_move()

    if ai_done:

        if ai_reward == 1:
            return board_to_text(env.board), "AI wins!"

        return board_to_text(env.board), "Draw!"

    return board_to_text(env.board), "Your turn"


def reset_game():

    env.reset()

    return board_to_text(
        env.board
    ), "Game reset"


with gr.Blocks() as demo:

    gr.Markdown("# RL Tic Tac Toe AI")

    board_display = gr.Textbox(
        value=board_to_text(env.board),
        lines=8,
        label="Board"
    )

    status = gr.Textbox(
        value="Your turn",
        label="Status"
    )

    with gr.Row():

        for i in range(9):

            btn = gr.Button(str(i))

            btn.click(
                fn=lambda x=i: play(x),
                outputs=[board_display, status]
            )

    reset_btn = gr.Button("Reset")

    reset_btn.click(
        fn=reset_game,
        outputs=[board_display, status]
    )

demo.launch()