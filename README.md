# RL Tic Tac Toe AI

A reinforcement learning Tic Tac Toe AI built using Q-Learning. It uses a reward system to train the model which places are the best to win in a Tic Tac Toe game. It uses a simple numpy based Q-learning method rather than using TensorFlow allowing it to train multiple episodes faster and runs easily on basic laptop hardware.

---

# Features

- Q-Learning agent
- Epsilon-greedy exploration
- Training graphs
- Gradio UI
- AI vs Human gameplay

---

# Installation

```
pip install -r requirements.txt
```

# Train the AI

```
python train.py
```

# Evaluate the AI

```
python evaluate.py
```

# Launch UI

```
python app.py
```

---

# Training Graphs

After completing the training of the model, here are the results for epsilon decay (probability of choosing a random position) and the win rate.

### Epsilon Decay
![alt text](image.png)

### Win-Rate
![alt text](image-1.png)

---

# How to run the model on your own
### Step 1: Create the required folders

```
mkdir models
mkdir plots
mkdir src
```

### Step 2: Download the requirements

```
pip install -r requirements.txt
```

### Step 3: Train the model

```
python train.py
```

### Step 4: Try it out on your own

```
python app.py
```

In about 2 to 3 minutes, the model will be trained and the training data will be saved to the folder named plots. You can then run the UI and test out the model that you just trained.