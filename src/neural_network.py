from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import Input


def build_model():

    model = Sequential([

        Input(shape=(9,)),

        Dense(64, activation='relu'),

        Dense(64, activation='relu'),

        Dense(9, activation='linear')
    ])

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mse'
    )

    return model