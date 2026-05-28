import matplotlib.pyplot as plt


def save_plot(values, title, ylabel, filename):

    plt.figure(figsize=(8, 5))

    plt.plot(values)

    plt.title(title)
    plt.xlabel("Episodes")
    plt.ylabel(ylabel)

    plt.grid(True)

    plt.savefig(filename)

    plt.close()