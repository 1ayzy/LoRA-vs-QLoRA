"""Render the loss figure from the actual CSV logs."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_column(path, column):
    with path.open() as stream:
        return np.array([float(row[column]) for row in csv.DictReader(stream)])


def draw(directory, destination):
    batch = read_column(directory / "train_loss.csv", "batch_loss_before_update")
    means = read_column(directory / "epoch_loss.csv", "full_train_loss")
    points = read_column(directory / "epoch_loss.csv", "step")
    steps = np.arange(1, len(batch) + 1)
    fig, ax = plt.subplots(figsize=(9, 4.7), layout="constrained")
    ax.plot(steps, batch, color="#a6b7cd", lw=1.05, label="Текущий батч до обновления")
    ax.plot(steps[7:], np.convolve(batch, np.ones(8)/8, "valid"), color="#28628c", lw=2,
            label="Среднее за 8 батчей")
    ax.plot(points, means, "o", ms=8, color="#993d29", label="Весь train при фиксированных весах", zorder=4)
    for i, (step, mean) in enumerate(zip(points, means)):
        ax.annotate(f"{mean:.3f}".replace(".", ","), (step, mean), xytext=(7 if i == 0 else -6, 12),
                    textcoords="offset points", ha="left" if i == 0 else "right", color="#823323", weight="bold")
    ax.set(title="Обучение LoRA на WikiText-2", xlabel="Шаг оптимизатора", ylabel="Средняя кросс-энтропия, нат/токен")
    ax.set_xlim(-2, len(batch)+3)
    ax.set_xticks(np.arange(0,len(batch)+1,16))
    ax.grid(axis="y", alpha=.2)
    ax.spines[["right","top"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5,-.20), ncol=2, frameon=False, fontsize=9)
    fig.savefig(destination,dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path(__file__).parent/"results")
    parser.add_argument("--out",type=Path,default=Path("loss.png"))
    args=parser.parse_args()
    draw(args.results,args.out)
