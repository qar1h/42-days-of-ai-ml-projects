"""Draw the three charts shown in the README."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Draw straight to a file, without opening a window.
import matplotlib.pyplot as plt

CHARTS_FOLDER = Path(__file__).resolve().parent / "charts"

# These colours stay different for people with colour blindness. The line styles
# and labels tell the lines apart without any colour.
BLUE, ORANGE, GREEN, BLACK = "#0072B2", "#D55E00", "#009E73", "#000000"

# For each learning rate: what the chart shows about it, its colour and its line style.
RATES_TO_COMPARE = {
    0.01: ("too small: still far off after 25 steps", ORANGE, "dotted"),
    0.1: ("the one we use", BLUE, "solid"),
    0.3: ("faster, and still safe here", GREEN, "dashed"),
    0.9: ("too big: the error grows, off the top of the chart", BLACK, "dashdot"),
}


def start_chart(title, width, height):
    figure, axes = plt.subplots(figsize=(width, height), layout="constrained")
    axes.set_title(title, fontsize=15, pad=12)
    axes.tick_params(labelsize=12)
    axes.grid(color="#DDDDDD")
    axes.set_axisbelow(True)
    return figure, axes


def save_chart(figure, chart_file):
    chart_file.parent.mkdir(parents=True, exist_ok=True)
    # A solid background keeps the dark text readable on GitHub's dark theme.
    figure.savefig(chart_file, dpi=150, facecolor="white")
    plt.close(figure)


def draw_training_error(losses, charts_folder):
    """Show the error falling as the model learns."""
    last_step = len(losses) - 1
    figure, axes = start_chart("The error falls as the model learns", 8, 5)
    axes.plot(losses, color=BLUE, linewidth=2.5, marker="o", markersize=5)
    axes.annotate(
        f"Before training: {losses[0]:.0f}",
        (0, losses[0]), xytext=(14, -4), textcoords="offset points", fontsize=13,
    )
    axes.annotate(
        f"After {last_step} steps: {losses[-1]:.1f}",
        (last_step, losses[-1]), xytext=(0, 16), textcoords="offset points",
        fontsize=13, horizontalalignment="right",
    )
    axes.set_xlabel("Training step", fontsize=13)
    axes.set_ylabel("Mean squared error", fontsize=13)
    axes.set_ylim(bottom=0)
    save_chart(figure, charts_folder / "training_error.png")


def draw_learning_rates(losses_by_rate, charts_folder):
    """Show how the size of each step changes the learning."""
    figure, axes = start_chart("The same training with four learning rates", 8, 7)
    for rate, losses in losses_by_rate.items():
        meaning, colour, line_style = RATES_TO_COMPARE[rate]
        axes.plot(
            losses, color=colour, linestyle=line_style, linewidth=2.5,
            label=f"{rate}  {meaning}",
        )
    axes.set_xlabel("Training step", fontsize=13)
    axes.set_ylabel("Mean squared error\n(each grid line is 10 times the last)", fontsize=13)
    axes.set_yscale("log")
    # The line for 0.9 goes far higher. Cutting it off keeps the others readable.
    axes.set_ylim(10, 10_000)
    axes.yaxis.set_major_formatter("{x:,.0f}")
    figure.legend(loc="outside lower center", fontsize=13, title="Learning rate",
                  title_fontsize=13, handlelength=4)
    save_chart(figure, charts_folder / "learning_rates.png")


def draw_predicted_vs_real(real_fares, predicted_fares, kept_aside_count, charts_folder):
    """Show where the predictions are good and where they drift."""
    figure, axes = start_chart(
        f"Predicted and real fares for {len(real_fares):,} of the\n"
        f"{kept_aside_count:,} kept-aside trips",
        7, 7,
    )
    # Both axes use the same scale, so a perfect guess lands on the diagonal.
    highest = max(real_fares.max(), predicted_fares.max()) * 1.05
    axes.scatter(real_fares, predicted_fares, s=12, color=BLUE, alpha=0.35, linewidths=0)
    axes.plot([0, highest], [0, highest], color=BLACK, linestyle="dashed", linewidth=1.5)
    axes.set_xlim(0, highest)
    axes.set_ylim(0, highest)
    axes.set_aspect("equal")
    axes.text(
        0.86, 0.81, "Perfect guess", transform=axes.transAxes, fontsize=13,
        rotation=45, horizontalalignment="center", verticalalignment="center",
    )
    axes.text(0.04, 0.94, "Above the line: guessed too high",
              transform=axes.transAxes, fontsize=13)
    axes.text(0.96, 0.04, "Below the line: guessed too low",
              transform=axes.transAxes, fontsize=13, horizontalalignment="right")
    axes.set_xlabel("Real meter fare (dollars)", fontsize=13)
    axes.set_ylabel("Predicted meter fare (dollars)", fontsize=13)
    save_chart(figure, charts_folder / "predicted_vs_real.png")
