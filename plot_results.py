"""Графики отчёта. Все числовые данные берутся из CSV."""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from experiments import CASES


DATA = Path(__file__).with_name("results")
METHODS = {
    "grid": ("Сетка", ":", "o", "0.55"),
    "dichotomy": ("Дихотомия", "--", "s", "0.32"),
    "golden": ("Золотое сечение", "-", "^", "0.10"),
    "fibonacci": ("Фибоначчи", "-.", "D", "0.40"),
}


def read(name):
    with (DATA / name).open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def draw(axis, xs, ys, name, markers=True):
    label, linestyle, marker, gray = METHODS[name]
    axis.plot(xs, ys, color=gray, linestyle=linestyle, marker=marker if markers else None,
              markersize=4, linewidth=1.5, label=label)


def save(fig, filename):
    fig.savefig(DATA / filename, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def convergence(runs, traces):
    fig, (length_ax, ratio_ax) = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
    for run in runs:
        if run["group"] != "contraction":
            continue
        steps = traces[run["id"]]
        lengths = [float(run["b0"]) - float(run["a0"])]
        lengths.extend(float(row["next_b"]) - float(row["next_a"]) for row in steps)
        draw(length_ax, range(len(lengths)), lengths, run["method"], False)
        draw(ratio_ax, range(1, len(lengths)),
             [new / old for old, new in zip(lengths, lengths[1:])], run["method"])
    length_ax.set(xlabel="Шаг k", ylabel="Длина L", yscale="log")
    length_ax.axhline(2e-4, linestyle=":", color="0.6")
    ratio_ax.set(xlabel="Номер сокращения", ylabel="Отношение новой длины к старой")
    ratio_ax.legend(fontsize=9)
    save(fig, "convergence.png")


def accuracy(runs):
    fig, axes = plt.subplots(2, 3, figsize=(9, 5.2), layout="constrained", sharex=True, sharey=True)
    for i, axis in enumerate(axes.flat, 1):
        for method in METHODS:
            rows = [r for r in runs if r["group"] == "accuracy" and r["function"] == f"f{i}"
                    and r["method"] == method and r["reason"] != "limit"]
            draw(axis, [float(r["eps"]) for r in rows], [int(r["calls"]) for r in rows], method)
        axis.set(title=f"f{i}", xscale="log", yscale="log", xlim=(3e-2, 3e-7))
        axis.set_xticks([1e-2, 1e-4, 1e-6])
    axes[0, 0].legend(fontsize=8, loc="upper right")
    fig.supxlabel("Требуемая точность")
    fig.supylabel("Число вызовов функции")
    save(fig, "accuracy_calls.png")


def budgets(runs):
    fig, axes = plt.subplots(2, 3, figsize=(9, 5.0), layout="constrained", sharex=True)
    for i, label in enumerate(("f3", "f6")):
        for j, (field, title) in enumerate((
            ("length", "Длина L"), ("ex", "Ошибка по x"), ("ef", "Ошибка по f"),
        )):
            axis = axes[i, j]
            for method in METHODS:
                rows = [r for r in runs if r["group"] == "budget" and r["function"] == label
                        and r["method"] == method]
                draw(axis, [int(r["calls"]) for r in rows], [float(r[field]) for r in rows], method)
            axis.set(title=f"{label}, {title}", xticks=(10, 20, 40))
            if field == "length" or label == "f3":
                axis.set_yscale("log")
            else:
                axis.set_yscale("symlog", linthresh=1e-9 if field == "ef" else 1e-7)
    axes[0, 2].legend(fontsize=8)
    fig.supxlabel("Фактическое число вызовов функции")
    save(fig, "budget_errors.png")


def non_unimodal():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.1), layout="constrained")
    for axis, (a, b) in zip(axes, ((-2, 2), (0.5, 2))):
        xs = [a + (b - a) * i / 600 for i in range(601)]
        axis.plot(xs, [CASES["g"].f(x) for x in xs], color="black", linewidth=1.5)
        axis.scatter([1.2], [0], color="black", s=20, label="Глобальный минимум")
        if a < 0:
            axis.scatter([-0.8], [0.15], facecolors="white", edgecolors="black", s=22,
                         label="Локальный минимум")
            axis.axvline(0.1625, color="0.5", linestyle=":", label="Смена ветви")
        axis.set(title=f"[{a}; {b}]", xlabel="x", ylabel="g(x)")
        axis.legend(fontsize=8)
    save(fig, "two_wells.png")


def intervals(runs, traces):
    fig, axes = plt.subplots(2, 3, figsize=(9, 4.8), layout="constrained", sharex="col")
    for i, a0 in enumerate((-2, 0.5)):
        for j, name in enumerate(("dichotomy", "golden", "fibonacci")):
            axis = axes[i, j]
            run = next(r for r in runs if r["group"] == "two_wells" and r["method"] == name
                       and float(r["a0"]) == a0)
            steps = traces[run["id"]]
            xs = list(range(len(steps) + 1))
            left = [a0] + [float(s["next_a"]) for s in steps]
            right = [float(run["b0"])] + [float(s["next_b"]) for s in steps]
            axis.fill_between(xs, left, right, color="0.85")
            axis.plot(xs, left, color="0.1", linewidth=1.1)
            axis.plot(xs, right, color="0.1", linewidth=1.1)
            axis.axhline(1.2, color="0.2", linestyle=":", linewidth=1.3)
            axis.set(title=f"{METHODS[name][0]}, [{a0}; 2]", ylabel="Границы")
    fig.supxlabel("Шаг k")
    save(fig, "intervals_g.png")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.grid": True,
                         "axes.axisbelow": True, "grid.alpha": 0.25})
    runs = read("runs.csv")
    traces = defaultdict(list)
    for row in read("interval_history.csv"):
        traces[row["id"]].append(row)
    convergence(runs, traces)
    accuracy(runs)
    budgets(runs)
    non_unimodal()
    intervals(runs, traces)
