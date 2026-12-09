"""Запускает эксперименты и сохраняет таблицы и истории поиска."""

import csv
import json
from dataclasses import asdict, dataclass
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Callable

from methods import brent, dichotomy, fibonacci, fibonacci_numbers, golden, grid_search


C, R = 0.37, 0.4
BOUNDS = (-2.0, 2.0)
OUTPUT = Path(__file__).with_name("results")
METHODS = {
    "grid": grid_search, "dichotomy": dichotomy, "golden": golden,
    "fibonacci": fibonacci, "brent": brent,
}
CORE = ("grid", "dichotomy", "golden", "fibonacci")


@dataclass(frozen=True)
class Case:
    f: Callable[[float], float]
    minima: tuple[float, float]
    fstar: float


def two_wells(x):
    return min((x - 1.2) ** 2, (x + 0.8) ** 2 + 0.15)


CASES = {
    "f0": Case(lambda x: 1.0, BOUNDS, 1.0),
    "f1": Case(lambda x: x, (-2.0, -2.0), -2.0),
    "f2": Case(lambda x: -x, (2.0, 2.0), -2.0),
    "f3": Case(lambda x: (x - C) ** 2, (C, C), 0.0),
    "f4": Case(lambda x: abs(x - C), (C, C), 0.0),
    "f5": Case(lambda x: (x - C) ** 4, (C, C), 0.0),
    "f6": Case(lambda x: max(abs(x - C) - R, 0) ** 2, (-0.03, 0.77), 0.0),
    "edge": Case(lambda x: (x - 2) ** 2, (2.0, 2.0), 0.0),
    "g": Case(two_wells, (1.2, 1.2), 0.0),
}


def error_x(x, case):
    left, right = case.minima
    return max(0.0, left - x, x - right)


def contains(a, b, minima):
    return a <= minima[1] and minima[0] <= b


def write_csv(name, fields, rows):
    with (OUTPUT / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_experiments():
    rows, history, grid_trials, scaling, losses = [], [], [], [], []

    def run(group, label, name, *, eps=None, budget=None, bounds=BOUNDS, scale=None):
        case = CASES[label]
        f = case.f if scale is None else lambda x: scale[0] * case.f(x) + scale[1]
        evaluated = []

        def counted(x):
            evaluated.append(x)
            return f(x)

        options = {"eps": eps, "budget": budget}
        if name == "dichotomy":
            options["delta"] = eps if eps is not None else 1e-8
        result = METHODS[name](counted, *bounds, **options)
        assert len(evaluated) == result.calls == len(set(evaluated))
        if evaluated:
            assert tuple(evaluated[:2]) == bounds and result.x in evaluated
        if budget is not None:
            assert result.calls <= budget
        if result.reason == "accuracy":
            assert eps is not None and result.length <= 2 * eps
        if result.reason != "limit" and scale is None and (label != "g" or bounds[0] > 0):
            assert contains(result.a, result.b, case.minima), (label, name, result)
            assert all(contains(step.next_a, step.next_b, case.minima) for step in result.history)
        run_id = len(rows) + 1
        row = dict(
            id=run_id, group=group, function=label, method=name,
            eps=eps, budget=budget, a0=bounds[0], b0=bounds[1],
            a=result.a, b=result.b, length=result.length,
            x=result.x if result.fx is not None else None, fx=result.fx,
            ex=error_x(result.x, case) if result.fx is not None else None,
            ef=case.f(result.x) - case.fstar if result.fx is not None else None,
            calls=result.calls, iterations=result.iterations, reason=result.reason,
            required_nodes=result.required_nodes,
            parabola_steps=sum(step.kind == "parabola" for step in result.history),
            golden_steps=sum(step.kind == "golden" for step in result.history),
        )
        rows.append(row)
        for k, step in enumerate(result.history, start=1):
            history.append(dict(id=run_id, step=k, **asdict(step)))
        for index, (x, fx) in enumerate(result.grid):
            grid_trials.append(dict(id=run_id, node=index, x=x, fx=fx))
        if label == "g":
            for k, step in enumerate(result.history, start=1):
                if not contains(step.next_a, step.next_b, case.minima):
                    losses.append(dict(
                        id=run_id, method=name, step=k, c=step.c, d=step.d,
                        fc=step.fc, fd=step.fd, a=step.next_a, b=step.next_b,
                    ))
                    break
        if scale is not None:
            A, B = scale
            changed = next((
                (k, step) for k, step in enumerate(result.history, 1)
                if (step.fc <= step.fd) != (case.f(step.c) <= case.f(step.d))
            ), None)
            detail = dict(id=run_id, function=label, A=A, B=B,
                          scaled_ef=result.fx - (A * case.fstar + B))
            if changed:
                k, step = changed
                with localcontext() as context:
                    context.prec = 80
                    power = 2 if label == "f3" else 4
                    c, d = Decimal.from_float(step.c), Decimal.from_float(step.d)
                    center = Decimal("0.37")
                    exact_a, exact_b = Decimal(str(A)), Decimal(str(B))
                    diff = exact_a * (abs(c - center) ** power - abs(d - center) ** power)
                    precise_c = exact_a * abs(c - center) ** power + exact_b
                    precise_d = exact_a * abs(d - center) ** power + exact_b
                    assert (precise_c <= precise_d) == (diff <= 0)
                detail.update(first_change=k, c=step.c, d=step.d, fc=step.fc, fd=step.fd,
                              decimal_difference=str(diff))
            scaling.append(detail)
        return row

    for name in CORE[1:]:
        run("contraction", "f3", name, eps=1e-4)
    for eps in (1e-2, 1e-4, 1e-6):
        for label in ("f1", "f2", "f3", "f4", "f5", "f6"):
            for name in CORE:
                run("accuracy", label, name, eps=eps)
    for label in ("f0", "edge"):
        for name in CORE:
            run("special", label, name, eps=1e-4)
    for budget in (10, 20, 40):
        for label in ("f3", "f6"):
            for name in CORE:
                run("budget", label, name, budget=budget)
    for bounds in (BOUNDS, (0.5, 2.0)):
        for name in CORE:
            run("two_wells", "g", name, eps=1e-4, bounds=bounds)
    for label in ("f3", "f5"):
        for B in (0.0, 1e16):
            for A in (1e-12, 1.0, 1e12):
                run("scaling", label, "golden", eps=1e-6, scale=(A, B))
    for label in ("f3", "f4", "f5"):
        for eps in (1e-4, 1e-6):
            for name in ("golden", "brent"):
                run("brent", label, name, eps=eps)

    OUTPUT.mkdir(exist_ok=True)
    write_csv("runs.csv", list(rows[0]), rows)
    write_csv("interval_history.csv", list(history[0]), history)
    write_csv("grid_trials.csv", list(grid_trials[0]), grid_trials)
    other = dict(
        scaling=scaling, losses=losses,
        fibonacci_indices={
            str(eps): len(fibonacci_numbers(4, eps)) - 1 for eps in (1e-2, 1e-4, 1e-6)
        },
    )
    (OUTPUT / "details.json").write_text(json.dumps(other, indent=2) + "\n", encoding="utf-8")
    print(f"Проверено {len(rows)} запусков, включая случаи с лимитом.")
    print(f"Записано {len(history)} шагов и {len(grid_trials)} узлов сетки.")


if __name__ == "__main__":
    run_experiments()
