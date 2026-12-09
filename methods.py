"""Одномерный поиск минимума без производных."""

from dataclasses import dataclass, field
from fractions import Fraction
from math import ceil, isfinite, sqrt, ulp
from typing import Callable


GOLD = (sqrt(5) - 1) / 2


@dataclass
class Step:
    a: float
    b: float
    c: float
    d: float
    fc: float
    fd: float
    next_a: float
    next_b: float
    kind: str
    calls: int


@dataclass
class Result:
    x: float
    fx: float | None
    a: float
    b: float
    calls: int
    reason: str
    history: list[Step] = field(default_factory=list)
    grid: list[tuple[float, float]] = field(default_factory=list)
    required_nodes: int | None = None

    @property
    def length(self) -> float:
        return self.b - self.a

    @property
    def iterations(self) -> int:
        return len(self.history) + bool(self.grid)


class Search:
    def __init__(
        self, f: Callable[[float], float], a: float, b: float,
        eps: float | None, budget: int | None, start=True
    ):
        if not (isfinite(a) and isfinite(b) and a < b and isfinite(b - a)):
            raise ValueError("Нужен конечный отрезок a < b")
        if eps is not None and (not isfinite(eps) or eps <= 0):
            raise ValueError("Точность должна быть положительной")
        if budget is not None and budget < 3:
            raise ValueError("Нужно минимум три вычисления функции")
        if eps is None and budget is None:
            raise ValueError("Задайте точность или бюджет")
        self.f = f
        self.a, self.b = a, b
        self.eps = eps
        self.budget = budget
        self.values: dict[float, float] = {}
        self.history: list[Step] = []
        if start:
            self.start()

    def start(self) -> None:
        self.value(self.a)
        self.value(self.b)

    def value(self, x: float) -> float:
        if x not in self.values:
            self.values[x] = self.f(x)
        return self.values[x]

    @property
    def accurate(self) -> bool:
        return self.eps is not None and self.b - self.a <= 2 * self.eps

    def can_probe(self, *points: float) -> bool:
        needed = len(set(points).difference(self.values))
        return self.budget is None or len(self.values) + needed <= self.budget - 1

    def compare(self, c: float, d: float, kind: str) -> bool:
        a, b = self.a, self.b
        fc, fd = self.value(c), self.value(d)
        keep_left = fc <= fd
        if keep_left:
            self.b = d
        else:
            self.a = c
        self.history.append(
            Step(a, b, c, d, fc, fd, self.a, self.b, kind, len(self.values))
        )
        return keep_left

    def finish(
        self, reason: str, grid: list[tuple[float, float]] | None = None,
        required_nodes: int | None = None
    ) -> Result:
        x = self.a + (self.b - self.a) / 2
        if self.accurate and reason == "done":
            reason = "accuracy"
        return Result(
            x, self.value(x), self.a, self.b, len(self.values), reason,
            self.history, [] if grid is None else grid, required_nodes,
        )


def grid_search(f, a, b, *, eps=None, budget=None, limit=100_000) -> Result:
    search = Search(f, a, b, eps, budget, start=False)
    if search.accurate:
        search.start()
        return search.finish("done")
    if eps is not None:
        segments = ceil(Fraction(b - a) / Fraction(eps))
        required = segments + 1
        if required + 1 > limit and budget is None:
            return Result(a + (b - a) / 2, None, a, b, 0, "limit",
                          required_nodes=required)
    else:
        required = None
    if budget is not None:
        segments = budget - 2
    else:
        segments = required - 1

    def make_nodes(count):
        return [a + (b - a) * (i / count) for i in range(count)] + [b]

    nodes = make_nodes(segments)
    if eps is not None and budget is None:
        # Из-за округления два соседних шага могут чуть превышать 2*eps.
        if any(y - x > 2 * eps for x, y in zip(nodes, nodes[2:])):
            segments += 1
            if segments + 2 > limit:
                return Result(a + (b - a) / 2, None, a, b, 0, "limit",
                              required_nodes=segments + 1)
            nodes = make_nodes(segments)
    search.start()
    if any(x >= y for x, y in zip(nodes, nodes[1:])):
        return search.finish("rounding", required_nodes=required)
    values = [search.value(x) for x in nodes]
    best = min(range(len(nodes)), key=values.__getitem__)
    search.a = nodes[max(0, best - 1)]
    search.b = nodes[min(best + 1, len(nodes) - 1)]
    reason = "done" if search.accurate else "budget" if budget is not None else "rounding"
    return search.finish(reason, list(zip(nodes, values)), required)


def dichotomy(f, a, b, *, delta, eps=None, budget=None) -> Result:
    if not isfinite(delta) or delta <= 0:
        raise ValueError("Расстояние между пробами должно быть положительным")
    search = Search(f, a, b, eps, budget)
    while not search.accurate:
        middle = search.a + (search.b - search.a) / 2
        c, d = middle - delta / 2, middle + delta / 2
        if not search.a < c < d < search.b:
            return search.finish("rounding")
        if not search.can_probe(c, d):
            return search.finish("budget")
        search.compare(c, d, "dichotomy")
    return search.finish("done")


def golden(f, a, b, *, eps=None, budget=None) -> Result:
    search = Search(f, a, b, eps, budget)
    c = b - GOLD * (b - a)
    d = a + GOLD * (b - a)
    while not search.accurate:
        if not search.a < c < d < search.b:
            return search.finish("rounding")
        if not search.can_probe(c, d):
            return search.finish("budget")
        left = search.compare(c, d, "golden")
        length = search.b - search.a
        if left:
            c, d = search.b - GOLD * length, c
        else:
            c, d = d, search.a + GOLD * length
    return search.finish("done")


def fibonacci_numbers(length, eps=None, budget=None):
    numbers = [0, 1, 1, 2]
    max_index = budget - 2 if budget is not None else None
    target = Fraction(length) * 11 / (20 * Fraction(eps)) if eps is not None else None
    while max_index is None or len(numbers) - 1 < max_index:
        if target is not None and numbers[-1] >= target:
            break
        numbers.append(numbers[-1] + numbers[-2])
    return numbers


def fibonacci(f, a, b, *, eps=None, budget=None) -> Result:
    search = Search(f, a, b, eps, budget)
    if search.accurate:
        return search.finish("done")
    if budget is not None and budget < 5:
        return search.finish("budget")
    numbers = fibonacci_numbers(b - a, eps, budget)
    m = len(numbers) - 1
    length = b - a
    c = a + numbers[m - 2] / numbers[m] * length
    d = a + numbers[m - 1] / numbers[m] * length
    while True:
        if search.accurate:
            return search.finish("done")
        if m == 3:
            d = c + 0.05 * (search.b - search.a)
        if not search.a < c < d < search.b:
            return search.finish("rounding")
        if not search.can_probe(c, d):
            return search.finish("budget")
        left = search.compare(c, d, "fibonacci_last" if m == 3 else "fibonacci")
        if m == 3:
            if search.accurate:
                return search.finish("done")
            return search.finish("budget" if budget is not None else "rounding")
        m -= 1
        length = search.b - search.a
        if m == 3:
            c = c if left else d
        elif left:
            c, d = search.a + numbers[m - 2] / numbers[m] * length, c
        else:
            c, d = d, search.a + numbers[m - 1] / numbers[m] * length


def parabola_vertex(x, fx, w, fw, v, fv):
    if x == w or x == v or w == v:
        return None
    first = (fw - fx) / (w - x)
    second = (fv - fw) / (v - w)
    curvature = (second - first) / (v - x)
    if not isfinite(curvature) or curvature <= 0:
        return None
    return x + (w - x) / 2 - first / (2 * curvature)


def brent(f, a, b, *, eps=None, budget=None) -> Result:
    search = Search(f, a, b, eps, budget)
    if search.accurate:
        return search.finish("done")
    x = a + (1 - GOLD) * (b - a)
    w = v = x
    if not a < x < b:
        return search.finish("rounding")
    if not search.can_probe(x):
        return search.finish("budget")
    fx = fw = fv = search.value(x)
    previous_scale = b - a
    while not search.accurate:
        a, b = search.a, search.b
        length = b - a
        minimum_step = max(4 * ulp(x), (eps or 0) / 10)
        edge = 0.05 * length
        u = parabola_vertex(x, fx, w, fw, v, fv)
        if (
            u is not None and isfinite(u)
            and a + edge <= min(u, x) and max(u, x) <= b - edge
            and minimum_step <= abs(u - x) < previous_scale / 2
        ):
            kind = "parabola"
            next_scale = abs(u - x)
        else:
            kind = "golden"
            side = (b - x) if x < a + length / 2 else (a - x)
            distance = max((1 - GOLD) * abs(side), minimum_step)
            u = x + (distance if side > 0 else -distance)
            next_scale = abs(side)
        if not a < u < b or u == x:
            return search.finish("rounding")
        if not search.can_probe(u):
            return search.finish("budget")
        fu = search.value(u)
        left = search.compare(min(u, x), max(u, x), kind)
        if (u < x and left) or (u > x and not left):
            v, fv, w, fw, x, fx = w, fw, x, fx, u, fu
        elif w == x or fu <= fw:
            v, fv, w, fw = w, fw, u, fu
        elif v == x or v == w or fu <= fv:
            v, fv = u, fu
        previous_scale = next_scale
    return search.finish("done")
