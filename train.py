import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path("data")
SEED = 42


def read(name):
    return pd.read_csv(DATA / f"{name}.csv")


def unique(ids):
    if ids.empty or ids.isna().any() or not ids.is_unique:
        raise ValueError("Expected unique nonempty keys")


def finite(values):
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite result")
from math import ceil, sqrt

GAP = .0001
WIDTH = .7 + GAP
HEIGHT = 1 + GAP


def expected_keys():
    return [f"{n:03}_{i}" for n in range(1, 201) for i in range(n)]


def load_template():
    frame = read("sample_submission")
    unique(frame.id)
    if frame.id.tolist() != expected_keys():
        raise ValueError("Unexpected groups")
    return frame


def square_grid(n):
    cols = ceil(sqrt(n))
    return [(cols, 0)] * ceil(n / cols)


def strip_height(angle):
    return WIDTH if angle else HEIGHT


def strip_width(angle):
    return HEIGHT if angle else WIDTH


def layout_cost(rows):
    width = max(count * strip_width(angle) for count, angle in rows)
    height = sum(strip_height(angle) for _, angle in rows)
    return max(width, height)


def uniform_rows(n):
    return min(([(c, 0)] * ceil(n/c) for c in range(1, n+1)), key=layout_cost)


def width_candidates(limit):
    for w in [WIDTH, HEIGHT]:
        for i in range(1, int(limit/w)+1):
            yield i*w


def mixed_rows(n):
    best = uniform_rows(n)
    for w in width_candidates(layout_cost(best)):
        a, b = int((w+1e-10)/WIDTH), int((w+1e-10)/HEIGHT)
        if not b:
            continue
        for upright in range(n//a + 1):
            sideways = ceil((n-upright*a)/b)
            rows = [(a, 0)] * upright + [(b, 90)] * sideways
            if layout_cost(rows) < layout_cost(best):
                best = rows
    return best


def anchor(x, y, angle):
    return (x+.8, y+.35, 90) if angle else (x+.35, y+.2, 0)


def place(n, rows):
    points = []
    y = 0
    for count, angle in rows:
        for col in range(count):
            points.append(anchor(col*strip_width(angle), y, angle))
            if len(points) == n:
                return points
        y += strip_height(angle)
    raise ValueError("Insufficient capacity")


def rectangles(points):
    return np.array([(x-.8, y-.35, x+.2, y+.35) if a else
                     (x-.35, y-.2, x+.35, y+.8) for x,y,a in points])


def check_clearance(boxes):
    lo = np.maximum(boxes[:, None, :2], boxes[None, :, :2])
    hi = np.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
    if np.triu((hi > lo).all(axis=2), 1).any():
        raise ValueError("Overlapping envelopes")


def score(points):
    boxes = rectangles(points)
    side = (boxes[:, 2:].max(axis=0) - boxes[:, :2].min(axis=0)).max()
    return side**2 / len(points)


def format_coordinate(value):
    return f"s{value:.6f}"


def select_layout(n):
    options = [place(n, f(n)) for f in (square_grid, uniform_rows, mixed_rows)]
    return min(options, key=score), [score(p) for p in options]


def solve_groups():
    output, results = [], []
    for n in range(1, 201):
        points, scores = select_layout(n)
        check_clearance(rectangles(points))
        output.extend(points)
        results.append(scores + [score(points)])
    return output, results


def export_layout(frame, points):
    for col, values in zip(["x", "y", "deg"], zip(*points)):
        frame[col] = list(map(format_coordinate, values))
    frame.to_csv("submission.csv", index=False)


def main():
    frame = load_template()
    points, results = solve_groups()
    scores = pd.DataFrame(results, columns=["square", "uniform", "mixed", "selected"])
    scores.index += 1
    scores.to_csv("scores.csv", index_label="n")
    export_layout(frame, points)


if __name__ == "__main__":
    main()
