# Santa 2025 · Packing trees in strips

[Competition template](https://www.kaggle.com/competitions/santa-2025/data)

Each upright tree fits inside a 0.7 by 1 rectangle. A quarter turn swaps these dimensions. A gap of 0.0001 protects against rounding at six decimal places.

Start with a square grid, optimize the column count, then enumerate strip widths and mixtures of upright and sideways rows. Choose the lowest measured cost for each group.

The local objective sums squared bounding side divided by tree count over sizes 1 to 200. The envelopes are exact for axis-aligned orientations.

Checking disjoint rectangles rules out collisions but also excludes feasible interlocking branches. The result is a conservative baseline.

Total cost dropped from 199.8216 to 158.0190 with uniform rows and to 149.3870 with mixed rows.

Git author and committer dates were reconstructed retrospectively to reflect a 2025–2026 study schedule.
