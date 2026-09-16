"""Plots. Nothing here computes a number to trust -- it draws numbers computed elsewhere.

Colours are the dataviz reference palette's first two categorical slots, which
validate all-pairs, on its light chart surface with its chrome inks.
"""

from __future__ import annotations

import numpy as np

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BAND = "#f0efec"
SERIES = "#2a78d6"   # slot 1: the abnormal-return path
ACCENT = "#eb6834"   # slot 2: the event -- t0, and where the label says impact landed


def style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=7, length=0)


def plot_event_audit(ax, ar, band, k, n_before, t0_x, label, title) -> None:
    """One hand-audit panel: the abnormal-return path around a single event.

    ar       abnormal returns for bars -n_before .. len(band)-1, relative to the anchor
    band     the label's sigma(n) for n = 0 .. len(band)-1
    t0_x     where t0 falls, in bars relative to the anchor
    label    (duration, observed) to mark, or None for a placebo window

    The band is drawn around the path's level at the end of bar -1, because the
    label measures CAR(0, n) from there: the path leaving the grey region is
    exactly the event the label records.
    """
    style_axes(ax)
    x = np.arange(-n_before, len(band))
    level = np.cumsum(np.nan_to_num(ar)) * 100
    base = level[n_before - 1]
    n = np.arange(len(band))

    ax.fill_between(n, base - k * band * 100, base + k * band * 100,
                    color=BAND, linewidth=0, zorder=1)
    ax.axvline(0, color=AXIS, linewidth=0.8, zorder=2)
    ax.axvline(t0_x, color=ACCENT, linewidth=1.2, zorder=3)
    ax.plot(x, level, color=SERIES, linewidth=1.6, zorder=4)
    if label is not None and label[1]:
        d = int(label[0])
        ax.plot(d, level[n_before + d], "o", color=ACCENT, markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=5)
    ax.set_title(title, fontsize=7.5, color=INK, loc="left")
