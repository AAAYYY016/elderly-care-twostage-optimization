# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import os
import sys
import matplotlib
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


COLORS = {
    "blue": "#2E5E8C",
    "green": "#5E8C5A",
    "orange": "#C0763C",
    "ink": "#263445",
    "secondary": "#667487",
    "grid": "#DCE2E8",
    "band": "#F5F7F9",
    "white": "#FFFFFF",
}
STATION_COLORS = {"C": COLORS["green"], "D": COLORS["orange"], "G": COLORS["blue"]}


communities = list("ABCDEFGHIJ")
distance_values = np.array([
    [0,    600, 1200,  900, 1500, 1800, 1300,  700, 1100,  500],
    [600,    0,  800,  500, 1100, 1400,  900,  400,  700,  300],
    [1200, 800,    0,  700,  600,  900,  500,  900,  600,  700],
    [900,  500,  700,    0,  800, 1100,  600,  300,  500,  400],
    [1500,1100,  600,  800,    0,  500,  400, 1000,  500,  800],
    [1800,1400,  900, 1100,  500,    0,  500, 1200,  700, 1100],
    [1300, 900,  500,  600,  400,  500,    0,  800,  400,  600],
    [700,  400,  900,  300, 1000, 1200,  800,    0,  600,  300],
    [1100, 700,  600,  500,  500,  700,  400,  600,    0,  400],
    [500,  300,  700,  400,  800, 1100,  600,  300,  400,    0],
], dtype=float)
D = {(communities[i], communities[j]): distance_values[i, j]
     for i in range(len(communities)) for j in range(len(communities))}

stations = {
    "C": {"scale": "Small", "utilization": 92.2, "count": 1},
    "D": {"scale": "Large", "utilization": 94.4, "count": 5},
    "G": {"scale": "Large", "utilization": 90.6, "count": 4},
}
SERVICE_RADIUS_M = 1000


assignment = {station: [] for station in stations}
community_to_station = {}
for community in communities:
    dmin, station = min((D[(community, st)], st) for st in stations)
    if dmin <= SERVICE_RADIUS_M:
        assignment[station].append(community)
        community_to_station[community] = station

expected = {"C": ["C"], "D": ["A", "B", "D", "H", "J"], "G": ["E", "F", "G", "I"]}
assert assignment == expected, f"Unexpected assignments: {assignment}"


lane_y = {"C": 2.0, "D": 0.0, "G": -2.0}
community_offsets = {
    "C": {"C": 0.0},
    "D": {"D": 0.0, "H": 0.38, "J": 0.12, "B": -0.16, "A": -0.43},
    "G": {"G": 0.0, "E": 0.52, "I": -0.52, "F": 0.0},
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Tinos", "Liberation Serif", "Nimbus Roman"],
    "font.size": 15,
    "axes.unicode_minus": False,
    "figure.dpi": 180,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "text.color": COLORS["ink"],
})

fig, ax = plt.subplots(figsize=(13.2, 6.5))
fig.patch.set_facecolor(COLORS["white"])
ax.set_facecolor(COLORS["white"])


for left in (0, 500):
    ax.axvspan(left, left + 250, color=COLORS["band"], zorder=0)
for x in (0, 250, 500, 750, 1000):
    ax.axvline(x, color=COLORS["grid"], linewidth=0.9,
               linestyle=(0, (2.2, 3.2)), zorder=0)


for station in ("C", "D", "G"):
    y = lane_y[station]
    colour = STATION_COLORS[station]
    ax.axhspan(y - 0.60, y + 0.60, color=colour, alpha=0.055, zorder=0)
    info = stations[station]
    n = len(assignment[station])
    summary = (
        f"Station {station}  |  {info['scale']}\n"
        f"Utilization {info['utilization']:.1f}%  ·  {n} {'community' if n == 1 else 'communities'}"
    )
    ax.text(-465, y, summary, ha="left", va="center", color=colour,
            fontsize=15.5, fontweight="semibold", linespacing=1.5,
            clip_on=False, zorder=6)


for station, served in assignment.items():
    y0 = lane_y[station]
    colour = STATION_COLORS[station]
    for community in served:
        distance = D[(community, station)]
        offset = community_offsets[station][community]
        y1 = y0 + offset


        if community == station:
            continue

        ax.plot([0, distance], [y0, y1], color=colour, linewidth=2.2,
                alpha=0.78, solid_capstyle="round", zorder=2)
        ax.scatter(distance, y1, s=185, marker="o", facecolor=COLORS["white"],
                   edgecolor=colour, linewidth=2.0, zorder=4)
        ax.annotate(community, (distance, y1), xytext=(0, 13),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=16.0, fontweight="bold", color=COLORS["ink"],
                    zorder=5)


    ax.scatter(0, y0, s=285, marker="s", facecolor=colour,
               edgecolor=COLORS["white"], linewidth=1.8, zorder=5)
    ax.annotate(station, (0, y0), xytext=(0, 0), textcoords="offset points",
                ha="center", va="center", fontsize=14.5,
                fontweight="bold", color=COLORS["white"], zorder=6)


    if len(assignment[station]) == 1 and station in assignment[station]:
        ax.scatter(0.42, y0 + 0.37, s=185, marker="o",
                   facecolor=COLORS["white"], edgecolor=colour,
                   linewidth=2.0, zorder=4)
        ax.annotate(station, (0.42, y0 + 0.37), xytext=(0, 13),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=16.0, fontweight="bold", color=COLORS["ink"],
                    zorder=5)


ax.set_xlim(-500, 1050)
ax.set_ylim(-3.05, 3.05)
ax.set_xticks([0, 250, 500, 750, 1000])
ax.set_xticklabels(["0", "250", "500", "750", "1000"],
                   fontsize=15.0, color=COLORS["secondary"])
ax.set_yticks([])

ax.tick_params(axis="x", length=0, pad=9)


legend_handles = [
    Line2D([0], [0], marker="s", linestyle="None", markersize=12,
           markerfacecolor=COLORS["secondary"], markeredgecolor=COLORS["secondary"],
           label="Station / host community (0 m)"),
    Line2D([0], [0], marker="o", linestyle="None", markersize=11,
           markerfacecolor=COLORS["white"], markeredgecolor=COLORS["secondary"],
           markeredgewidth=1.8, label="Assigned community"),
]
ax.legend(handles=legend_handles, loc="upper right", frameon=False,
          fontsize=13.0, labelspacing=0.85, handletextpad=0.8,
          borderaxespad=0.4)


for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(COLORS["grid"])
ax.spines["bottom"].set_linewidth(0.9)

plt.subplots_adjust(left=0.035, right=0.985, top=0.94, bottom=0.15)
out = Path(__file__).resolve().parent
svg = out / "Fig4_Station_Allocation.svg"
plt.savefig(svg, bbox_inches="tight", facecolor=COLORS["white"])
print(f"Saved {svg}")
print("Assignments:")
for st, served in assignment.items():
    print(f"  {st}: " + ", ".join(f"{c}={int(D[(c, st)])}m" for c in served))
