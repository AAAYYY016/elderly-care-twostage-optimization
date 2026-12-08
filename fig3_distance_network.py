# -*- coding: utf-8 -*-
import os
import sys
import glob
import warnings
import numpy as np
import pandas as pd
import matplotlib

_is_headless = (
    sys.platform.startswith('linux')
    and not os.environ.get('DISPLAY')
    and not os.environ.get('WAYLAND_DISPLAY')
)
if _is_headless:
    matplotlib.use('Agg', force=True)
else:
    for _backend in ('TkAgg', 'QtAgg', 'Qt5Agg'):
        try:
            matplotlib.use(_backend, force=True)
            break
        except Exception:
            continue
    else:
        matplotlib.use('Agg', force=True)

warnings.filterwarnings('ignore', message=r'.*does not have a glyph for.*')

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.path import Path
import matplotlib.patches as patches
import matplotlib.lines as mlines

for _f_path in glob.glob('/usr/share/fonts/**/*CJK*', recursive=True):
    if os.path.isfile(_f_path):
        try:
            fm.fontManager.addfont(_f_path)
        except Exception:
            pass

plt.rcParams['font.sans-serif'] = [
    'Arial', 'Helvetica', 'DejaVu Sans', 'Microsoft YaHei', 'SimHei'
]
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['mathtext.fontset'] = 'dejavusans'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
EXCEL_PATH = os.path.join(CURRENT_DIR, "distance_matrix.xlsx")


def load_distance_matrix(excel_path: str):
    if os.path.exists(excel_path):
        df_raw = pd.read_excel(excel_path, header=1)
        comm_names = df_raw.iloc[:, 0].astype(str).str.strip().tolist()
        dist_mat = df_raw.iloc[:, 1:11].to_numpy(dtype=float)
        return comm_names, dist_mat
    comm_names = list("ABCDEFGHIJ")
    dist_mat = np.array([
        [   0,  600, 1200,  900, 1500, 1800, 1300,  700, 1100,  500],
        [ 600,    0,  800,  500, 1100, 1400,  900,  400,  700,  300],
        [1200,  800,    0,  700,  600,  900,  500,  900,  600,  700],
        [ 900,  500,  700,    0,  800, 1100,  600,  300,  500,  400],
        [1500, 1100,  600,  800,    0,  500,  400, 1000,  500,  800],
        [1800, 1400,  900, 1100,  500,    0,  500, 1200,  700, 1100],
        [1300,  900,  500,  600,  400,  500,    0,  800,  400,  600],
        [ 700,  400,  900,  300, 1000, 1200,  800,    0,  600,  300],
        [1100,  700,  600,  500,  500,  700,  400,  600,    0,  400],
        [ 500,  300,  700,  400,  800, 1100,  600,  300,  400,    0]
    ], dtype=float)
    return comm_names, dist_mat


def plot_circular_chord(comm_names: list, dist_mat: np.ndarray, out_path: str) -> str:
    n = len(comm_names)
    fig, ax = plt.subplots(figsize=(8.4, 9.6))
    try:
        if fig.canvas.manager is not None:
            fig.canvas.manager.set_window_title(
                'Fig. 3  Circular chord network of inter-community distances'
            )
    except Exception:
        pass
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    fig.subplots_adjust(left=0.04, right=0.96, top=0.97, bottom=0.27)

    outer_ring = patches.Circle((0, 0), radius=1.0, fill=False, edgecolor='#E2E8F0',
                                linestyle=':', linewidth=1.2, zorder=1)
    ax.add_patch(outer_ring)

    angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, n, endpoint=False)
    radius = 1.0
    circle_coords = np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])

    for i in range(n):
        for j in range(i + 1, n):
            d = dist_mat[i, j]
            p1 = circle_coords[i]
            p2 = circle_coords[j]
            ctrl = np.array([0.0, 0.0])
            path = Path([p1, ctrl, p2], [Path.MOVETO, Path.CURVE3, Path.CURVE3])

            if d > 1000:
                ax.add_patch(patches.PathPatch(path, facecolor='none', edgecolor='#E2E8F0',
                                               lw=0.8, linestyle=':', alpha=0.50, zorder=1))
            elif d > 700:
                ax.add_patch(patches.PathPatch(path, facecolor='none', edgecolor='#CBD5E1',
                                               lw=1.1, linestyle='--', alpha=0.60, zorder=2))
            elif d > 500:
                ax.add_patch(patches.PathPatch(path, facecolor='none', edgecolor='#64748B',
                                               lw=1.6, linestyle='-', alpha=0.65, zorder=3))
            elif d > 300:
                ax.add_patch(patches.PathPatch(path, facecolor='none', edgecolor='#0EA5E9',
                                               lw=2.5, linestyle='-', alpha=0.84, zorder=4))
            else:
                ax.add_patch(patches.PathPatch(path, facecolor='none', edgecolor='#1D4ED8',
                                               lw=3.6, linestyle='-', alpha=0.95, zorder=5))

    for i in range(n):
        cx, cy = circle_coords[i]
        ax.scatter([cx], [cy], color='#DBEAFE', s=1450, edgecolors='none', zorder=6)
        ax.scatter([cx], [cy], color='#1E3A8A', s=950, edgecolors='white', linewidths=2.5, zorder=7)
        ax.text(cx, cy, comm_names[i], fontsize=18, fontweight='bold', color='white',
                ha='center', va='center', zorder=8)

    leg_handles = [
        mlines.Line2D([], [], color='#1D4ED8', lw=3.8,
                      label=r'Nearest-neighbour distance ($d_{ij} = 300\,\mathrm{m}$)'),
        mlines.Line2D([], [], color='#0EA5E9', lw=2.8,
                      label=r'Close distance ($400\,\mathrm{m} \leq d_{ij} \leq 500\,\mathrm{m}$)'),
        mlines.Line2D([], [], color='#64748B', lw=2.0,
                      label=r'Medium distance ($600\,\mathrm{m} \leq d_{ij} \leq 700\,\mathrm{m}$)'),
        mlines.Line2D([], [], color='#CBD5E1', lw=1.8, linestyle='--',
                      label=r'Long distance ($800\,\mathrm{m} \leq d_{ij} \leq 1000\,\mathrm{m}$)'),
        mlines.Line2D([], [], color='#E2E8F0', lw=1.6, linestyle=':',
                      label=r'Remote inter-zone link ($d_{ij} > 1000\,\mathrm{m}$)'),
    ]
    leg = ax.legend(
        handles=leg_handles, loc='upper center', bbox_to_anchor=(0.5, -0.02),
        ncol=2, fontsize=12.5, frameon=True, facecolor='#FAFCFF', edgecolor='#CBD5E1',
        title='Chord legend for inter-community distance (unit: m)', title_fontsize=13.5,
        columnspacing=1.1, handlelength=2.3, handletextpad=0.6, labelspacing=0.65, borderpad=0.6
    )
    leg.get_title().set_fontweight('bold')

    ax.set_xlim(-1.16, 1.16)
    ax.set_ylim(-1.16, 1.16)
    ax.set_aspect('equal')
    ax.axis('off')

    svg_path = os.path.splitext(out_path)[0] + '.svg'
    fig.savefig(svg_path, format='svg', bbox_inches='tight')
    plt.close(fig)
    return svg_path


def main():
    comm_names, dist_mat = load_distance_matrix(EXCEL_PATH)
    fig_path = os.path.join(CURRENT_DIR, "Fig3_Community_Circular_Distance_Network.svg")
    svg_path = plot_circular_chord(comm_names, dist_mat, fig_path)
    print("SVG:", svg_path)


if __name__ == "__main__":
    main()
