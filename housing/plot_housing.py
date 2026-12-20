import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter


folder = Path(__file__).resolve().parents[1] / 'artifacts/predictive'
with (folder / 'results.csv').open(newline='') as stream:
    rows = [row for row in csv.DictReader(stream) if row['dataset'] == 'housing']

plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 8, 'pdf.fonttype': 42,
                     'mathtext.fontset': 'dejavuserif', 'axes.linewidth': 0.6})
figure, axes = plt.subplots(1, 2, figsize=(3.5, 1.76))
figure.subplots_adjust(left=0.112, right=0.982, bottom=0.30, top=0.80, wspace=0.43)
trees = [20, 40, 60, 80, 100]
for axis, metric, ticks, label in zip(axes, ['mse', 'r2'],
        [[0.29, 0.31, 0.33, 0.35, 0.37], [0.72, 0.74, 0.76, 0.78]],
        ['(a) MSE', r'(b) $R^2$']):
    for name, color, marker, style, size in [('XGBoost', '#17598D', 'o', '-', 5.1),
                                             ('XGB-MPC', '#C24811', '^', '--', 3.2)]:
        points = sorted((int(row['trees']), float(row[metric])) for row in rows if row['model'] == name)
        if [count for count, value in points] != trees:
            raise ValueError(f'Unexpected checkpoints for {name}')
        axis.plot(trees, [value for count, value in points], label=name, marker=marker,
                  color=color, ls=style, lw=1, ms=size, mew=0.8,
                  mfc='white' if marker == 'o' else color)
    axis.set_xticks(trees)
    axis.set_yticks(ticks)
    axis.set_xlim(13, 109)
    axis.set_ylim(ticks[0]-0.005, ticks[-1]+0.005)
    axis.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    axis.set_xlabel('Number of trees', labelpad=1.5)
    axis.tick_params(length=2, width=0.6, pad=1.5, labelsize=7.2)
    axis.grid(axis='y', lw=0.4, color='#CDCED0')
    axis.set_axisbelow(True)
    axis.text(0.5, -0.49, label, ha='center', va='center', transform=axis.transAxes)
figure.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=2,
              frameon=False, handlelength=2.6, handletextpad=0.6, columnspacing=1.6)
figure.savefig(folder.parent / 'paper_housing_regression.pdf', metadata={'CreationDate': None})
