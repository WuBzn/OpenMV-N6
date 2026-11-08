import csv
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter

root = Path.cwd()
source = root / '.codex-build/tracker-slide/road_0009_1108_raw_vs_kf.csv'
track_id = os.environ.get('TRACK_ID','42')
output_dir = Path(os.environ['OUTPUT_DIR']) if os.environ.get('OUTPUT_DIR') else root / 'analysis/kf_compare/1108_tracker_figures'
output_dir.mkdir(parents=True, exist_ok=True)
with source.open(encoding='utf-8', newline='') as handle:
    rows = [row for row in csv.DictReader(handle) if row['track_id'] == track_id]
matched = [row for row in rows if row['matched'] == '1']
if len(matched) < 50:
    raise RuntimeError(f'Too few paired measurements: {len(matched)}')

def measure(row, prefix, metric):
    x = float(row[f'{prefix}_x'])
    y = float(row[f'{prefix}_y'])
    w = float(row[f'{prefix}_w'])
    h = float(row[f'{prefix}_h'])
    return {'x': x + w/2, 'y': y + h/2, 'area': w*h}[metric]

plt.rcParams.update({
    'font.family':'DejaVu Sans',
    'font.size':12,
    'axes.titlesize':18,
    'axes.labelsize':13,
    'xtick.labelsize':11,
    'ytick.labelsize':11,
    'figure.facecolor':'white',
    'axes.facecolor':'white',
    'savefig.facecolor':'white',
})
specs = [
    ('x','Bounding-box center X','Center X (px)','center_x.png'),
    ('y','Bounding-box center Y','Center Y (px)','center_y.png'),
    ('area','Bounding-box area','Area (px²)','box_area.png'),
]
for metric, title, ylabel, filename in specs:
    fig, ax = plt.subplots(figsize=(11.5,5.0))
    raw_t = [float(row['source_time_s']) for row in matched]
    all_t = [float(row['source_time_s']) for row in rows]
    ax.scatter(raw_t, [measure(row,'raw',metric) for row in matched],
               s=17, color='#2864C8', alpha=0.70, linewidths=0,
               label='Raw YOLO', zorder=3)
    ax.plot(all_t, [measure(row,'kf',metric) for row in rows],
            color='#E34F59', linewidth=2.2, label='Kalman filter', zorder=2)
    ax.set_title(title, pad=14)
    ax.set_xlabel('Source video time (s)', labelpad=8)
    ax.set_ylabel(ylabel, labelpad=8)
    ax.set_xlim(min(all_t)-0.3,max(all_t)+0.3)
    values = [measure(row,'raw',metric) for row in matched] + [measure(row,'kf',metric) for row in rows]
    lower, upper = min(values), max(values)
    margin = max(1.0,(upper-lower)*0.08)
    ax.set_ylim(0 if metric == 'area' else lower-margin,upper+margin)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    if metric == 'area':
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value,_: f'{value:,.0f}'))
    ax.grid(color='#E5E7EB',linewidth=0.8)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['left','bottom']].set_color('#777777')
    ax.tick_params(colors='#444444')
    ax.legend(loc='upper left', frameon=True, facecolor='white',
              edgecolor='#D8D8D8', fontsize=11)
    fig.text(0.5,0.013,
             f'11/08 road_0009 · car ID {track_id} · offline replay with local .pt model',
             ha='center', color='#707070', fontsize=9.5)
    fig.tight_layout(rect=(0,0.035,1,1))
    path = output_dir/filename
    fig.savefig(path,dpi=200)
    plt.close(fig)
    print(path)
