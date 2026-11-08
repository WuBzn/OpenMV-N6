import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter

root = Path.cwd()
source = root / '.codex-build/tracker-slide/road_0009_1108_raw_vs_kf.csv'
output_dir = root / 'analysis/kf_compare/1108_tracker_figures'
with source.open(encoding='utf-8', newline='') as handle:
    all_rows = [r for r in csv.DictReader(handle) if r['track_id'] == '42']

def value(row, prefix, metric):
    x, y, w, h = (float(row[f'{prefix}_{item}']) for item in ('x','y','w','h'))
    return {'x':x+w/2, 'y':y+h/2, 'area':w*h}[metric]

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,
                     'axes.titlesize':18,'axes.labelsize':13,
                     'xtick.labelsize':11,'ytick.labelsize':11,
                     'figure.facecolor':'white','axes.facecolor':'white',
                     'savefig.facecolor':'white'})
specs = [
    ('x','Bounding-box center X','Center X (px)','center_x_zoom.png',44.5,47.5),
    ('y','Bounding-box center Y','Center Y (px)','center_y_zoom.png',47.5,50.5),
    ('area','Bounding-box area','Area (px²)','box_area_zoom.png',50.5,53.5),
]
for metric,title,ylabel,filename,start,end in specs:
    rows = [r for r in all_rows if start <= float(r['source_time_s']) <= end]
    matched = [r for r in rows if r['matched'] == '1']
    if len(matched) < 25:
        raise RuntimeError(f'Insufficient data for {metric}: {len(matched)}')
    fig,ax = plt.subplots(figsize=(11.5,5.0))
    ax.scatter([float(r['source_time_s']) for r in matched],
               [value(r,'raw',metric) for r in matched],
               s=26,color='#2864C8',alpha=0.78,linewidths=0,
               label='Raw YOLO',zorder=3)
    ax.plot([float(r['source_time_s']) for r in rows],
            [value(r,'kf',metric) for r in rows],
            color='#E34F59',linewidth=2.4,label='Kalman filter',zorder=2)
    measurements = [value(r,'raw',metric) for r in matched] + [value(r,'kf',metric) for r in rows]
    minimum,maximum = min(measurements),max(measurements)
    margin = max((maximum-minimum)*0.16,0.7 if metric!='area' else 100)
    ax.set_xlim(start,end)
    ax.set_ylim(minimum-margin,maximum+margin)
    ax.set_title(f'{title}  |  {start:g}–{end:g} s',pad=14)
    ax.set_xlabel('Source video time (s)',labelpad=8)
    ax.set_ylabel(ylabel,labelpad=8)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    if metric=='area':
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f'{v:,.0f}'))
    ax.grid(color='#E5E7EB',linewidth=0.8)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['left','bottom']].set_color('#777777')
    ax.tick_params(colors='#444444')
    ax.legend(loc='upper left',frameon=True,facecolor='white',edgecolor='#D8D8D8',fontsize=11)
    fig.text(0.5,0.013,'11/08 road_0009 · car ID 42 · offline replay with local .pt model',
             ha='center',color='#707070',fontsize=9.5)
    fig.tight_layout(rect=(0,0.035,1,1))
    out = output_dir/filename
    fig.savefig(out,dpi=200)
    plt.close(fig)
    print(out)
