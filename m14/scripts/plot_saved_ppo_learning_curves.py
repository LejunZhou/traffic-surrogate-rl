"""Plot archived PPO Monitor logs without retraining or using final test results.

Training episodes are actual logged episodes, including work later lost during
checkpoint rollback. Only the 1200-episode SUMO directories are used: they already
contain copied 1000-episode histories. Clocks restart per process, so cumulative
logged process time sums session durations, excluding between-session downtime.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

METHODS = ['Surrogate-PPO', 'SUMO-PPO', 'CTM-PPO']
COLORS = ['#2369BD', '#E27632', '#169C80']


def session_order(path):
    match = re.search(r'_part(\d+)', path.stem)
    return int(match.group(1)) if match else 100000


def stage_order(path):
    return int(re.search(r'(\d+)$', path.name).group(1)) if re.search(r'(\d+)$', path.name) else 1


def run_dirs(root, method, seed):
    if method == 'Surrogate-PPO':
        return sorted((root / f'm14_ramp60/runs/aggregation/m14_s{seed}').glob('ppo_r*'), key=stage_order)
    if method == 'SUMO-PPO':
        return [root / f'm14_ramp60/runs/study/m14/direct_ppo_1200ee_s{seed}']
    base = root / 'm14_ctm_baseline/m14/runs'
    parent = sorted((base / f'ctm_baseline/seed_{seed}').glob('ppo_r*'), key=stage_order)
    ext = 'ctm_ppo_extended_1700k' + (f'_s{seed}' if seed else '')
    return parent + sorted((base / ext / f'seed_{seed}').glob('ppo_extra*'), key=stage_order)


def load_series(root, method, seed, min_periods=100):
    total_ep = 0
    total_s = 0.0
    segments = []
    all_rows = []
    for stage_index, run in enumerate(run_dirs(root, method, seed)):
        assert run.is_dir(), run
        monitors = sorted(run.glob('monitor*.csv'), key=session_order)
        assert monitors, run
        for path in monitors:
            with path.open() as f:
                header = f.readline()
                assert header.startswith('#'), path
                metadata = json.loads(header[1:])
                rows = list(csv.DictReader(f))
            if not rows:
                continue
            returns = np.array([float(r['r']) for r in rows])
            lengths = np.array([int(r['l']) for r in rows])
            times = np.array([float(r['t']) for r in rows])
            assert np.isfinite(returns).all() and np.isfinite(times).all(), path
            assert (lengths == 120).all() and (np.diff(times) >= 0).all(), path
            progress = path.with_name(path.name.replace('monitor', 'progress'))
            elapsed = []
            if progress.is_file():
                for row in csv.DictReader(progress.open()):
                    if row.get('time/time_elapsed'):
                        elapsed.append(float(row['time/time_elapsed']))
            duration = max(float(times[-1]), max(elapsed, default=0.0))
            # Recompute a trailing average from raw Monitor returns. Restart the
            # window at a stage/resume boundary; do not blend different models.
            window = 100
            smooth = np.full(len(returns), np.nan)
            sums = np.r_[0., np.cumsum(returns)]
            ends = np.arange(1, len(returns)+1)
            starts = np.maximum(0, ends-window)
            counts = ends-starts
            valid = counts >= min_periods
            smooth[valid] = (sums[ends[valid]]-sums[starts[valid]])/counts[valid]
            x_ep = total_ep + np.arange(1, len(rows)+1)
            x_s = total_s + times
            segment = dict(method=method, seed=seed, stage=run.name,
                           stage_index=stage_index, session=path.name,
                           source=str(path.relative_to(root)), n=len(rows),
                           episode_start=total_ep+1, episode_end=total_ep+len(rows),
                           time_start_s=total_s, time_end_s=total_s+duration,
                           duration_s=duration, monitor_t_start=metadata.get('t_start'),
                           sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           x_ep=x_ep, x_h=x_s/3600., y=smooth)
            segments.append(segment)
            for i, row in enumerate(rows):
                all_rows.append(dict(method=method, seed=seed, stage=run.name,
                    session=path.name, source=segment['source'],
                    episode=int(x_ep[i]), logged_process_s=float(x_s[i]),
                    episode_return=float(returns[i]),
                    return_ma100=float(smooth[i]) if np.isfinite(smooth[i]) else ''))
            total_ep += len(rows)
            total_s += duration
    return segments, all_rows, dict(method=method, seed=seed,
        logged_training_episodes=total_ep, logged_process_hours=total_s/3600.,
        sessions=len(segments), stages=len(run_dirs(root, method, seed)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('runs/ppo_learning_curves_20261009/logs'))
    parser.add_argument('--out', type=Path, default=Path('_progress/figures/ppo_learning_curves_20261009'))
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    parser.add_argument('--seeds', nargs='+', type=int, choices=range(3), default=list(range(3)))
    parser.add_argument('--no-footer', action='store_true')
    parser.add_argument('--training-tts', action='store_true',
                        help='Plot negative return as TTS; requires TTS reward with scale 1 and no terminal penalty.')
    parser.add_argument('--min-periods', type=int, choices=range(1,101), default=100,
                        help='Minimum episodes for the trailing average; 1 displays every saved episode.')
    parser.add_argument('--surrogate-max-episodes', type=int, default=None,
                        help='Display Surrogate-PPO only through this episode in both panels.')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    all_segments, records, summary = [], [], []
    for method in args.methods:
        for seed in args.seeds:
            if args.training_tts:
                import yaml
                for run in run_dirs(args.input, method, seed):
                    reward = yaml.safe_load((run/'config.yaml').read_text())['env']['reward']
                    assert reward['form'] == 'tts' and reward['tts_scale'] == 1 and reward.get('terminal_queue_weight',0) == 0, run
            segments, rows, stats = load_series(args.input, method, seed, args.min_periods)
            all_segments.extend(segments); records.extend(rows); summary.append(stats)
    assert len(summary) == len(args.seeds) * len(args.methods)
    with (args.out/'training_curve_data.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    provenance = [{k:v for k,v in s.items() if k not in ('x_ep','x_h','y')} for s in all_segments]
    (args.out/'curve_provenance.json').write_text(json.dumps(dict(summary=summary, segments=provenance,
        display_surrogate_max_episodes=args.surrogate_max_episodes,
        smoothing_window=100, smoothing_min_periods=args.min_periods,
        display_metric='negative_return_as_training_tts' if args.training_tts else 'return'), indent=2)+'\n')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
        'axes.spines.right':False,'axes.edgecolor':'#999999','axes.labelcolor':'#333333',
        'xtick.color':'#555555','ytick.color':'#555555','savefig.facecolor':'white'})
    fig, axes = plt.subplots(len(args.methods),2,figsize=(12.8,2.7*len(args.methods)+1.9),sharey='row',squeeze=False)
    for row, method in enumerate(args.methods):
        for col, key in enumerate(['x_ep','x_h']):
            ax = axes[row,col]
            for seed in args.seeds:
                ss = [s for s in all_segments if s['method']==method and s['seed']==seed]
                for segment in ss:
                    visible = np.isfinite(segment['y'])
                    if method == 'Surrogate-PPO' and args.surrogate_max_episodes is not None:
                        visible &= segment['x_ep'] <= args.surrogate_max_episodes
                    good = np.flatnonzero(visible)
                    if not len(good): continue
                    # Draw endpoints and a regular subset; smoothing itself uses
                    # all raw episodes, not this display-only downsampling.
                    use = np.unique(np.r_[good[::max(1,len(good)//1200)],good[-1]])
                    plot_y = -segment['y'] if args.training_tts else segment['y']
                    ax.plot(segment[key][use], plot_y[use], color=COLORS[seed], lw=1.35, alpha=.9)
                    if segment['stage_index'] or segment['session'] != 'monitor.csv':
                        ax.plot(segment[key][good[0]], plot_y[good[0]], marker='o', ms=3.7,
                                mec=COLORS[seed], mfc='white', mew=.9)
                ax.plot([],[],color=COLORS[seed],lw=2,label=f'Seed {seed}')
            ax.grid(axis='both',alpha=.2,lw=.6)
            ax.set_xlim(left=0)
            if method == 'Surrogate-PPO' and col == 0 and args.surrogate_max_episodes is not None:
                ax.set_xlim(right=args.surrogate_max_episodes)
            ax.set_title(method + ('  •  training in DeepONet' if method=='Surrogate-PPO' else
                                  '  •  training in SUMO' if method=='SUMO-PPO' else '  •  training in CTM + extension'),
                         loc='left',fontsize=11,fontweight='bold',pad=9)
            ax.set_xlabel('Logged PPO training episodes' if col==0 else 'Logged PPO process time (hours)')
            if col==0:
                ax.set_ylabel('Training TTS' if args.training_tts else 'Training return\n' + ('Trailing mean (up to 100 episodes) ↑' if args.min_periods < 100 else '100-episode trailing mean ↑'))
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v/1000:g}k' if v>=1000 else f'{v:g}'))
            if row==0 and col==1: ax.legend(loc='upper right' if args.training_tts else 'lower right',ncol=len(args.seeds),fontsize=9)
            if method=='CTM-PPO' and col==0:
                ax.axvline(7680,color='#666666',ls='--',lw=.9,alpha=.6)
                ax.text(7820,.97,'Extension from selected parent',transform=ax.get_xaxis_transform(),
                        va='top',fontsize=8,color='#555555')
    fig.suptitle('PPO learning curves: episodes and time',x=.08,ha='left',fontsize=18,fontweight='bold',y=.982)
    seed_label = 'all three seeds' if args.seeds == [0,1,2] else 'seeds ' + ', '.join(map(str,args.seeds))
    fig.text(.08,.928 if len(args.methods)==2 else .95,f'Actual saved training logs • {seed_label} • no new training or test evaluation',fontsize=10.5,color='#555555')
    fig.subplots_adjust(left=.08,right=.98,top=.865 if len(args.methods)==2 else .895,
                        bottom=.09 if args.no_footer else (.16 if len(args.methods)==2 else .12),hspace=.49,wspace=.16)
    boundary_note = 'Lines break at round/resume boundaries.'
    if 'CTM-PPO' in args.methods:
        boundary_note += ' CTM extension resumes the selected parent, not the end of round 3.'
    if not args.no_footer:
        fig.text(.08,.067,'Each curve uses rewards from its own training environment; these are not SUMO test-TTS comparisons.',fontsize=9,color='#444444')
        fig.text(.08,.045,boundary_note,fontsize=9,color='#444444')
        fig.text(.08,.023,'Time excludes data generation, model fitting, external SUMO development and downtime; runtimes were not hardware matched.',fontsize=9,color='#444444')
    fig.savefig(args.out/'ppo_learning_curves.png',dpi=180)
    fig.savefig(args.out/'ppo_learning_curves.pdf')
    plt.close(fig)
    print(json.dumps(summary,indent=2))
    print('Artifacts:',args.out.resolve())

if __name__ == '__main__': main()
