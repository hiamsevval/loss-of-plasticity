"""Aggregate three independent Online Permuted MNIST BP runs.
Run from the repository root: python -m experiments.analyze_backprop
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-dir', type=Path, default=Path('results'))
    p.add_argument('--output-dir', type=Path, default=Path('figures/bp_analysis'))
    p.add_argument('--tasks', type=int, default=150)
    p.add_argument('--block-size', type=int, default=10)
    p.add_argument('--files', type=Path, nargs=3, default=None,
                   help='Optional CSV paths in seed order 42, 43, 44')
    args = p.parse_args()
    seeds = (42, 43, 44)
    if args.block_size < 1 or args.tasks < 2 * args.block_size:
        raise ValueError('Need at least two complete blocks.')
    files = args.files or [args.results_dir / f'bp_tasks{args.tasks}_samples60000_width2000_layers3_lr0.003_batch1_seed{s}_cuda' / 'task_results.csv' for s in seeds]
    runs = []
    for s, path in zip(seeds, files):
        df = pd.read_csv(path)
        if df.task.tolist() != list(range(1, args.tasks + 1)):
            raise ValueError(f'Incomplete or unordered tasks: {path}')
        if df.isna().any().any() or not np.isfinite(df.select_dtypes(include='number')).all().all():
            raise ValueError(f'Missing or nonfinite values: {path}')
        if not ((df.samples == 60000) & (df.updates == 60000)).all():
            raise ValueError(f'Unexpected sample/update counts: {path}')
        if not df.accuracy.between(0, 100).all() or (df.loss < 0).any():
            raise ValueError(f'Invalid metrics: {path}')
        runs.append(df.assign(seed=s))
    data = pd.concat(runs, ignore_index=True)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    data.to_csv(out / 'all_runs.csv', index=False)
    per_task = data.groupby('task').agg(accuracy_mean=('accuracy','mean'), accuracy_sd=('accuracy','std'), loss_mean=('loss','mean'), loss_sd=('loss','std'))
    per_task['accuracy_sem'] = per_task.accuracy_sd / np.sqrt(len(seeds))
    per_task.to_csv(out / 'per_task_statistics.csv')
    blocks = data.assign(block=(data.task-1)//args.block_size).groupby(['seed','block']).agg(task=('task','max'),accuracy=('accuracy','mean'),loss=('loss','mean')).reset_index()
    stats = blocks.groupby('task').agg(accuracy_mean=('accuracy','mean'),accuracy_sd=('accuracy','std'),loss_mean=('loss','mean'),loss_sd=('loss','std'))
    stats['accuracy_sem'] = stats.accuracy_sd / np.sqrt(len(seeds))
    stats.to_csv(out / 'block_statistics.csv')
    rows=[]
    for d in runs:
        k=args.block_size
        rows.append(dict(seed=int(d.seed.iloc[0]),mean_accuracy=d.accuracy.mean(),first_block_accuracy=d.accuracy.iloc[:k].mean(),last_block_accuracy=d.accuracy.iloc[-k:].mean(),second_block_accuracy=d.accuracy.iloc[k:2*k].mean(),last_minus_first_pp=d.accuracy.iloc[-k:].mean()-d.accuracy.iloc[:k].mean(),last_minus_second_pp=d.accuracy.iloc[-k:].mean()-d.accuracy.iloc[k:2*k].mean(),first_block_loss=d.loss.iloc[:k].mean(),last_block_loss=d.loss.iloc[-k:].mean(),task_training_seconds=d.duration_seconds.sum()))
    summary=pd.DataFrame(rows)
    summary.to_csv(out / 'seed_summary.csv',index=False)
    print(summary.to_string(index=False))
    for metric, ylabel in [('accuracy','Online accuracy (%)'),('loss','Cross-entropy loss')]:
        fig, ax = plt.subplots(figsize=(8,4.6),layout='constrained')
        for s, d in blocks.groupby('seed'):
            ax.plot(d.task,d[metric],alpha=.4,lw=1,label=f'Seed {s}')
        x=stats.index.to_numpy(); y=stats[f'{metric}_mean'].to_numpy(); sd=stats[f'{metric}_sd'].to_numpy()
        line,=ax.plot(x,y,lw=2.3,label='Mean of 3 seeds')
        ax.fill_between(x,y-sd,y+sd,alpha=.18,color=line.get_color(),label='±1 SD')
        ax.set(xlabel=f'Task (end of {args.block_size}-task block)',ylabel=ylabel,title='Online Permuted MNIST — Standard BP')
        ax.grid(alpha=.2); ax.legend(frameon=False)
        fig.savefig(out / f'bp_{metric}.png',dpi=300)
        plt.close(fig)
    print(f'Saved analysis to {out}')

if __name__ == '__main__':
    main()
