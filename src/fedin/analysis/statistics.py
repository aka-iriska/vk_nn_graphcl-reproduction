"""Summarize existing CSV files without loading PyTorch or fitting any model."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

CORE = ('c0', 'c1', 'c2', 'c2a', 'c3', 'c4', 'c5', 'c5_uniform', 'c5_random', 'c7', 'd1', 'd2', 'd3', 'd4')
DATASETS = ('PROTEINS', 'NCI1')
SEEDS = tuple(range(5))
EXTRA_COMPARISONS = (('c2a', 'c1'), ('c2', 'c2a'), ('c5', 'c1'), ('c5_uniform', 'c1'), ('c5_random', 'c1'), ('c5', 'c5_uniform'), ('c5', 'c5_random'))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_rows(root, variants, filename, metric):
    result = {}
    for variant in variants:
        path = root / variant / filename
        with path.open(encoding='utf-8', newline='') as f:
            for row in csv.DictReader(f):
                key = (row['variant'], row['dataset'], int(row['seed']), int(row['epoch']))
                value = float(row[metric])
                if key[0] != variant or key in result or not np.isfinite(value):
                    raise ValueError(f'Invalid or duplicate row in {path}: {key}')
                if metric == 'accuracy' and not 0 <= value <= 1:
                    raise ValueError(f'Accuracy outside [0,1]: {key}')
                result[key] = value
    return result


def paired_summary(a, b):
    delta = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(delta)
    if n < 2:
        raise ValueError('At least two matched seeds required')
    mean = float(delta.mean())
    sd = float(delta.std(ddof=1))
    half = float(t.ppf(.975, n - 1) * sd / np.sqrt(n))
    return dict(n=n, delta_pp=mean, paired_sd_pp=sd, ci95_low_pp=mean-half,
                ci95_high_pp=mean+half, wins=int((delta > 1e-10).sum()),
                ties=int((abs(delta) <= 1e-10).sum()), losses=int((delta < -1e-10).sum()))


def save(fig, path):
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def analyze(root, out, variants=CORE, datasets=DATASETS, seeds=SEEDS, epochs=20):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if 'c0' not in variants:
        raise ValueError('c0 baseline is required')
    a = read_rows(root, variants, 'results.csv', 'accuracy')
    l = read_rows(root, variants, 'losses.csv', 'loss')
    expected = [(v, d, s) for v in variants for d in datasets for s in seeds]
    for v, d, s in expected:
        if (v, d, s, epochs) not in a:
            raise ValueError(f'Missing final accuracy: {(v,d,s)}')
        if any((v,d,s,e) not in l for e in range(1, epochs+1)):
            raise ValueError(f'Missing loss epochs: {(v,d,s)}')
        path = root/v/d/f'seed_{s}'/'config.json'
        cfg = json.loads(path.read_text(encoding='utf-8'))['config']
        if (cfg['dataset'], cfg['seed'], cfg['epochs']) != (d,s,epochs):
            raise ValueError(f'Inconsistent manifest: {path}')
    configs = []
    for v,d,s in expected:
        meta = json.loads((root/v/d/f'seed_{s}'/'config.json').read_text(encoding='utf-8'))
        configs.append({k:val for k,val in meta['config'].items() if k not in ('dataset','seed','temperature')})
    if any(c != configs[0] for c in configs):
        raise ValueError('Training configs differ beyond dataset, seed, temperature')
    values = {(v,d): np.array([100*a[v,d,s,epochs] for s in seeds]) for v in variants for d in datasets}
    summary, paired, per_seed, curves = [], [], [], []
    for d in datasets:
        for v in variants:
            x, base = values[v,d], values['c0',d]
            summary.append(dict(dataset=d, variant=v, n=len(x), accuracy_mean_pct=float(x.mean()),
                                accuracy_sd_pct=float(x.std(ddof=1)), delta_vs_c0_pp=float((x-base).mean())))
            for s, acc, baseline in zip(seeds, x, base):
                per_seed.append(dict(dataset=d, variant=v, seed=s, accuracy_pct=acc, delta_vs_c0_pp=acc-baseline))
            for e in range(1, epochs+1):
                y = np.array([l[v,d,s,e] for s in seeds])
                curves.append(dict(dataset=d, variant=v, epoch=e, loss_mean=float(y.mean()), loss_sd=float(y.std(ddof=1))))
        for v, ref in [(v,'c0') for v in variants if v!='c0'] + list(EXTRA_COMPARISONS):
            if v in variants and ref in variants:
                paired.append(dict(dataset=d, variant=v, reference=ref, **paired_summary(values[v,d],values[ref,d])))
    write_csv(out/'accuracy_summary.csv', summary)
    write_csv(out/'paired_comparisons.csv', paired)
    write_csv(out/'accuracy_per_seed.csv', per_seed)
    write_csv(out/'loss_summary.csv', curves)
    STAGES=[]
    stages=[]
    for v in variants:
        for d in datasets:
            for e in sorted({k[3] for k in a if k[:2]==(v,d)}):
                available=[100*a[v,d,s,e] for s in seeds if (v,d,s,e) in a]
                if available:
                    stages.append(dict(dataset=d,variant=v,epoch=e,n=len(available),accuracy_mean_pct=float(np.mean(available)),accuracy_sd_pct=float(np.std(available,ddof=1)) if len(available)>1 else ''))
    write_csv(out/'accuracy_by_epoch.csv', stages)
    for d in datasets:
        fig, ax=plt.subplots(figsize=(8,6))
        means=[values[v,d].mean() for v in variants]
        sd=[values[v,d].std(ddof=1) for v in variants]
        ax.errorbar(means, range(len(variants)), xerr=sd, fmt='o', capsize=3, color='#245a91')
        ax.axvline(means[variants.index('c0')],ls='--',color='0.5',label='C0 mean')
        ax.set(yticks=range(len(variants)),yticklabels=[v.upper() for v in variants],xlabel='Accuracy (%) · mean ± sample SD',title=f'{d}: final accuracy, {len(seeds)} seeds')
        ax.invert_yaxis(); ax.grid(axis='x',alpha=.2); ax.legend(loc='lower right')
        save(fig,out/f'accuracy_{d}.png')
        p=[r for r in paired if r['dataset']==d and r['reference']=='c0']
        fig,ax=plt.subplots(figsize=(8,6))
        y=np.arange(len(p)); m=np.array([r['delta_pp'] for r in p]); lo=np.array([r['ci95_low_pp'] for r in p]); hi=np.array([r['ci95_high_pp'] for r in p]);
        ax.errorbar(m,y,xerr=[m-lo,hi-m],fmt='o',capsize=3,color='#245a91'); ax.axvline(0,color='0.5',ls='--')
        ax.set(yticks=y,yticklabels=[r['variant'].upper() for r in p],xlabel='Paired accuracy difference (percentage points)',title=f'{d}: difference vs C0 (exploratory 95% t intervals)')
        ax.invert_yaxis(); ax.grid(axis='x',alpha=.2); save(fig,out/f'paired_{d}.png')
        fig,axes=plt.subplots((len(variants)+3)//4,4,figsize=(12,8),squeeze=False,layout='constrained')
        x=np.arange(1,epochs+1)
        for v,ax in zip(variants,axes.flat):
            ys=np.array([[l[v,d,s,e] for e in x] for s in seeds]); m=ys.mean(axis=0); sd=ys.std(axis=0,ddof=1)
            ax.plot(x,m,color='#245a91'); ax.fill_between(x,m-sd,m+sd,color='#245a91',alpha=.18); ax.set_title(v.upper()); ax.grid(alpha=.2); ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
        for ax in list(axes.flat)[len(variants):]: ax.axis('off')
        fig.suptitle(f'{d}: loss within each objective (independent y scales)')
        save(fig,out/f'loss_{d}.png')
    lines=['# Fedin: анализ результатов C/D','',f'Проверено {len(expected)} финальных запусков и {len(expected)*epochs} значений loss. Среднее и выборочное SD по {len(seeds)} seed.','', '## Финальная accuracy','', '| Метод | '+' | '.join(datasets)+' |','|---|'+'---:|'*len(datasets)]
    for v in variants:
        lines.append('| '+v.upper()+' | '+' | '.join(f'{values[v,d].mean():.2f} ± {values[v,d].std(ddof=1):.2f}%' for d in datasets)+' |')
    lines.extend(['','## Парные сравнения','', 'Разницы вычислены по совпадающим seed в процентных пунктах. 95% t-интервалы — описательные, без поправки на множественные сравнения; при пяти seed и перекрывающихся данных не доказывают превосходство.','', '| Датасет | Метод | Контроль | Δ, п.п. | 95% интервал | Побед / 5 |','|---|---|---|---:|---|---:|'])
    for r in paired:
        lines.append(f"| {r['dataset']} | {r['variant']} | {r['reference']} | {r['delta_pp']:+.3f} | [{r['ci95_low_pp']:+.3f}; {r['ci95_high_pp']:+.3f}] | {r['wins']} / {r['n']} |")
    lines.extend(['','## Ограничения','', '- Предобучение на всех графах, SVM — nested CV; это не строго inductive evaluation.', '- Для поздних вариантов промежуточная SVM отключена. Сравнение всех методов выполняется на эпохе 20.', '- Loss разных целей и температур имеет разный масштаб; сравниваем динамику внутри метода, не абсолютные уровни между целями.', '- Выбор лучшего метода по этим результатам является exploratory; независимого подтверждения нет.', '- Геометрические метрики и t-SNE требуют локальных model.pt и не рассчитаны по CSV.'])
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(f'Validated {len(expected)} runs, {len(expected)*epochs} loss values. Reports: {out}')
    return summary, paired
