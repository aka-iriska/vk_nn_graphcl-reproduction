"""R1–R3: evaluate saved models; no optimizer, SVM or training."""
import sys
from pathlib import Path
SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SRC))
import argparse
import json
from functools import partial

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.manifold import TSNE
from torch_geometric.loader import DataLoader

from fedin.analysis.metrics import alignment, uniformity, effective_rank
from fedin.analysis.statistics import write_csv, save, DATASETS, SEEDS, CORE
from fedin.projection import build_model
from utils.config import Config
from utils.method.augmentations import build_pool
from utils.pipeline.data import load_dataset
from utils.pipeline.train import prepare_run, set_seed, ViewDataset
from utils.method.views import original_views

SELECTED = ('c0', 'c5', 'c5_uniform', 'c7', 'd1', 'd3')


def forward(model, batch):
    h = model.encoder(batch.x,batch.edge_index,batch.batch,batch.num_graphs)
    return h.cpu().numpy(), model.head(h).cpu().numpy()


@torch.inference_mode()
def collect(model, clean_graphs, cfg, device, augmentation_seed):
    """The same ordered clean graphs and fixed original/augmented pairs for every model."""
    model.eval()
    clean_h, clean_z, labels = [], [], []
    for batch in DataLoader(clean_graphs,batch_size=cfg.batch_size,shuffle=False):
        batch = batch.to(device)
        h,z=forward(model,batch)
        clean_h.append(h); clean_z.append(z); labels.append(batch.y.cpu().numpy().reshape(-1))
    set_seed(augmentation_seed)
    aug_h,aug_z=[],[]
    pairs=ViewDataset(clean_graphs,build_pool(cfg),original_views)
    for first,second in DataLoader(pairs,batch_size=cfg.batch_size,shuffle=False):
        # Original first view is the same graph as in clean_graphs.
        if first.num_graphs != second.num_graphs:
            raise ValueError('Unmatched graph views')
        h,z=forward(model,second.to(device)); aug_h.append(h); aug_z.append(z)
    return (np.concatenate(clean_h),np.concatenate(clean_z),np.concatenate(aug_h),np.concatenate(aug_z),np.concatenate(labels))


def metrics_rows(embeddings, dataset, variant, seed, stage):
    h,z,ha,za,_=embeddings
    rows=[]
    for space,x,y in [('h',h,ha),('z',z,za)]:
        a,na=alignment(x,y); u,nu=uniformity(x)
        rank=effective_rank(x)
        rows.append(dict(dataset=dataset,variant=variant,seed=seed,stage=stage,space=space,
                         dim=x.shape[1],graphs=len(x),alignment=a,alignment_valid_pairs=na,
                         uniformity=u,uniformity_valid_graphs=nu,
                         zero_clean_fraction=1-nu/len(x),zero_or_invalid_pair_fraction=1-na/len(x),
                         effective_rank=rank,normalized_rank=rank/x.shape[1]))
    return rows


def tsne_plot(points, labels, indices, title, path):
    # Separate t-SNE fits; axes and inter-cluster distances are not comparable.
    x=points[indices].astype(np.float64)
    y=labels[indices]
    if len(x)<4 or np.allclose(x,x[:1]):
        print(f'Skipping degenerate t-SNE: {title}',flush=True)
        return
    coords=TSNE(n_components=2,perplexity=min(30,(len(x)-1)/3),random_state=42,
                init='pca',learning_rate='auto').fit_transform(x)
    fig,ax=plt.subplots(figsize=(6,5))
    for label in np.unique(y):
        mask=y==label
        ax.scatter(coords[mask,0],coords[mask,1],s=9,alpha=.65,label=f'Class {label}')
    ax.set(title=title,xticks=[],yticks=[]); ax.legend(loc='best',markerscale=1.5)
    save(fig,path)


def summarize(rows,out):
    keys=sorted({(r['dataset'],r['variant'],r['stage'],r['space']) for r in rows})
    summary=[]
    for dataset,variant,stage,space in keys:
        group=[r for r in rows if (r['dataset'],r['variant'],r['stage'],r['space'])==(dataset,variant,stage,space)]
        row=dict(dataset=dataset,variant=variant,stage=stage,space=space,n_seeds=len(group),dim=group[0]['dim'])
        for metric in ('alignment','uniformity','effective_rank','normalized_rank','zero_clean_fraction','zero_or_invalid_pair_fraction'):
            vals=np.array([r[metric] for r in group],dtype=float); vals=vals[np.isfinite(vals)]
            row[metric+'_n']=len(vals)
            row[metric+'_mean']=float(vals.mean()) if len(vals) else ''
            row[metric+'_sd']=float(vals.std(ddof=1)) if len(vals)>1 else ''
        summary.append(row)
    write_csv(out/'geometry_summary.csv',summary)
    for dataset in sorted({r['dataset'] for r in rows}):
        for space in ('h','z'):
            group=[r for r in summary if r['dataset']==dataset and r['space']==space]
            # Include both before and after points; all variants separately labeled.
            fig,axes=plt.subplots(1,2,figsize=(11,max(4,len(group)*.36)),layout='constrained')
            labels=[f"{r['variant'].upper()} {r['stage']}" for r in group]
            for ax,metric in zip(axes,('alignment','uniformity')):
                for i,r in enumerate(group):
                    if r[metric+'_mean']=='':continue
                    sd=r[metric+'_sd'] if r[metric+'_sd']!='' else 0
                    ax.errorbar(r[metric+'_mean'],i,xerr=sd,fmt='o',capsize=3,color='#245a91' if r['stage']=='after' else '#777777')
                ax.set(yticks=range(len(group)),yticklabels=labels,xlabel=metric.capitalize()+' (mean ± SD)',title=f'{dataset} · {space}')
                ax.invert_yaxis(); ax.grid(axis='x',alpha=.2)
            save(fig,out/f'geometry_{dataset}_{space}.png')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=SRC/'fedin'/'results')
    parser.add_argument('--out',type=Path,default=SRC/'fedin'/'analysis_results'/'geometry')
    parser.add_argument('--data',type=Path,default=SRC.parent/'data')
    parser.add_argument('--experiments',nargs='+',choices=CORE,default=list(SELECTED))
    parser.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS))
    parser.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS))
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--tsne-seed',type=int,default=0)
    parser.add_argument('--tsne-samples',type=int,default=1000)
    parser.add_argument('--no-tsne',action='store_true')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    variants=list(dict.fromkeys(args.experiments)); seeds=list(dict.fromkeys(args.seeds))
    if args.tsne_samples<4:parser.error('--tsne-samples >= 4')
    rows=[]
    # Fail before work if any checkpoint is missing.
    for d in args.datasets:
        for v in variants:
            for seed in seeds:
                folder=args.results/v/d/f'seed_{seed}'
                for filename in ('config.json','model.pt'):
                    if not (folder/filename).is_file():parser.error(f'Missing {folder/filename}')
    for d in args.datasets:
        graphs=load_dataset(d,args.data)
        indices=np.sort(np.random.default_rng(42).choice(len(graphs),size=min(len(graphs),args.tsne_samples),replace=False))
        for v in variants:
            for seed in seeds:
                folder=args.results/v/d/f'seed_{seed}'
                meta=json.loads((folder/'config.json').read_text(encoding='utf-8'))
                config=meta['config'].copy(); config['eval_epochs']=tuple(config['eval_epochs']); cfg=Config(**config)
                if (cfg.dataset,cfg.seed,meta['variant'])!=(d,seed,v):raise ValueError(f'Inconsistent manifest {folder}')
                # Identical initialization path to original experiment; exact bitwise match
                # requires the same versions/device as the training environment.
                run=prepare_run(cfg,graphs,args.device,build_model=partial(build_model,head=meta['head']))
                for stage in ('before','after'):
                    if stage=='after':
                        run.model.load_state_dict(torch.load(folder/'model.pt',map_location=args.device,weights_only=True),strict=True)
                    vectors=collect(run.model,run.eval_graphs,cfg,run.device,augmentation_seed=10000+seed)
                    rows.extend(metrics_rows(vectors,d,v,seed,stage))
                    if not args.no_tsne and seed==args.tsne_seed:
                        tsne_plot(vectors[0],vectors[4],indices,f'{d} · {v.upper()} · {stage} · seed {seed}',args.out/f'tsne_{d}_{v}_{stage}_seed{seed}.png')
                    print(f'{d} {v} seed={seed} {stage}: geometry ready',flush=True)
                write_csv(args.out/'geometry_per_seed.csv',rows)
    summarize(rows,args.out)
    notes=dict(variants=variants,datasets=args.datasets,seeds=seeds,device=args.device,tsne_seed=args.tsne_seed,
               tsne_samples=args.tsne_samples,torch_version=torch.__version__,
               notes=['Before: reconstructed initialization, not saved checkpoint.', 'Alignment: one original/augmented pair per graph; fixed augmentation seed 10000+seed.',
                      'Uniformity: all distinct pairs of nonzero clean embeddings; t=2.', 'Labels only used for coloring t-SNE.',
                      't-SNE: independent fits on same sampled graph indices; axes not comparable.', 'Raw h used for t-SNE; normalized vectors for alignment/uniformity.',
                      'Zero vectors excluded from angular metrics; valid counts and fractions reported.'])
    (args.out/'protocol.json').write_text(json.dumps(notes,indent=2),encoding='utf-8')
    print(f'Geometry saved to {args.out}',flush=True)


if __name__=='__main__':
    main()
