"""Интеграционные тесты требуют torch_geometric (обычное окружение репозитория)."""
import torch
import pytest
from dataclasses import replace
from torch_geometric.loader import DataLoader
from utils.config import Config
from utils.pipeline.train import prepare_run, train
from fedin.projection import build_model
from fedin.experiments.runner import run_seed
from fedin.weights import graph_descriptors
from utils.method.augmentations import with_self_loops


@pytest.mark.parametrize('head,d,nparam',[('original',96,18624),('identity',96,0),('linear',96,9312),('bottleneck',32,12416),('residual',96,18624)])
def test_heads_same_encoder(head,d,nparam):
    torch.manual_seed(3); base=build_model(3,32,3)
    torch.manual_seed(3); model=build_model(3,32,3,head=head)
    for p,q in zip(base.encoder.parameters(),model.encoder.parameters()): torch.testing.assert_close(p,q)
    assert model.head(torch.randn(4,96)).shape==(4,d)
    assert sum(p.numel() for p in model.head.parameters())==nparam


def test_descriptors_ignore_loops(toy_graphs):
    a=next(iter(DataLoader(toy_graphs[:4],batch_size=4)))
    b=next(iter(DataLoader([with_self_loops(g) for g in toy_graphs[:4]],batch_size=4)))
    torch.testing.assert_close(graph_descriptors(a),graph_descriptors(b))


def test_c0_matches_common_training(toy_graphs,tmp_path):
    cfg=replace(Config(),epochs=1,batch_size=8,eval_epochs=())
    base=prepare_run(cfg,toy_graphs,'cpu'); history=train(base)
    _,losses=run_seed(cfg,toy_graphs,'cpu',name='c0',results_dir=tmp_path,evaluate=False)
    assert losses[0]['loss']==pytest.approx(history.losses[0],abs=1e-6)
    actual=torch.load(tmp_path/'c0'/cfg.dataset/'seed_0'/'model.pt',weights_only=True)
    for k,v in base.model.state_dict().items(): torch.testing.assert_close(v,actual[k])


@pytest.mark.parametrize('name',['c1','c2','c2a','c3','c4','c5','c5_random','c6','c7','d1','d2','d3','d4'])
def test_smoke(name,toy_graphs,tmp_path):
    cfg=replace(Config(),epochs=1,batch_size=8,hidden_dim=4,eval_epochs=(0,1))
    _,loss=run_seed(cfg,toy_graphs,'cpu',name=name,results_dir=tmp_path,evaluate=False)
    folder=tmp_path/name/cfg.dataset/'seed_0'
    assert len(loss)==1 and (folder/'model.pt').exists()
    assert (folder/'config.json').exists()
