import pytest
import torch
from fedin.losses import (original_loss, stable_original_loss, info_nce, symmetric_info_nce,
                          nt_xent, weighted_info_nce, vicreg, vicreg_components, scheduled_temperature)
from fedin.weights import negative_weights
from utils.method.losses import unit_rows


def pair():
    g=torch.Generator().manual_seed(7)
    return torch.randn(5,4,generator=g,dtype=torch.float64),torch.randn(5,4,generator=g,dtype=torch.float64)


def test_original_stable_and_info_nce():
    a,b=pair(); t=.2
    torch.testing.assert_close(original_loss(a,b,t),stable_original_loss(a,b,t))
    logits=unit_rows(a)@unit_rows(b).T/t
    individual=torch.logsumexp(logits.masked_fill(torch.eye(len(a),dtype=torch.bool),-torch.inf),1)-logits.diag()
    torch.testing.assert_close(info_nce(a,b,t),torch.nn.functional.softplus(individual).mean())


def test_symmetry_and_ntxent_manual():
    a,b=pair(); t=.2
    torch.testing.assert_close(symmetric_info_nce(a,b,t),(info_nce(a,b,t)+info_nce(b,a,t))/2)
    torch.testing.assert_close(nt_xent(a,b,t),nt_xent(b,a,t))
    z=unit_rows(torch.cat((a,b))); n=len(a)
    terms=[]
    for i in range(2*n):
        terms.append(torch.logsumexp(torch.stack([z[i]@z[j]/t for j in range(2*n) if j!=i]),0)-z[i]@z[(i+n)%(2*n)]/t)
    torch.testing.assert_close(nt_xent(a,b,t),torch.stack(terms).mean())


@pytest.mark.parametrize('fn',[original_loss,stable_original_loss,info_nce,symmetric_info_nce,nt_xent,vicreg])
def test_finite_gradients(fn):
    a,b=pair(); a.requires_grad_(); b.requires_grad_(); loss=fn(a,b,.2); loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()


def test_weights_identity_and_stop_gradient():
    a,b=pair(); a.requires_grad_(); w=torch.ones(5,5,dtype=a.dtype,requires_grad=True)
    loss=weighted_info_nce(a,b,.2,w)
    torch.testing.assert_close(loss,info_nce(a,b,.2)); loss.backward(); assert w.grad is None
    assert weighted_info_nce(a,b,.2,torch.zeros_like(w)).item()==0


def test_controls_preserve_mean_and_rng():
    a,b=pair(); desc=b; n=len(a); mask=~torch.eye(n,dtype=torch.bool)
    s=negative_weights(a,desc,mode='structure')
    u=negative_weights(a,desc,mode='uniform')
    r=negative_weights(a,desc,mode='random',generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(s.sum(1),u.sum(1)); torch.testing.assert_close(s.sum(1),r.sum(1))
    torch.testing.assert_close(s[mask].reshape(n,-1).sort(1).values,r[mask].reshape(n,-1).sort(1).values)
    assert s.min()>=.2-1e-8 and s.max()<=1


def test_vicreg_collapse_penalty_and_schedule():
    z=torch.zeros(6,4); inv,var,cov=vicreg_components(z,z)
    assert inv==0 and cov==0 and var>.9
    assert scheduled_temperature(1,20)==pytest.approx(.5)
    assert scheduled_temperature(20,20)==pytest.approx(.1)

