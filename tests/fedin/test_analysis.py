import numpy as np
import pytest
from fedin.analysis.metrics import alignment, uniformity, effective_rank
from fedin.analysis.statistics import paired_summary


def test_alignment():
    x = [[1.,0.],[0.,1.],[0.,0.]]
    assert alignment(x, [[1.,0.],[0.,-1.],[1.,0.]]) == pytest.approx((2.,2))
    assert alignment(x,x)==pytest.approx((0.,2))


def test_uniformity():
    assert uniformity([[1.,0.],[-1.,0.]])==pytest.approx((-8.,2))
    assert uniformity([[1.,0.],[1.,0.],[0.,0.]])==pytest.approx((0.,2))
    value,n=uniformity([[0.,0.],[1.,0.]])
    assert np.isnan(value) and n==1


def test_effective_rank():
    assert effective_rank([[1,2],[2,4],[3,6]])==pytest.approx(1.)
    assert effective_rank([[1,2],[1,2]])==0.
    assert effective_rank([[1,0],[-1,0],[0,1],[0,-1]])==pytest.approx(2.)


def test_paired():
    r=paired_summary([2,4,6],[1,3,5])
    assert r['delta_pp']==r['ci95_low_pp']==r['ci95_high_pp']==1.
    assert r['wins']==3 and r['losses']==0
