"""Public prefix regressions and a synthetic finite-difference E8 check."""
import itertools

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
import pytest
from scipy.special import expit

from qualify import new_serve_features, tech_values


@pytest.mark.parametrize("field",["Ace","Winner","UnfErr","NetPoint"])
def test_completed_prefix_ignores_future_disclosure(field):
    # No positive field evidence within the observed prefix. An event in
    # an appended tail previously exposed the entire zero-filled prefix.
    df=pd.DataFrame({"y":np.tile([1,0],20),"server":np.tile([1,2],20)})
    for role in (1,2):
        for name in ("Ace","Winner","UnfErr","NetPoint"):
            df[f"P{role}{name}"]=0.
    df.loc[11:13,f"P1{field}"]=np.nan
    revised=df.copy()
    revised.loc[25:33,f"P1{field}"]=1
    revised.loc[26:34,f"P2{field}"]=1
    short=tech_values(df.iloc[:24])
    assert_frame_equal(short,tech_values(df).iloc[:24])
    assert_frame_equal(short,tech_values(revised).iloc[:24])
    assert short.isna().all().all()


@pytest.mark.parametrize("cut",[14,22,50,72])
def test_serve_differential_prefix(cut):
    df=pd.DataFrame(dict(server=np.tile([1,2],70),
                         Speed_KMH=np.linspace(141,179,140),ServeNumber=np.tile([1,2,2,1],35)))
    df.loc[4:17,"Speed_KMH"]=np.nan
    update=df.copy()
    update.loc[cut:,["Speed_KMH","ServeNumber"]]=[199,2]
    first=new_serve_features(df.iloc[:cut])
    assert_frame_equal(first,new_serve_features(df).iloc[:cut])
    assert_frame_equal(first,new_serve_features(update).iloc[:cut])


def test_e8_product_rule_synthetic():
    # Four Bernoulli paths with causal outcome-dependent second-point logits.
    paths=np.array(list(itertools.product((0,1),repeat=2)))
    x=np.stack([np.tile([1.,0.],(4,1)),np.c_[np.ones(4),2*paths[:,0]-1]],axis=1)
    # Groups deliberately assign both events and unknown on restricted leaves.
    group=np.array([0,1,1,2])
    def calculate(t):
        p=expit(x@t)
        weights=np.prod(np.where(paths,p,1-p),axis=1)
        deriv=weights[:,None]*np.sum((paths-p)[:,:,None]*x,axis=1)
        classes=np.eye(3)[group]
        return weights@classes, classes.T@deriv
    for theta in ([.1,-.3],[-3.,2.]):
        t=np.asarray(theta)
        v,g=calculate(t)
        h=1e-5
        approx=np.column_stack([(calculate(t+h*b)[0]-calculate(t-h*b)[0])/(2*h) for b in np.eye(2)])
        np.testing.assert_allclose(g,approx,atol=2e-11,rtol=0)
        np.testing.assert_allclose(g.sum(0),0.,atol=3e-16)
        assert v.sum()==pytest.approx(1.,abs=3e-16)
        q=v[0]+v[1]
        dr=(g[0]*q-v[0]*(g[0]+g[1]))/(q*q)
        assert np.isfinite(dr).all()
