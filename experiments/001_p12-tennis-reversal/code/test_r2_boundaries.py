"""Integration cases with real frozen tennis scores and Python path reference."""
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

base=Path(os.environ["P12_BASELINE"])
sys.path.insert(0,str(base.resolve()/"src"))
from batch5.events import DirectionState,End,Target,label_future
from batch5.evaluate import score
from batch5.labels import eligibility,windows
from batch8b.portable import MODERN5,PublicGame,score_graph
from exact_path import distribution,reference
from p12_models import FIX,Prefix,RolePrefix

CFG=(12,4,20,3)


def test_last_confirmation_and_retirement_precedence():
    state=DirectionState(1,1,3)
    target=Target("synthetic","anchor","observed","observed-F22-development-v1",30,1,10,3)
    ops=[-1,-1,0,None,1,1,1,-1,-1,-1]
    a=label_future(target,state,ops,End.NORMAL)
    assert a.status=="event" and a.segment.confirmed==40
    assert label_future(target,state,ops[:-1],End.NORMAL).status=="unknown"
    assert label_future(target,state,ops[:-1],End.RETIREMENT).status=="censored"
    assert label_future(target,state,ops[:2]+[-1],End.RETIREMENT).status=="event"
    q=pd.DataFrame(dict(qualified=[True,True],label_status=["censored","event"],
                        p_event=[.25,.25],p_no_event=[.25,.25],p_unknown=[.5,.5],conditional_risk=[.5,.5]))
    assert list(score(q).label_status)==["event"]


def test_window_entry_exit_and_equality():
    # Five P1 serve points and seven P2 serve points. Explicit inclusive
    # boundary with ten opportunities in a separate case gives 3/5+3/5-1=.2.
    a=np.array([1,1,1,0,0]*2+[0])
    s=np.array([1]*5+[2]*5+[2])
    _,sign,_,_=windows(a,s,(10,4,20,3))
    assert sign[9]==1
    assert sign[10]==0
    rng=np.random.default_rng(20241212)
    y=rng.integers(0,2,70)
    s=rng.integers(1,3,70)
    _,sign,n1,n2=windows(y,s,CFG)
    for i in range(11,70):
        yy,ss=y[i-11:i+1],s[i-11:i+1]
        a,b=(ss==1).sum(),(ss==2).sum()
        assert (a,b)==(n1[i],n2[i])
        margin=5*(int(yy[ss==1].sum())*b+int(yy[ss==2].sum())*a-a*b)
        expect=-2 if min(a,b)<4 else 1 if margin>=a*b else -1 if margin<=-a*b else 0
        assert sign[i]==expect


def synthetic_match(rule):
    # P1 repeatedly wins deuce games so both roles occur and score stays legal.
    _,arcs,_,servers,_,_=score_graph(rule)
    index=0
    y=[];s=[]
    for k in range(72):
        # Alternate ordinary 4-0 and 4-2 wins for an unambiguous anchor.
        for outcome in ([1,1,1,1] if k%2==0 else [1,0,1,0,1,1]):
            if index<0:break
            y.append(outcome);s.append(servers[index]+1)
            index=arcs[index,1-outcome]
        if index<0:break
    return PublicGame("r2-synthetic",rule,(.31,-.23),y,s,CFG)


@pytest.mark.parametrize("rule",[MODERN5,"RG2021_advantage_BO5"])
def test_early_terminal_and_exact_h10(rule):
    g=synthetic_match(rule)
    n=len(g.y)
    for t in [n-9,n-10]:
        assert not eligibility("anchor",g.states[t-1],g.sign[t-1],True,10,3)
        for p in (Prefix(g,FIX),RolePrefix(g,144)):
            a=distribution(p,[t])
            oracle,count=reference(p,t,10)
            np.testing.assert_allclose(a["p"][0],oracle,rtol=0,atol=2e-13)
            np.testing.assert_array_equal(a["leaves"][0],count)
            assert 0<a["terminal"][0]<1
            assert 0<a["terminal_leaves"][0]<=a["leaves"].sum()
            _,arcs,_,_,_,_=score_graph(rule)
            def terminal_depths(pos,depth):
                if pos<0:return [depth]
                if depth==10:return []
                return terminal_depths(arcs[pos,0],depth+1)+terminal_depths(arcs[pos,1],depth+1)
            depths=terminal_depths(g.position[t],0)
            assert len(depths)==a["terminal_leaves"][0]
            assert min(depths)<10 and 10 in depths
            assert a["leaves"].sum()<1024


@pytest.mark.parametrize("logit",[-np.inf,-50.,50.,np.inf])
def test_parameter_zero_is_distinct_from_structure(logit):
    g=synthetic_match(MODERN5)
    p=Prefix(g,FIX)
    p.offset[:]=logit
    t=40
    a=distribution(p,[t])
    b,count=reference(p,t,10)
    np.testing.assert_allclose(a["p"][0],b,atol=2e-13,rtol=0)
    np.testing.assert_array_equal(a["leaves"][0],count)
    assert np.array_equal(a["model_support"],a["p"]>0)
    if np.isinf(logit):
        assert a["model_support"].sum()==1
        assert a["support"].sum()>1
    else:
        np.testing.assert_array_equal(a["model_support"],a["support"])
