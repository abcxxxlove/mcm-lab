"""Numerical gates for the legal tree, frozen target and causality."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

sys.path.insert(0,str(Path(os.environ["P12_BASELINE"]).resolve()/"src"))
from batch5.events import DirectionState, End, Target, label_future
from batch5.forecast import risk_seed
from batch5.labels import eligibility
from batch5.pointfit import CANDIDATES
from batch8b.portable import MODERN5,PublicGame,score_graph
from exact_path import distribution, reference
from p12_models import FIX, Prefix,fit_point,point_frame,windows_error
from tennis_rules import Score,advance

CFG=(12,4,20,3)
BASELINE=Path(os.environ["P12_BASELINE"])


@pytest.fixture(scope="module")
def games():
    q=pd.read_parquet(BASELINE/"inputs/model_inputs.parquet").sort_values(["match_id","point_no"])
    return {k:PublicGame(k,MODERN5,tuple(x[["eta_ref_1","eta_ref_2"]].iloc[0]),x.y,x.server,CFG)
            for k,x in list(q.groupby("match_id"))[:4]}


def origins(g):
    return np.array([t for t,state in enumerate(g.states,1) if not eligibility(
        "anchor",state,g.sign[t-1],g.continuing(t),10,g.cfg[-1])],dtype=np.int32)


@pytest.mark.parametrize("h",[1,2,3])
def test_short_trees(h,games):
    g=next(iter(games.values()))
    t=int(origins(g)[4])
    p=Prefix(g,FIX)
    a=distribution(p,[t],h,enforce_issuance=False)
    expected,count=reference(p,t,h)
    assert sum(count)==2**h
    np.testing.assert_array_equal(a["leaves"][0],count)
    np.testing.assert_allclose(a["p"][0],expected,atol=2e-15,rtol=0)
    if h<3:
        assert not a["support"][0,0]


@pytest.mark.parametrize("rule",[MODERN5,"RG2021_advantage_BO5"])
def test_deuce_and_final_rule(rule):
    states,arcs,_,server,_,idx=score_graph(rule)
    deuce=Score(points=(3,3))
    adv=advance(deuce,1).after
    if rule==MODERN5:
        i=idx[deuce];j=idx[adv]
        assert tuple(arcs[i])==(j,idx[Score(points=(3,4))])
        assert arcs[j,1]==i
        assert states[arcs[j,0]].games==(1,0)
    decisive=[s for s in states if s.sets==(2,2) and s.games==(6,6) and s.points==(8,8)]
    assert bool(decisive)==(rule==MODERN5)
    if decisive:
        q=decisive[0]
        i=idx[q];j=arcs[i,0]
        assert server[i] in (0,1)
        assert arcs[j,0]==-1
        assert arcs[j,1]>=0


def test_tiebreak_serve_order():
    s=Score(games=(6,6))
    seq=[]
    for y in (1,2,1,2,1,2,1):
        seq.append(s.server)
        s=advance(s,y).after
    assert seq==[1,2,2,1,1,2,2]


def test_manual_known_two_points():
    # Four continuations with two future player-one service points.
    cfg=(4,1,20,1)
    yy=[1]*4+[0]*5+[1]*2
    ss=[1]*4+[2]*4+[1]*3
    a,b=.7,.3
    from scipy.special import logit
    g=PublicGame("synthetic",MODERN5,(logit(a),logit(b)),yy,ss,cfg)
    # Extend with an incomplete point branch for board positions, but the DFS
    # uses the actual prefix only. At point 9 roles are 1/3, direction -1.
    t=9
    assert g.states[t-1].confirmed==-1
    branch=distribution(Prefix(g,FIX),[t],2)
    # At origin 9 there is no possible game end in the next two points.
    # Of the previous four, the next two old return points were both lost by P1.
    # Any future outcome still leaves one old return loss in the window, and
    # thus no positive contrast. It is known and not a reversal on every branch.
    np.testing.assert_allclose(branch["p"][0],[0,a*a+2*a*(1-a)+(1-a)**2,0],atol=1e-15)
    np.testing.assert_array_equal(branch["leaves"][0],[0,4,0])


def test_confirmation_and_unknown_precedence():
    state=DirectionState(1,1,3)
    target=Target("synthetic","anchor","observed","ref",12,1,5,3)
    assert label_future(target,state,[None,0,-1,-1,-1],End.HORIZON).status=="event"
    assert label_future(target,state,[-1,None,-1,-1,0],End.HORIZON).status=="unknown"
    assert label_future(target,state,[0],End.RETIREMENT).status=="censored"
    assert label_future(target,state,[0],End.NORMAL).status=="no_event"


@pytest.mark.parametrize("model",["H1","M0","EWMA","LongD20","dual_point","M0_nonlinear"])
def test_full_tree_and_role_mirror(model,games):
    g=next(iter(games.values()))
    t=int(origins(g)[10])
    specs={s.name:s for s in CANDIDATES}
    fr=point_frame(g)
    pars=fit_point([g],fr,model,specs.get(model))
    p=Prefix(g,pars)
    dist=distribution(p,[t])
    expected,count=reference(p,t,10)
    np.testing.assert_allclose(dist["p"][0],expected,atol=2e-13,rtol=0)
    np.testing.assert_array_equal(dist["leaves"][0],count)
    assert dist["p"].sum()==pytest.approx(1.,abs=3e-13)
    assert all((dist["p"]>0).ravel()==dist["support"].ravel())
    if model in ("H1","M0","dual_point","M0_nonlinear"):
        swapped=PublicGame(g.key,MODERN5,(-g.ref[1],-g.ref[0]),1-g.y,2-g.s,CFG)
        mirror=distribution(Prefix(swapped,pars),[t])
        np.testing.assert_allclose(dist["p"],mirror["p"],atol=5e-13,rtol=0)


def test_high_mc_several_seeds(games):
    from batch5.pointfit import fit
    g=next(iter(games.values()))
    t=int(origins(g)[20])
    n=120000
    for spec in (CANDIDATES[0],CANDIDATES[1]):
        pref=Prefix(g,fit(point_frame(g),spec))
        x=distribution(pref,[t])["p"][0]
        for j in range(3):
            sim=pref.observed_paths(t,n,risk_seed("P12-independent-high",j),(10,))[0,0,:3]/n
            sd=np.sqrt(x*(1-x)/n)
            assert np.all(abs(sim-x)<=5*sd+2/n)
            assert np.all(sim[x==0]==0)


def test_terminal_and_structural_support(games):
    support=set()
    terminals=[]
    for g in games.values():
        t=origins(g)
        x=distribution(Prefix(g,FIX),t)
        support.update(map(tuple,x["support"]))
        terminals.extend(x["terminal"])
        assert np.all(np.isnan(x["r"][x["q"]==0]))
    assert any(not mask[0] for mask in support)
    assert any(not mask[1] for mask in support)
    assert any(not mask[2] for mask in support)
    assert max(terminals)>0.


def test_causality_and_disjoint_windows(games):
    g=next(iter(games.values()))
    t=int(origins(g)[20])
    short,long=windows_error(np.arange(61),[0,39,40,60])
    assert long[0]==long[1]==0
    assert short[-1]==54.5 and long[-1]==34.5
    x=distribution(Prefix(g,FIX),[t])
    short_game=PublicGame(g.key,MODERN5,g.ref,g.y[:t],g.s[:t]+1,CFG)
    y=distribution(Prefix(short_game,FIX),[t])
    np.testing.assert_array_equal(x["p"],y["p"])


def test_old_membership():
    reg=json.loads((BASELINE/"sync_manifest.json").read_text())
    table=pd.read_parquet(BASELINE/"inputs/model_inputs.parquet",columns=["match_id"])
    assert set(table.match_id)==set(reg["old_development"])
    assert not set(table.match_id)&set(reg["official_seven_prohibited"])
    assert len(reg["official_seven_prohibited"])==7


def test_role_bayesian_reference_and_mirror(games):
    from p12_models import RolePrefix
    g=next(iter(games.values()))
    t=int(origins(g)[27])
    p=RolePrefix(g,144)
    a=distribution(p,[t])
    b,leaves=reference(p,t,10)
    np.testing.assert_allclose(a["p"][0],b,atol=2e-13,rtol=0)
    np.testing.assert_array_equal(a["leaves"][0],leaves)
    mirror=PublicGame(g.key,MODERN5,(-g.ref[1],-g.ref[0]),1-g.y,2-g.s,CFG)
    np.testing.assert_allclose(a["p"],distribution(RolePrefix(mirror,144),[t])["p"],atol=2e-13,rtol=0)


def test_structure_preserved_by_calibration():
    from feedback import apply_axis
    law=np.array([[.25,.7499999999999999,0.],[0.,.3,.7],[.3,0.,.7],[0.,0.,1.]])
    x=np.ones((len(law),1))
    for axis_name in ("q","r"):
        p=apply_axis(x,law,dict(coef=[.8]),axis_name)
        np.testing.assert_array_equal(law>0,p>0)
        np.testing.assert_allclose(p.sum(1),1.,rtol=0,atol=2e-15)
    p=apply_axis(x,law,dict(coef=[-.8]),"r")
    np.testing.assert_array_equal(p[:,2],law[:,2])


def test_role_serve_feature_prefix():
    from qualify import new_serve_features
    g=pd.DataFrame(dict(server=np.repeat([1,2],45),Speed_KMH=np.r_[np.repeat(200,24),np.repeat(170,21),
                np.repeat(190,24),np.repeat(180,21)],ServeNumber=np.r_[np.ones(24),np.full(21,2),
                np.ones(24),np.full(21,2)]))
    first=new_serve_features(g)
    g.loc[80:,"Speed_KMH"]=240
    second=new_serve_features(g)
    pd.testing.assert_frame_equal(first.iloc[:80],second.iloc[:80])
    assert first.Speed_KMH_p1_delta.iloc[35]==-30
    assert pd.isna(first.Speed_KMH_p2_delta.iloc[70])
