"""Limited exposed-development follow-up. Never loads sealed outcomes."""
from argparse import ArgumentParser
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sync import sha
from run_p12 import (HERE, alarm_policy, get_features, json_out, load, loss2,
                     metrics, paired, path, point_scores, reliability)


def binary_head(x,status,p,lam,quantity):
    from p12_models import axis, ridge_fit
    q,r=axis(p)
    if quantity=="q":
        off=q
        ok=np.isin(status,["event","no_event","unknown"])
        y=status!="unknown"
    else:
        off=r
        ok=np.isin(status,["event","no_event"])
        y=status=="event"
    interior=(off>0)&(off<1)&np.isfinite(off)
    if quantity=="q": interior &= p[:,2]>0
    use=ok&interior
    return ridge_fit(x[use],y[use],logit(off[use]),lam)


def apply_axis(x,p,par,quantity):
    from p12_models import axis
    q,r=axis(p)
    z=q if quantity=="q" else r
    good=np.isfinite(z)&(z>0)&(z<1)
    if quantity=="q": good &= p[:,2]>0
    z[good]=expit(logit(z[good])+x[good]@par["coef"])
    # Stable treatment of zero q and structural zeros.
    r=np.nan_to_num(r)
    u=p[:,2].copy()
    if quantity=="q": u[good]=1-q[good]
    return np.c_[q*r,q*(1-r),u]


def q_loss(labels,p):
    q=p[:,:2].sum(1)
    z=labels.label_status
    a=z.isin(["event","no_event","unknown"])
    with np.errstate(divide="ignore"):
        return float(-np.log(np.where(z[a].ne("unknown"),q[a],1-q[a])).mean())


def grids_ft(games,targets,fts,keys,data):
    f=get_features(fts,keys)
    cols=["Speed_KMH_p1_delta","Speed_KMH_p2_delta","ServeNumber_p1_delta","ServeNumber_p2_delta"]
    v=[]
    for k in keys:
        t=targets[k].prediction_origin.to_numpy(int)
        d=targets[k].origin_direction.to_numpy()
        if k not in data:
            v.append(np.full((len(t),2),np.nan));continue
        x=data[k].reindex(columns=cols).to_numpy(float)[t-1]
        v.append(np.c_[d*(x[:,0]-x[:,1])/20,d*(x[:,2]-x[:,3])])
    tech=np.concatenate(v)
    return f,tech


def case_aux(games,targets,fts,keys,ewma):
    from p12_models import Prefix
    parts=[];matrix=[]
    for k in keys:
        g=games[k]
        t=targets[k].prediction_origin.to_numpy(int)
        n=len(g.y)
        valid=t+10<=n
        idx=t[valid]
        e=g.y-expit(g.base[g.position[:-1]])
        total=np.r_[0,np.cumsum(e)]
        if not len(idx):continue
        pre=Prefix(g,ewma)
        target=total[idx+10]-total[idx]
        parts.append(pd.DataFrame(dict(match_id=k,origin=idx,observed=target,
                                      ewma_state=pre.m[idx],cohort=targets[k].cohort.iloc[0])))
        matrix.append(fts[k].dual[valid,:3]*np.array(
            [targets[k].origin_direction.to_numpy()[valid],targets[k].origin_direction.to_numpy()[valid],
             np.ones(valid.sum())]).T)
    return pd.concat(parts,ignore_index=True),np.concatenate(matrix)


def run(args):
    from batch5 import evaluate as ev
    from exact_path import distribution
    from p12_models import (FIX, RolePrefix,axis,transform_tech,x_for)
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.preprocessing import SplineTransformer
    from threadpoolctl import threadpool_limits

    start=perf_counter()
    args.out.mkdir(parents=True,exist_ok=False)
    protocol=HERE/"protocol_feedback.json"
    json_out(args.out/"protocol_lock.json",dict(sha256=sha(protocol),
        recorded=datetime.now(timezone.utc).isoformat(),scope="previously exposed full-event development folds"))
    games,targets,features,points,cohorts,_=load(args.baseline,args.data,"new")
    newdata=pd.read_parquet(args.data/"expanded_development.parquet",
                          columns=["match_id","point_no","Speed_KMH_p1_delta","Speed_KMH_p2_delta",
                                   "ServeNumber_p1_delta","ServeNumber_p2_delta"])
    if not set(newdata.match_id)<=set(games):
        raise ValueError("Forbidden feedback input")
    data={k:g.sort_values("point_no") for k,g in newdata.groupby("match_id")}
    folds=json.loads((args.primary/"folds.json").read_text(encoding="utf-8"))
    reg=json.loads((args.primary/"parameters.json").read_text(encoding="utf-8"))
    predictions=[];pcomp=[];trials=[];fits=[];pol=[];events=[];aux=[];timing=[]
    cohort_labels={}
    for fold in folds:
        j=fold["fold"]
        tic=perf_counter()
        roles={r:fold[r] for r in ("train","calibration","policy","assessment")}
        if sum(map(len,roles.values()))!=len(set().union(*map(set,roles.values()))):
            raise ValueError("Feedback role overlap")
        q={r:pd.concat([targets[k] for k in v],ignore_index=True) for r,v in roles.items() if r!="train"}
        f={r:grids_ft(games,targets,features,v,data) for r,v in roles.items() if r!="train"}
        get=lambda name: next(z["parameters"] for z in reg if z["fold"]==j and
                              z["model"]==name and z["role"]=="point")
        specs={"H1":FIX,"M0_refit":get("M0_refit"),"EWMA":get("EWMA")}
        prob={name:{r:path(s,roles[r],games,targets)[0] for r in q} for name,s in specs.items()}
        reach={r:prob["H1"][r]>0 for r in q}
        for name,score_offset in (("role_Beta",None),("role_Beta_score",specs["M0_refit"])):
            candidates=[]
            for kappa in (16,48,144,432):
                p=[RolePrefix(games[k],kappa,score_offset) for k in roles["train"]]
                loss=np.concatenate([np.logaddexp(0,(1-2*v.game.y)*v.eta) for v in p]).mean()
                trials.append(dict(fold=j,model=name,parameter=kappa,criterion="training prequential LL points",value=loss))
                candidates.append((loss,kappa))
            kappa=min(candidates)[1]
            fits.append(dict(fold=j,model=name,kappa=kappa,prior_score=name.endswith("_score")))
            prob[name]={}
            for r in ("policy","assessment"):
                pp=[RolePrefix(games[k],kappa,score_offset) for k in roles[r]]
                pr=[distribution(v,targets[v.game.key].prediction_origin)["p"] for v in pp]
                prob[name][r]=np.concatenate(pr)
                if r=="assessment":
                    pcomp.extend(point_scores(v,r,name,j) for v in pp)

        hp=prob["H1"]
        y=q["calibration"].label_status.to_numpy()
        qa={r:axis(hp[r]) for r in q}
        base_val={r:x_for(v[0],"E4_regularized") for r,v in f.items()}
        smooth={r:np.c_[v[0].base[:,7],v[0].dual[:,0],np.log1p(v[0].base[:,11]),
                       np.nan_to_num(qa[r][1],nan=.5)] for r,v in f.items()}
        spl=SplineTransformer(n_knots=3,degree=2,include_bias=False,knots="uniform",extrapolation="constant")
        spl.fit(smooth["calibration"])
        spline={r:np.c_[base_val[r],spl.transform(v)] for r,v in smooth.items()}
        tech={r:np.c_[base_val[r],transform_tech(v[1])] for r,v in f.items()}
        present={r:np.isfinite(v[1]).all(1) for r,v in f.items()}

        def tune(name, mats, quantity, restrict=False):
            score=q_loss if quantity=="q" else loss2
            states=[]
            for lam in (.03,.3):
                use=(present["calibration"] if restrict else np.ones(len(y),bool))
                pars=binary_head(mats["calibration"][use],y[use],hp["calibration"][use],lam,quantity)
                pp=apply_axis(mats["policy"],hp["policy"],pars,quantity)
                z=score(q["policy"],pp)
                states.append((z,lam,pars))
                trials.append(dict(fold=j,model=name,parameter=lam,criterion=quantity+" LL (policy)",value=z,ok=pars["ok"]))
            z,lam,p=min(states,key=lambda row:row[0])
            if not p["ok"]:raise ArithmeticError(name)
            fits.append(dict(fold=j,model=name,lambda_avg=lam,axis=quantity,**p))
            prob[name]={r:apply_axis(mats[r],hp[r],p,quantity) for r in ("policy","assessment")}
        tune("H1_coverage_head",base_val,"q")
        tune("H1_conditional_head",base_val,"r")
        tune("H1_spline_head",spline,"r")
        tune("H1_serve_tech",tech,"r")
        prob["H1_both_heads"]={}
        for r in ("policy","assessment"):
            qc,_=axis(prob["H1_coverage_head"][r])
            _,rr=axis(prob["H1_conditional_head"][r])
            rr=np.nan_to_num(rr)
            prob["H1_both_heads"][r]=np.c_[qc*rr,qc*(1-rr),prob["H1_coverage_head"][r][:,2]]

        # All mixture members share the exact H1 coverage and support.
        prob["H1_conditional_mix"]={}
        wins=(.25,.5,.75)
        mix=min(wins,key=lambda w:loss2(q["policy"],(1-w)*hp["policy"]+w*prob["H1_conditional_head"]["policy"]))
        for r in ("policy","assessment"):
            prob["H1_conditional_mix"][r]=(1-mix)*hp[r]+mix*prob["H1_conditional_head"][r]
        fits.append(dict(fold=j,model="H1_conditional_mix",conditional_head_weight=mix,scope="exploratory fixed-q ablation"))

        _,rr=qa["calibration"]
        valid=np.isin(y,["event","no_event"])&(rr>0)&(rr<1)
        tree={r:np.c_[base_val[r],np.where(np.isfinite(qa[r][1]),qa[r][1],.5)] for r in q}
        tree_options=[(d,n,pen) for d in (2,3) for n,pen in ((60,2.),(100,2.),(100,8.))]
        rank=[]
        for depth,n,penalty in tree_options:
            tmodel=HistGradientBoostingClassifier(max_depth=depth,max_iter=n,learning_rate=.04,
                    l2_regularization=penalty,min_samples_leaf=45,early_stopping=False,random_state=20241212)
            with threadpool_limits(limits=1):
                tmodel.fit(tree["calibration"][valid],y[valid]=="event")
            def apply(r,model=tmodel):
                qq,rr=axis(hp[r])
                use=(rr>0)&(rr<1)
                with threadpool_limits(limits=1):
                    rr[use]=model.predict_proba(tree[r][use])[:,1] if use.any() else []
                rr=np.nan_to_num(rr)
                return np.c_[qq*rr,qq*(1-rr),hp[r][:,2]]
            zz=loss2(q["policy"],apply("policy"))
            trials.append(dict(fold=j,model="H1_HistGradientBoosting",parameter=str((depth,n,penalty)),
                               criterion="LL2 (policy)",value=zz,ok=True))
            rank.append((zz,depth,n,penalty,apply))
        z,d,n,p,ap=min(rank,key=lambda row:row[:4])
        fits.append(dict(fold=j,model="H1_HistGradientBoosting",depth=d,iterations=n,L2=p,
                         learning_rate=.04,min_samples_leaf=45,supported_training_count=int(valid.sum())))
        prob["H1_HistGradientBoosting"]={r:ap(r) for r in ("policy","assessment")}
        def fam(m):
            return {r:v for r,v in prob[m].items() if r in ("policy","assessment")}
        from run_p12 import result_rows
        bp=result_rows(q["policy"],prob["M0_refit"]["policy"],reach["policy"],"M0_refit",j,"feedback")
        _,rr=ev.alarms(bp,.35)
        burden=(rr["false"]+rr["unscored"])/bp.match_id.nunique()
        for m in prob:
            rows=alarm_policy(q,fam(m),reach,m,"feedback_exposed",j,pol,events,burden)
            rows["novel_tech_available"]=present["assessment"]
            for c,nm in enumerate(ev.PROBS):
                if (rows[nm].gt(0)&~reach["assessment"][:,c]).any():raise ArithmeticError(f"Support violation: {m}/{nm}")
            predictions.append(rows)
        ac,xc=case_aux(games,targets,features,roles["calibration"],specs["EWMA"])
        at,xt=case_aux(games,targets,features,roles["assessment"],specs["EWMA"])
        at["zero"]=0.
        for name,a,b in [("EWMA_persistence",ac[["ewma_state"]].to_numpy(),at[["ewma_state"]].to_numpy()),
                         ("dual_residual",xc,xt)]:
            w=np.linalg.solve(a.T@a+np.eye(a.shape[1])*len(a)*.03,a.T@ac.observed.to_numpy())
            at[name]=b@w
            fits.append(dict(fold=j,model="F01_"+name,coefficients=w.tolist(),lambda_avg=.03))
        aux.append(at.assign(fold=j))
        timing.append(dict(fold=j,seconds=perf_counter()-tic,trials=sum(q["fold"]==j for q in trials)))
        print(timing[-1],flush=True)
    pred=pd.concat(predictions,ignore_index=True)
    by=pd.DataFrame([dict(model=m,match_id=k,cohort=q.cohort.iloc[0],**metrics(q))
                     for (m,k),q in pred.groupby(["model","match_id"])])
    absolute=pd.DataFrame([dict(model=m,**metrics(q)) for m,q in pred.groupby("model")])
    common=pd.DataFrame([dict(model=m,**metrics(q)) for m,q in pred[pred.novel_tech_available].groupby("model")])
    ax=pd.concat(aux,ignore_index=True)
    axsc=[]
    for m in ("zero","EWMA_persistence","dual_residual"):
        for f,g in [("pooled",ax),*list(ax.groupby("fold"))]:
            error=g[m]-g.observed
            axsc.append(dict(model=m,fold=f,MAE=abs(error).mean(),MSE=(error*error).mean(),
                             direction=np.mean(np.sign(g[m])==np.sign(g.observed)),n=len(g),matches=g.match_id.nunique()))
    for name,table in dict(scores=absolute,by_match=by,technical_common=common,policies=pd.DataFrame(pol),
                           alerts=pd.DataFrame(events),calibration=reliability(pred),paired=paired(pred,by,2000),
                           F01_scores=pd.DataFrame(axsc),F01_predictions=ax,trials=pd.DataFrame(trials)).items():
        table.to_csv(args.out/f"{name}.csv",index=False)
    pred.to_parquet(args.out/"predictions.parquet",index=False)
    pd.concat(pcomp,ignore_index=True).to_parquet(args.out/"point_predictions.parquet",index=False)
    json_out(args.out/"parameters.json",fits)
    json_out(args.out/"run_summary.json",dict(elapsed_seconds=perf_counter()-start,timing=timing,
             primary_parameters_sha256=sha(args.primary/"parameters.json"),native_windows_tested=False,
             new_test_outcomes_opened=False,official_seven_opened=False,command=sys.argv))
    print(absolute[["model","n3","LL2","BS2","BS3","LL3","AP"]].to_string(index=False),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for n in ("baseline","data","primary","out"):p.add_argument("--"+n,required=True,type=Path)
    a=p.parse_args()
    sys.path.insert(0,str(a.baseline.resolve()/"src"))
    run(a)
