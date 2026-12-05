"""Run the locked P12 diagnostic or time-forward development comparison."""
from argparse import ArgumentParser
from dataclasses import fields, replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit
from sync import sha

HERE = Path(__file__).resolve().parent
CFG=(12,4,20,3)
LABEL_VERSION="observed-F22-development-v1"
SEED=20241212
STRENGTHS=(0.003,0.03,0.3)
GRID=(.10,.15,.20,.25,.30,.35,.40,.45,.50,.60)
PUBLIC=("H1","M0_refit","EWMA","R1","LongD20","M0_nonlinear","dual_point")
HEADS=("E1_intercept","E2_old_residual","E3_double_scale","E4_base","E4_regularized","E4_quadratic",
       "E4_standalone_conditional","E4_base_tech","E4_dynamic_tech")


def json_out(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str)+"\n",encoding="utf-8")


def rank(key, seed):
    return sha256(f"{seed}/{key}".encode()).hexdigest()


def labels_for(g, frame):
    from batch5 import labels
    q=pd.DataFrame(labels.series(frame,CFG,LABEL_VERSION,raw=True)[0])
    q["segments"]=q.segments.map(json.dumps)
    if (q.prediction_origin.map(g.continuing)==False).any():
        raise ValueError(f"Label released on a closed origin {g.key}")
    return q


def load(baseline,data,stage,*,reference="legacy"):
    from batch8b.portable import PublicGame,MODERN5
    from p12_models import TECH,point_frame,features
    m=json.loads((baseline/"sync_manifest.json").read_text(encoding="utf-8"))
    banned=set(m["official_seven_prohibited"])
    split=json.loads((baseline/"inputs/match_split.json").read_text(encoding="utf-8"))
    declared={x["match_id"] for x in split["matches"] if x["split"] in ("train","validation")}
    if declared!=set(m["old_development"]):
        raise ValueError("Staged source split and manifest disagree.")
    old=pd.read_parquet(baseline/"inputs/model_inputs.parquet",
                        filters=[("match_id","in",m["old_development"])])
    if len(old)!=5707 or set(old.match_id)!=set(m["old_development"]):
        raise ValueError("Unexpected legacy development rows")
    old["cohort"]="2023-wimbledon"
    old["rule"]=MODERN5
    frames={k:g.reset_index(drop=True) for k,g in old.groupby("match_id")}
    if stage=="new":
        lock=json.loads((data/"split_manifest.json").read_text(encoding="utf-8"))
        permitted=set(lock["previously_contacted_external"])|set(lock["new_development"])
        if banned&permitted or permitted&set(frames) or any(k.startswith("2024-usopen") for k in permitted):
            raise ValueError("Forbidden identities in dataset manifest")
        expanded=pd.read_parquet(data/"expanded_development.parquet",filters=[("match_id","in",sorted(permitted))])
        if set(expanded.match_id)!=permitted:
            raise ValueError("Incomplete authorized expanded input")
        expanded["split"]=expanded["use"]
        if reference!="legacy":
            if reference not in ("updated","delayed"):
                raise ValueError("Unknown historical reference variant")
            cols=[f"{reference}_ref_1",f"{reference}_ref_2"]
            if not np.isfinite(expanded[cols]).all().all():
                raise ValueError("Incomplete R2 historical references")
            expanded[["eta_ref_1","eta_ref_2"]]=expanded[cols].to_numpy()
        frames.update({k:g.reset_index(drop=True) for k,g in expanded.groupby("match_id")})
    games={}; targets={}; feats={}; pts={}; cohorts={}
    for key, f in frames.items():
        if key in banned or not np.array_equal(f.point_no,np.arange(1,len(f)+1)):
            raise ValueError("Forbidden or malformed match")
        a,b=f[["eta_ref_1","eta_ref_2"]].iloc[0]
        g=PublicGame(key,f.rule.iloc[0],(float(a),float(b)),f.y,f.server,CFG)
        q=labels_for(g,f)
        q["cohort"]=f.cohort.iloc[0]
        games[key],targets[key]=g,q
        feats[key]=features(g,q,f.reindex(columns=TECH).to_numpy(float))
        pts[key]=f if key in set(m["old_development"]) else point_frame(g)
        cohorts[key]=str(f.cohort.iloc[0])
    return games,targets,feats,pts,cohorts,split


def fit_folds(baseline,cohorts,stage,spec):
    if stage=="old":
        result=json.loads((baseline/"p10/folds.json").read_text(encoding="utf-8"))
        return [{k:sorted(v) if isinstance(v,list) else v for k,v in row.items()} for row in result]
    order=["2021-frenchopen","2023-wimbledon",*spec["assessment_events"]]
    result=[]
    for i,event in enumerate(spec["assessment_events"]):
        values={k:cohorts[k] for k in cohorts if order.index(cohorts[k])<order.index(event)}
        roles={"train":[],"calibration":[],"policy":[]}
        for e in order[:order.index(event)]:
            part=sorted((k for k,v in values.items() if v==e),key=lambda k:rank(k,"time-roles-v1"))
            for j,k in enumerate(part):
                role="train" if j%10<5 else "calibration" if j%10<8 else "policy"
                roles[role].append(k)
        result.append(dict(fold=i,assessment_event=event,assessment=sorted(k for k,v in cohorts.items() if v==event),
                           **{role:sorted(keys) for role,keys in roles.items()}))
    return result


def get_features(feats,keys):
    from p12_models import Features
    return Features(*(np.concatenate([getattr(feats[k],f.name) for k in keys]) for f in fields(Features)))


def result_rows(q,p,support,model,fold,phase):
    from batch5.evaluate import PROBS
    from p12_models import axis
    if np.min(p)<-3e-13 or not np.allclose(p.sum(1),1.,atol=3e-13,rtol=0):
        raise ValueError(f"Invalid risk for {model}")
    p=np.maximum(p,0.)
    x=q.copy()
    x[PROBS]=p
    x["coverage"],x["conditional_risk"]=axis(p)
    for j,n in enumerate(("event","no_event","unknown")):
        x[f"reachable_{n}"]=support[:,j]
    x["qualified"]=True
    x["failures"]=0
    return x.assign(model=model,fold=fold,evaluation=phase)


def path(pfit, keys, games, targets):
    from p12_models import Prefix
    from exact_path import distribution
    p=[];m=[];l=[];u=[]
    for k in keys:
        pref=Prefix(games[k],pfit)
        a=distribution(pref,targets[k].prediction_origin)
        p.append(a["p"]);m.append(a["support"]);l.append(a["leaves"]);u.append(a["terminal"])
    return (np.concatenate(p),np.concatenate(m),np.concatenate(l),np.concatenate(u))


def point_scores(pref,role,model,fold):
    y=pref.game.y
    p=expit(pref.eta)
    frame=pd.DataFrame(dict(point_no=np.arange(1,len(y)+1),server=pref.game.s+1,y=y,p=p,
                            residual=y-p,LL=np.logaddexp(0,(1-2*y)*pref.eta),Brier=(y-p)**2,state=pref.m[:-1],
                            historical=expit(pref.game.base[pref.game.position[:-1]]),
                            set_difference=pref.game.z[pref.game.position[:-1],0],
                            game_difference=pref.game.z[pref.game.position[:-1],1],
                            observed_contrast=pref.game.contrast))
    frame["fold"],frame["role"],frame["model"],frame["match_id"]=fold,role,model,pref.game.key
    return frame


def loss2(q,p):
    from p12_models import axis
    _,r=axis(p)
    valid=q.label_status.isin(("event","no_event")).to_numpy()&np.isfinite(r)
    if not valid.any(): return np.inf
    with np.errstate(divide="ignore"):
        return float(np.mean(-np.log(np.where(q.label_status.eq("event").to_numpy()[valid],r[valid],1-r[valid]))))


def metrics(x):
    from batch5.evaluate import summarize,score
    d=summarize(x)
    t=score(x)
    y=t.label_status.ne("unknown").to_numpy()
    ye=t.label_status.eq("event").to_numpy()
    p=t.coverage.to_numpy()
    pe=t.p_event.to_numpy()
    with np.errstate(divide="ignore",invalid="ignore"):
        d.update(BS_q=float(np.mean((p-y)**2)),LL_q=float(-np.log(np.where(y,p,1-p)).mean()),
                 BS_pE=float(np.mean((pe-ye)**2)),LL_pE=float(-np.log(np.where(ye,pe,1-pe)).mean()),
                 observed_pE=float(ye.mean()),mean_pE=float(pe.mean()))
    return d


def alarm_policy(q, values, support, model, stage, fold, outputs, rows, base_burden):
    from batch5.evaluate import alarms
    qp=result_rows(q["policy"],values["policy"],support["policy"],model,fold,stage)
    qt=result_rows(q["assessment"],values["assessment"],support["assessment"],model,fold,stage)
    rr=sorted(set(GRID)|{.35})
    grid=[]
    for thr in rr:
        _,s=alarms(qp,thr)
        burden=(s["false"]+s["unscored"])/qp.match_id.nunique()
        grid.append((thr,s,burden))
        outputs.append(dict(model=model,fold=fold,role="policy_frontier_inner",threshold=thr,burden=burden,**s))
    def ordering(a):
        thr, s, burden=a
        gap=abs(burden-base_burden)
        return (max(0.,gap-.10),-s["matched"],gap,abs(thr-.35))
    picked=min(grid,key=ordering)
    for mode,thr,inner_gap in [("assessment_fixed",.35,np.nan),("assessment_nested",picked[0],picked[2]-base_burden)]:
        row,s=alarms(qt,thr)
        leads=[a["lead_confirm"] for a in row if a["status"]=="matched"]
        outputs.append(dict(model=model,fold=fold,role=mode,threshold=thr,inner_burden_delta=inner_gap,
                            burden=(s["false"]+s["unscored"])/qt.match_id.nunique(),
                            lead_confirm_median=np.median(leads) if leads else np.nan,**s))
        rows.extend(dict(model=model,fold=fold,policy=mode,**a) for a in row)
    return qt


def reliability(p):
    bits=[]
    for model,q in p.groupby("model"):
        valid=q[q.label_status.isin(["event","no_event","unknown"])]
        cond=valid[valid.label_status.isin(["event","no_event"])&valid.conditional_risk.notna()]
        for role,s,t,y in [("q",valid,"coverage",valid.label_status.ne("unknown")),
                           ("pE",valid,"p_event",valid.label_status.eq("event")),
                           ("r",cond,"conditional_risk",cond.label_status.eq("event"))]:
            bins=np.minimum(9,np.floor(10*s[t])).astype(int)
            for i,v in s.groupby(bins):
                bits.append(dict(model=model,quantity=role,bin=i,count=len(v),matches=v.match_id.nunique(),
                                 predicted=v[t].mean(),observed=y.loc[v.index].mean()))
    return pd.DataFrame(bits)


def paired(pred, by, reps):
    from batch5.evaluate import score,ap
    bits=[]
    rng=np.random.default_rng(SEED)
    roster=np.asarray(sorted(pred.match_id.unique()))
    draw=rng.integers(0,len(roster),(reps,len(roster)))
    info={m:by[by.model.eq(m)].set_index("match_id").reindex(roster) for m in by.model.unique()}
    for base in ("H1","M0_refit","EWMA"):
        b=info[base]
        rawb=score(pred[pred.model.eq(base)])
        for m,v in info.items():
            raw=score(pred[pred.model.eq(m)])
            for j in ("BS3","LL3","BS2","LL2","BS_q","BS_pE"):
                z=v[j].to_numpy()-b[j].to_numpy()
                with np.errstate(invalid="ignore"):
                    boots=np.nanmean(z[draw],axis=1)
                    point=float(raw[j].mean()-rawb[j].mean()) if j in raw else float("nan")
                good=boots[np.isfinite(boots)]
                bits.append(dict(model=m,baseline=base,metric=j,point_pooled=point,
                   match_delta=np.nanmean(z) if np.isfinite(z).any() else np.nan,
                   low=float(np.quantile(good,.025)) if len(good) else np.nan,
                   high=float(np.quantile(good,.975)) if len(good) else np.nan,
                   draws=reps,finite_draws=len(good),better=int(np.sum(z<0)),worse=int(np.sum(z>0)),matches=int(np.isfinite(z).sum())))
    # Recompute pooled AP for each complete-match draw against M0.
    base=pred[pred.model.eq("M0_refit")]
    valid=base.label_status.isin(["event","no_event"])&base.conditional_risk.notna()
    base=base[valid].sort_values(["match_id","prediction_origin"])
    targets=base.label_status.eq("event").to_numpy()
    gi={k:np.flatnonzero(base.match_id.to_numpy()==k) for k in roster}
    keys=["match_id","prediction_origin"]
    gathered=[np.concatenate([gi[roster[j]] for j in d]) for d in draw]
    prb=base.conditional_risk.to_numpy()
    ap0=np.array([ap(targets[ix],prb[ix]) for ix in gathered])
    for name in pred.model.unique():
        selected=base[keys].merge(pred.loc[pred.model.eq(name),keys+["conditional_risk"]],on=keys,validate="one_to_one")
        p=selected.conditional_risk.to_numpy()
        ap1=np.array([ap(targets[ix],p[ix]) for ix in gathered])
        rows=ap1-ap0
        finite=rows[np.isfinite(rows)]
        bits.append(dict(model=name,baseline="M0_refit",metric="AP",point_pooled=ap(targets,p)-ap(targets,prb),
                         low=np.quantile(finite,.025),high=np.quantile(finite,.975),draws=reps,finite_draws=len(finite),matches=len(roster)))
    return pd.DataFrame(bits)


def execute(args):
    from batch5 import evaluate as ev, labels
    from batch5.pointfit import CANDIDATES
    from p12_models import (Prefix,fit_point,conditional_fit,apply_conditional,multinomial,multi_predict,axis)
    from batch5.forecast import risk_seed
    from exact_path import distribution
    t0=perf_counter()
    old=args.stage=="old"
    stamp="old_24_exposed" if old else "expanded_time_forward_development"
    fproto=HERE/("protocol_old_dev.json" if old else "protocol_new_dev.json")
    spec=json.loads(fproto.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True,exist_ok=False)
    json_out(args.out/"protocol_lock.json",dict(protocol=spec,sha256=sha(fproto),recorded=datetime.now(timezone.utc).isoformat()))
    games,targets,feats,pts,cohorts,_=load(args.baseline,args.data,args.stage)
    folds=fit_folds(args.baseline,cohorts,args.stage,spec)
    json_out(args.out/"folds.json",folds)
    archived=pd.read_parquet(args.baseline/"p10/held_predictions.parquet") if old else None
    prior=json.loads((args.baseline/"p10/parameters.json").read_text(encoding="utf-8")) if old else None
    family={s.name:s for s in CANDIDATES}
    family["M0_refit"]=family["M0"]
    pointmodels=PUBLIC if old else tuple(x for x in PUBLIC if x not in ("R1","LongD20"))
    if old:
        for w in (0,0.1,10,100): family[f"M0_ridge_x{w}"]=replace(family["M0"],ridge=.10*w)
    pointall=(*pointmodels,*(x for x in family if x.startswith("M0_ridge")))
    headnames=[n for n in HEADS if not old or n in spec["risk_candidates"]]
    risks=[];point_preds=[];parameters=[];trials=[];pol=[];alarms=[];mc=[];learn=[];timing=[]
    roster=[]
    for flow in folds:
        j=flow["fold"]
        tic=perf_counter()
        roles={k:flow[k] for k in ("train","calibration","policy","assessment")}
        if sum(map(len,roles.values()))!=len(set().union(*map(set,roles.values()))):
            raise ValueError("Data roles overlap")
        q={k:pd.concat([targets[m] for m in v],ignore_index=True) for k,v in roles.items() if k!="train"}
        ft={k:get_features(feats,v) for k,v in roles.items() if k!="train"}
        train=pd.concat([pts[k] for k in roles["train"]],ignore_index=True)
        for role,keys in roles.items():
            for k in keys:
                roster.append(dict(fold=j,role=role,match_id=k,cohort=cohorts[k],points=len(pts[k]),
                                   issued=len(targets[k]),segments=len(labels.cardinal(targets[k].assign(
                                   segments=targets[k].segments.map(json.loads)).to_dict("records")))))
        fits={}
        pr={}
        masks={}
        leaf={}
        terminal={}
        for name in pointall:
            fit=fit_point([games[k] for k in roles["train"]],train,name,family.get(name))
            parameters.append(dict(fold=j,role="point",model=name,parameters=fit))
            if not fit["ok"]:
                raise ArithmeticError(f"{name} failed: {fit}")
            for rr in ("train","assessment"):
                for k in roles[rr]:
                    point_preds.append(point_scores(Prefix(games[k],fit),rr,name,j))
            if name not in pointmodels:
                continue
            fits[name]=fit
            pr[name]={}; masks[name]={}; leaf[name]={}; terminal[name]={}
            for rr in q:
                if rr=="calibration" and name not in ("H1","M0_refit"):
                    continue
                a,b,c,d=path(fit,roles[rr],games,targets)
                pr[name][rr]=a;masks[name][rr]=b;leaf[name][rr]=c;terminal[name][rr]=d
            if old and name in ("M0_refit","EWMA","H1"):
                legacy="history" if name=="H1" else "M0" if name=="M0_refit" else name
                if name!="H1":
                    prev=next(f["fit"] for f in prior if f["fold"]==j and f["model"]==legacy)
                    difference=float(np.max(abs(np.asarray(prev["theta"])-np.asarray(fit["theta"]))))
                    if difference>1e-10: raise ValueError("Refitted P10 coefficients differ")
                else:difference=0.
                i=0
                for k in roles["assessment"]:
                    p=Prefix(games[k],fit)
                    for a in targets[k].itertuples():
                        t=int(a.prediction_origin)
                        compare=archived.loc[(archived.model==legacy)&(archived.match_id==k)&
                                             (archived.prediction_origin==t),ev.PROBS].to_numpy()[0]
                        tic_mc=perf_counter()
                        replay=p.observed_paths(t,1000,risk_seed("p10-common",k,t),(10,))[0,0,:3]/1000
                        elapsed_mc=perf_counter()-tic_mc
                        if not np.array_equal(replay,compare):
                            raise ValueError(f"Legacy MC differs {name}/{k}/{t}")
                        for c,category in enumerate(ev.PROBS):
                            val=pr[name]["assessment"][i,c]
                            mc.append(dict(model=name,match_id=k,origin=t,fold=j,category=category,
                                           exact=val,mc=compare[c],difference=val-compare[c],
                                           structural=not masks[name]["assessment"][i,c],
                                           finite_sampling_zero=bool(val>0 and compare[c]==0),
                                           true_outcome=a.label_status,fit_parameter_max_delta=difference,
                                           alert_boundary_change=(val>=.35)!=(compare[c]>=.35) if c==0 else False,
                                           mc_seconds=elapsed_mc if c==0 else 0))
                        i+=1
        shared=masks["H1"]
        for name in pointmodels:
            if any(not np.array_equal(shared[r],v) for r,v in masks[name].items()):
                raise ValueError("Point models disagree on structural reachability.")
        y=q["calibration"].label_status.to_numpy()
        penalty_rules=(.03,) if old else STRENGTHS
        risk_to_keep=[*pointmodels]
        for n in headnames:
            best=[]
            for penalty in penalty_rules:
                pars=conditional_fit(ft["calibration"],y,pr["M0_refit"]["calibration"],n,penalty)
                v=apply_conditional(ft["policy"],pr["M0_refit"]["policy"],n,pars)
                score=loss2(q["policy"],v) if pars["ok"] else np.inf
                best.append((score,penalty,pars))
                trials.append(dict(fold=j,model=n,penalty=penalty,inner_LL2=score,ok=pars["ok"],message=pars["status"]))
            val,p,pars=min(best,key=lambda a:(a[0],-a[1]))
            if not pars["ok"]: raise ArithmeticError(f"Risk model failed: {n}")
            parameters.append(dict(fold=j,role="risk",model=n,penalty=p,parameters=pars))
            pr[n]={r:apply_conditional(ft[r],pr["M0_refit"][r],n,pars) for r in ("policy","assessment")}
            risk_to_keep.append(n)
        for name, projected in (("E4D_raw",False),("E4D_projected",True)):
            best=[]
            for penalty in penalty_rules:
                pars=multinomial(ft["calibration"],y,penalty)
                pred=multi_predict(ft["policy"],pars,shared["policy"] if projected else None)
                score=loss2(q["policy"],pred)
                best.append((score,penalty,pars))
                trials.append(dict(fold=j,model=name,penalty=penalty,inner_LL2=score,ok=pars["ok"],message=pars["status"]))
            val,penalty,pars=min(best,key=lambda a:(a[0],-a[1]))
            if not pars["ok"]: raise ArithmeticError(f"Failed direct classifier {name}")
            pr[name]={r:multi_predict(ft[r],pars,shared[r] if projected else None) for r in ("policy","assessment")}
            parameters.append(dict(fold=j,role="risk",model=name,penalty=penalty,parameters=pars))
            risk_to_keep.append(name)
        head=pr["E4_regularized"]; path_p=pr["dual_point"]
        weight=min((.25,.5,.75),key=lambda w:loss2(q["policy"],w*head["policy"]+(1-w)*path_p["policy"]))
        pr["E7_fusion"]={r:weight*head[r]+(1-weight)*path_p[r] for r in ("policy","assessment")}
        # Full distribution hedge kept as a diagnostic. The common-q
        # conditional comparison is implemented separately in feedback.py.
        risk_to_keep.append("E7_fusion")
        parameters.append(dict(fold=j,role="fusion",model="E7_fusion",weight_direct=weight))
        base_row=result_rows(q["policy"],pr["M0_refit"]["policy"],shared["policy"],"M0_refit",j,stamp)
        _, bp=ev.alarms(base_row,.35)
        burden=(bp["false"]+bp["unscored"])/base_row.match_id.nunique()
        for name in risk_to_keep:
            held=alarm_policy(q,pr[name],shared,name,stamp,j,pol,alarms,burden)
            if name in leaf:
                held[["leaves_event","leaves_no_event","leaves_unknown"]]=leaf[name]["assessment"]
                held["normal_termination_probability"]=terminal[name]["assessment"]
            held["technical_all_available"]=np.isfinite(ft["assessment"].tech).all(1)
            risks.append(held)
        if not old:
            for n in spec["learn_sizes"]:
                if n>len(roles["train"]):continue
                subset=sorted(roles["train"],key=lambda k:rank(k,f"P12-learn-101-{j}"))[:n]
                risk_sub=sorted(roles["calibration"],key=lambda k:rank(k,f"P12-learn-risk-101-{j}"))[:min(n,len(roles["calibration"]))]
                sd=pd.concat([pts[k] for k in subset],ignore_index=True)
                fs=[games[k] for k in subset]
                ss=pd.concat([targets[k] for k in risk_sub],ignore_index=True)
                for name in ("M0_refit","EWMA","E4_regularized"):
                    point_name=name if name!="E4_regularized" else "M0_refit"
                    fit=fit_point(fs,sd,point_name,family.get(point_name))
                    risk,reach,_,_=path(fit,roles["assessment"],games,targets)
                    labeltrain=pd.concat([targets[k] for k in subset],ignore_index=True)
                    pp0,_,_,_=path(fit,subset,games,targets)
                    training_label=labeltrain
                    if name=="E4_regularized":
                        pfit,sup,_,_=path(fit,risk_sub,games,targets)
                        ff=get_features(feats,risk_sub)
                        pars=conditional_fit(ff,ss.label_status.to_numpy(),pfit,name,.03)
                        if not pars["ok"]:raise ArithmeticError("Learning-curve head failed")
                        risk=apply_conditional(ft["assessment"],risk,name,pars)
                        pp0=apply_conditional(ff,pfit,name,pars)
                        training_label=ss
                    h=result_rows(q["assessment"],risk,reach,name,j,stamp)
                    actual=training_label.assign(segments=training_label.segments.map(json.loads))
                    learn.append(dict(fold=j,model=name,n_point_matches=n,training_points=len(sd),
                                      n_risk_matches=training_label.match_id.nunique(),
                                      distinct_event_segments=len(labels.cardinal(actual.to_dict("records"))),
                                      positive_windows=int(training_label.label_status.eq("event").sum()),
                                      train_LL2=loss2(training_label,pp0),**metrics(h)))
        timing.append({"fold":j,"seconds":perf_counter()-tic,"assessment":len(roles["assessment"]),
                       "point_fits":len(pointall),"risk_models":len(risk_to_keep)})
        print(f"{args.stage} fold {j}: {timing[-1]}",flush=True)
    risks=pd.concat(risks,ignore_index=True)
    base=risks[risks.model.eq("M0_refit")].sort_values(ev.KEY)
    for name,q in risks.groupby("model"):
        pd.testing.assert_frame_equal(base[ev.KEY+["label_status"]].reset_index(drop=True),
                                      q.sort_values(ev.KEY)[ev.KEY+["label_status"]].reset_index(drop=True))
        legal=~q.label_status.eq("censored")
        for category in ("event","no_event","unknown"):
            if (legal&q.label_status.eq(category)&~q[f"reachable_{category}"]).any():
                raise ValueError(f"Actual class outside legal support: {name}/{category}")
    points=pd.concat(point_preds,ignore_index=True)
    scores=pd.DataFrame([dict(model=name,**metrics(q)) for name,q in risks.groupby("model")])
    by=pd.DataFrame([dict(model=name,match_id=k,cohort=q.cohort.iloc[0],**metrics(q))
                     for (name,k),q in risks.groupby(["model","match_id"])])
    pair=paired(risks,by,args.bootstrap)
    pp=points.groupby(["fold","role","model","match_id","server"],as_index=False).agg(
        points=("LL","size"),LL=("LL","mean"),Brier=("Brier","mean"),bias=("residual","mean"))
    stability=[]
    for (m,k,server),x in points[points.role.eq("assessment")].groupby(["model","match_id","server"]):
        r=x.sort_values("point_no").residual
        mid=len(r)//2
        stability.append(dict(model=m,match_id=k,server=server,lag1=r.autocorr(),early=r.iloc[:mid].mean(),late=r.iloc[mid:].mean()))
    tables={"point_level_scores":pp,"point_residual_audit":pd.DataFrame(stability),"scores":scores,
            "by_match":by,"paired":pair,"policies":pd.DataFrame(pol),"alerts":pd.DataFrame(alarms),
            "hyperparameter_trials":pd.DataFrame(trials),"learning_curve":pd.DataFrame(learn),
            "match_roles":pd.DataFrame(roster),"calibration":reliability(risks)}
    if mc:tables["mc_vs_exact"]=pd.DataFrame(mc)
    if not old:
        tables["technical_common"]=pd.DataFrame([dict(model=n,**metrics(x)) for n,x in
            risks[risks.technical_all_available].groupby("model")])
        tables["event_block_scores"]=pd.DataFrame([dict(model=n,cohort=c,**metrics(x)) for (n,c),x in risks.groupby(["model","cohort"])])
    for name,tab in tables.items():
        if len(tab):tab.to_csv(args.out/(name+".csv"),index=False)
    risks.to_parquet(args.out/"predictions.parquet",index=False)
    points.to_parquet(args.out/"point_predictions.parquet",index=False)
    json_out(args.out/"parameters.json",parameters)
    json_out(args.out/"run_summary.json",dict(stage=args.stage,elapsed=perf_counter()-t0,folds=timing,
             platform=platform.platform(),python=sys.version,command=sys.argv,draws=args.bootstrap,
             official_seven_opened=False,new_test_outcomes_opened=False,
             inputs={str(a.name):sha(a) for a in [args.baseline/"sync_manifest.json",args.baseline/"inputs/model_inputs.parquet",
                     *( [args.data/"expanded_development.parquet",args.data/"split_manifest.json"] if not old else [])]}))
    print(scores[["model","n3","n2","BS3","BS2","LL2","AP"]].to_string(index=False),flush=True)


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("stage",choices=["old","new"])
    a.add_argument("--baseline",type=Path,required=True)
    a.add_argument("--data",type=Path)
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--bootstrap",type=int,default=2000)
    u=a.parse_args()
    if u.stage=="new" and u.data is None:a.error("new stage needs --data")
    sys.path.insert(0,str(u.baseline.resolve()/"src"))
    execute(u)
