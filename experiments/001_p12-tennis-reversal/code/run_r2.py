"""Recompute the fixed P12-R2 remediation contrasts on admissible inputs."""
import argparse
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from run_p12 import (alarm_policy, get_features, json_out, load, loss2, metrics, path,
                     point_scores, rank, reliability, result_rows)
from sync import sha

ROLES=("train","calibration","policy","assessment")
HEADS=("E4_base","E4_regularized","E4_base_tech","E4_dynamic_tech")


def revised_folds(locked,cohorts):
    all_old=set().union(*(set(f[r]) for f in locked for r in ROLES))
    new=set(cohorts)-all_old
    order=["2021-frenchopen","2023-wimbledon","2023-usopen","2024-roland-garros-charting","2024-wimbledon"]
    output=[]
    for original in locked:
        f={**original,**{r:list(original[r]) for r in ROLES}}
        date=order.index(f["assessment_event"])
        for e in order[:date]:
            add=sorted((k for k in new if cohorts[k]==e),key=lambda k:rank(k,"time-roles-v1"))
            for i,k in enumerate(add):
                f["train" if i%10<5 else "calibration" if i%10<8 else "policy"].append(k)
        f["assessment"] += sorted(k for k in new if cohorts[k]==f["assessment_event"])
        for r in ROLES:
            f[r].sort()
        assert sum(len(f[r]) for r in ROLES)==len(set().union(*(set(f[r]) for r in ROLES)))
        assert all(order.index(cohorts[k])<date for r in ROLES[:-1] for k in f[r])
        assert all(cohorts[k]==f["assessment_event"] for k in f["assessment"])
        output.append(f)
    return output


def run(a):
    from batch5 import evaluate as ev, labels
    from batch5.pointfit import CANDIDATES
    from exact_path import distribution
    from feedback import apply_axis,binary_head,grids_ft
    from p12_models import (FIX,Prefix,RolePrefix,apply_conditional,conditional_fit,
                            fit_point,transform_tech,x_for)
    start=perf_counter()
    a.out.mkdir(parents=True,exist_ok=False)
    protocol=Path(__file__).with_name("protocol_r2.json")
    locked=json.loads((a.first_phase/"expanded_development/folds.json").read_text(encoding="utf-8"))
    games,targets,feats,pts,cohorts,_=load(a.baseline,a.input,"new",reference=a.reference)
    planned=revised_folds(locked,cohorts)
    if a.group=="B" and any(p!=q for p,q in zip(planned,locked,strict=True)):
        raise ValueError("R2-B split changed")
    json_out(a.out/"folds.json",planned)
    json_out(a.out/"protocol_lock.json",dict(sha256=sha(protocol),group=a.group,reference=a.reference,
                                           configuration=json.loads(protocol.read_text())))
    from qualify import TEST_RESERVE
    lock=json.loads((a.input/"split_manifest.json").read_text())
    allowed=set(lock["previously_contacted_external"]+lock["new_development"])
    if any(k.startswith(TEST_RESERVE["cohort"]) for k in allowed):
        raise ValueError("Test reservation violation")
    tech_columns=["match_id","point_no","Speed_KMH_p1_delta","Speed_KMH_p2_delta","ServeNumber_p1_delta","ServeNumber_p2_delta"]
    tech_data=pd.read_parquet(a.input/"expanded_development.parquet",columns=tech_columns,
                              filters=[("match_id","in",sorted(allowed))])
    tech_data={k:d.sort_values("point_no") for k,d in tech_data.groupby("match_id")}
    pred=[]; preds_common=[]; ps=[]; pol=[]; alerts=[]; pars=[]; trials=[]; role_counts=[]
    for f,old in zip(planned,locked,strict=True):
        i=f["fold"]; assessment=f["assessment"]; common=set(old["assessment"])
        print(f"{a.group}/{a.reference}/{i}: {len(assessment)} assessment",flush=True)
        roles={k:f[k] for k in ("calibration","policy","assessment")}
        q={r:pd.concat([targets[k] for k in keys],ignore_index=True) for r,keys in roles.items()}
        for r in ROLES:
            labs=pd.concat([targets[k] for k in f[r]],ignore_index=True)
            n=len(labels.cardinal(labs.assign(segments=labs.segments.map(json.loads)).to_dict("records")))
            role_counts.append(dict(fold=i,role=r,matches=len(f[r]),points=sum(len(pts[k]) for k in f[r]),
                                    issued=len(labs),segments=n))
        support={}
        path_p={}
        public=("H1","M0_refit","EWMA") if a.reference=="legacy" else ("H1",)
        specs={s.name:s for s in CANDIDATES}
        train=pd.concat([pts[k] for k in f["train"]],ignore_index=True)
        for name in public:
            actual="M0" if name=="M0_refit" else name
            fit=fit_point([games[k] for k in f["train"]],train,actual,specs.get(actual))
            if not fit["ok"]:raise ArithmeticError(f"Point fit failure: {name}")
            pars.append(dict(fold=i,model=name,component="point",parameters=fit))
            path_p[name]={}
            for r,keys in roles.items():
                p,s,_,_=path(fit,keys,games,targets)
                if r not in support:support[r]=s
                if not np.array_equal(s,support[r]):raise ValueError("Reference-dependent reachability")
                path_p[name][r]=p
            ps.extend(point_scores(Prefix(games[k],fit),"assessment",name,i) for k in assessment)
        path_p["role_Beta"]={}
        pars.append(dict(fold=i,model="role_Beta",component="point",kappa=144))
        for r in ("policy","assessment"):
            pp=[RolePrefix(games[k],144) for k in roles[r]]
            result=[distribution(x,targets[x.game.key].prediction_origin) for x in pp]
            if not np.array_equal(support[r],np.concatenate([u["support"] for u in result])):
                raise ArithmeticError("Beta reachability changed")
            path_p["role_Beta"][r]=np.concatenate([u["p"] for u in result])
            if r=="assessment":ps.extend(point_scores(x,r,"role_Beta",i) for x in pp)
        if a.reference=="legacy":
            ft={r:get_features(feats,v) for r,v in roles.items()}
            tf={r:grids_ft(games,targets,feats,v,tech_data)[1] for r,v in roles.items()}
            y=q["calibration"].label_status.to_numpy()
            m0=path_p["M0_refit"]
            for name in HEADS:
                options=[]
                for lam in (.003,.03,.3):
                    param=conditional_fit(ft["calibration"],y,m0["calibration"],name,lam)
                    v=apply_conditional(ft["policy"],m0["policy"],name,param)
                    value=loss2(q["policy"],v) if param["ok"] else np.inf
                    options.append((value,-lam,param))
                    trials.append(dict(fold=i,model=name,lambda_avg=lam,policy_LL2=value,ok=param["ok"]))
                _,penalty,param=min(options,key=lambda z:z[:2])
                if not param["ok"]:raise ArithmeticError(name)
                pars.append(dict(fold=i,model=name,component="risk",lambda_avg=-penalty,parameters=param))
                path_p[name]={r:apply_conditional(ft[r],m0[r],name,param) for r in ("policy","assessment")}
            hist=path_p["H1"]
            for name in ("H1_conditional_head","H1_serve_tech"):
                x={r:x_for(ft[r],"E4_regularized") for r in roles}
                if name=="H1_serve_tech":
                    x={r:np.c_[mat,transform_tech(tf[r])] for r,mat in x.items()}
                options=[]
                for lam in (.03,.3):
                    param=binary_head(x["calibration"],y,hist["calibration"],lam,"r")
                    v=apply_axis(x["policy"],hist["policy"],param,"r")
                    value=loss2(q["policy"],v)
                    options.append((value,lam,param))
                    trials.append(dict(fold=i,model=name,lambda_avg=lam,policy_LL2=value,ok=param["ok"]))
                _,lam,param=min(options,key=lambda z:z[0])
                if not param["ok"]:raise ArithmeticError(name)
                pars.append(dict(fold=i,model=name,component="risk",lambda_avg=lam,parameters=param))
                path_p[name]={r:apply_axis(x[r],hist[r],param,"r") for r in ("policy","assessment")}
            present=np.isfinite(ft["assessment"].tech).all(1)
            serve_present=np.isfinite(tf["assessment"]).all(1)
        else:
            # Fixed .35 is always reported; reuse legacy M0 inner burden
            # to make the updated-reference nested working points comparable.
            p=pd.read_csv(a.legacy_run/"policies.csv")
            base_burden=p.query("fold==@i and model=='M0_refit' and role=='policy_frontier_inner' and threshold==0.35").burden.item()
            present=serve_present=np.full(len(q["assessment"]),False)
        if a.reference=="legacy":
            base=result_rows(q["policy"],path_p["M0_refit"]["policy"],support["policy"],"M0_refit",i,a.group)
            _,bp=ev.alarms(base,.35)
            base_burden=(bp["false"]+bp["unscored"])/base.match_id.nunique()
        hold=q["assessment"].match_id.isin(common).to_numpy()
        for name,current in path_p.items():
            values={r:current[r] for r in ("policy","assessment")}
            z=alarm_policy(q,values,support,name,a.group,i,pol,alerts,base_burden)
            z["old_assessment_key"]=hold
            z["technical_all_available"]=present
            z["serve_technical_all_available"]=serve_present
            pred.append(z)
            h=z.loc[hold]
            for row in [r for r in pol if r["fold"]==i and r["model"]==name and r["role"].startswith("assessment")]:
                _,pp=ev.alarms(h,row["threshold"])
                preds_common.append(dict(model=name,fold=i,role=row["role"],threshold=row["threshold"],
                    burden=(pp["false"]+pp["unscored"])/len(common),**pp))
    p=pd.concat(pred,ignore_index=True)
    for name,x in p.groupby("model"):
        if x.duplicated(ev.KEY).any():raise ValueError(f"Duplicate {name} keys")
        for j,col in enumerate(ev.PROBS):
            if (x[col].gt(0)&~x[f"reachable_{['event','no_event','unknown'][j]}"]).any():
                raise ArithmeticError(f"Unsupported probability in {name}")
    p.to_parquet(a.out/"predictions.parquet",index=False)
    pd.concat(ps,ignore_index=True).to_parquet(a.out/"point_predictions.parquet",index=False)
    g=p[p.old_assessment_key]
    def summaries(fr,keys):
        return pd.DataFrame([dict(zip(keys,k if isinstance(k,tuple) else (k,),strict=True),**metrics(x))
                             for k,x in fr.groupby(keys)])
    for name,frame in dict(scores=summaries(p,["model"]),common_scores=summaries(g,["model"]),
            event_scores=summaries(p,["model","cohort"]),by_match=summaries(p,["model","match_id","cohort"]),
            technical_common=summaries(p[p.technical_all_available],["model"]),
            serve_technical_common=summaries(p[p.serve_technical_all_available],["model"]),
            reliability=reliability(p),policies=pd.DataFrame(pol),common_policies=pd.DataFrame(preds_common),
            alerts=pd.DataFrame(alerts),role_counts=pd.DataFrame(role_counts),trials=pd.DataFrame(trials)).items():
        frame.to_csv(a.out/f"{name}.csv",index=False)
    json_out(a.out/"parameters.json",pars)
    json_out(a.out/"run_summary.json",dict(elapsed=perf_counter()-start,args=sys.argv,platform=platform.platform(),
        python=sys.version,official_seven_opened=False,usopen24_opened=False,input_sha256=sha(a.input/"expanded_development.parquet"),
        assessment_matches=p.match_id.nunique(),assessment_origins=len(p)//p.model.nunique()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ("baseline","input","out","first-phase"):
        parser.add_argument("--"+n,required=True,type=Path)
    parser.add_argument("--group",choices=("B","C"),required=True)
    parser.add_argument("--reference",choices=("legacy","updated","delayed"),default="legacy")
    parser.add_argument("--legacy-run",type=Path)
    args=parser.parse_args()
    if args.reference!="legacy" and args.legacy_run is None:parser.error("Supply legacy burden run")
    sys.path.insert(0,str(args.baseline.resolve()/"src"))
    run(args)
