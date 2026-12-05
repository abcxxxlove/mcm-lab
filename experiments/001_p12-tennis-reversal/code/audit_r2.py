"""Compare R2 variants on explicit common keys and audit temporal qualification."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

KEY=["match_id","prediction_origin","origin_direction","horizon"]
METRICS=("LL2","BS2","LL3","BS3")


def align(a,b):
    a=a.sort_values(KEY).reset_index(drop=True); b=b.sort_values(KEY).reset_index(drop=True)
    if a.duplicated(KEY).any() or b.duplicated(KEY).any():raise ValueError("Nonunique evaluation keys")
    z=a.merge(b,on=KEY,how="inner",suffixes=("_a","_b"),validate="one_to_one")
    if not z.label_status_a.equals(z.label_status_b):raise ValueError("Same key changed target")
    return z,a,b


def paired_rows(a,b,tag,seed=20241212,reps=2000):
    from batch5 import evaluate as ev
    z,a,b=align(a,b)
    keep=z[KEY]
    aa=ev.score(a.merge(keep,on=KEY,validate="one_to_one"))
    bb=ev.score(b.merge(keep,on=KEY,validate="one_to_one"))
    if not aa[KEY].equals(bb[KEY]):raise ValueError("Scoring qualification drift")
    rng=np.random.default_rng(seed)
    roster=z.match_id.drop_duplicates().tolist()
    cohort=z[["match_id","cohort_a"]].drop_duplicates().set_index("match_id").reindex(roster).cohort_a
    groups=[np.flatnonzero(cohort.to_numpy()==e) for e in sorted(cohort.unique())]
    plain=rng.integers(0,len(roster),(reps,len(roster)))
    strat=np.concatenate([rng.choice(g,(reps,len(g)),replace=True) for g in groups],axis=1)
    cluster=[np.concatenate([groups[j] for j in row]) for row in np.ndindex(*(len(groups),)*len(groups))]
    bits=[]; sens=[]
    for metric in METRICS:
        d=aa[["match_id",metric]].copy()
        if not np.array_equal(aa[metric].isna(),bb[metric].isna()):
            raise ValueError("Conditional scoreability differs")
        d["diff"]=aa[metric]-bb[metric]
        t=d.groupby("match_id").agg(total=("diff","sum"),n=("diff","count")).reindex(roster,fill_value=0)
        total,n=t.total.to_numpy(),t.n.to_numpy()
        m=np.divide(total,n,out=np.full(len(n),np.nan),where=n>0)
        with np.errstate(divide="ignore",invalid="ignore"):
            draw_weighted=lambda draw: np.sum(total[draw],axis=-1)/np.sum(n[draw],axis=-1)
            draw_equal=lambda draw: np.nanmean(m[draw],axis=-1)
            for method,draw in (("matches",plain),("within_event",strat),("event_combinations",cluster)):
                for estimator,point,fun in (("point_pooled",total.sum()/n.sum(),draw_weighted),
                                            ("match_equal",np.nanmean(m),draw_equal)):
                    v=np.array([fun(x) for x in draw]) if method=="event_combinations" else fun(draw)
                    v=v[np.isfinite(v)]
                    bits.append(dict(comparison=tag,metric=metric,estimator=estimator,value=point,
                        method=method,draws=len(draw),finite_draws=len(v),seed=seed,n_points=n.sum(),
                        n_matches=int((n>0).sum()),n_excluded=int((n==0).sum()),n_events=len(groups),
                        low=np.quantile(v,.025),high=np.quantile(v,.975),level=.95,direction="candidate minus comparator"))
        for group in sorted(cohort.unique()):
            ix=np.flatnonzero(cohort.to_numpy()==group)
            for scope,mask in (("only_event",ix),("leave_event_out",np.setdiff1d(np.arange(len(n)),ix))):
                sens.append(dict(comparison=tag,metric=metric,event=group,scope=scope,matches=int((n[mask]>0).sum()),
                                 n_points=int(n[mask].sum()),point_pooled=draw_weighted(mask),match_equal=draw_equal(mask)))
    return bits,sens


def temporal(first, second, out):
    from p12_models import TECH
    serve=[f"{field}_p{i}_delta" for field in ("Speed_KMH","ServeNumber") for i in (1,2)]
    keys=["match_id","point_no"]
    allowed=json.loads((second/"split_manifest.json").read_text())
    roster=sorted(set(allowed["previously_contacted_external"]+allowed["new_development"]))
    columns=[*keys,"cohort",*TECH,*serve]
    filt=[("match_id","in",roster)]
    a=pd.read_parquet(first/"expanded_development.parquet",columns=columns,filters=filt)
    b=pd.read_parquet(second/"expanded_development.parquet",columns=columns,filters=filt)
    qw=a.merge(b,on=keys,validate="one_to_one",suffixes=("_a","_b"))
    if len(qw)!=len(a) or len(a)!=len(b):raise ValueError("R2-B source roster inconsistency")
    result=[]
    origins=pd.read_parquet(out.parent/"run_b_legacy/predictions.parquet",columns=["match_id","prediction_origin","model"],
                            filters=[("model","=","H1")]).rename(columns={"prediction_origin":"point_no"})
    for k in (*TECH,*serve):
        ka,kb=k+"_a",k+"_b"
        qw["changed"]=~np.isclose(qw[ka],qw[kb],atol=1e-12,rtol=0,equal_nan=True)
        z=qw[qw.changed]
        for scope,data in (("all_completed_points",z),("B_assessment_published",z.merge(origins[keys],on=keys))):
            for name,r in data.groupby("cohort_a"):
                result.append(dict(field=k,cohort=name,scope=scope,points=len(r),matches=r.match_id.nunique(),
                    new_missing=int((r[ka].notna()&r[kb].isna()).sum()),
                    newly_available=int((r[ka].isna()&r[kb].notna()).sum())))
    pd.DataFrame(result).to_csv(out/"temporal_feature_impact.csv",index=False)


def common_technical(a,b,out):
    from run_p12 import metrics
    rows=[]
    for n in ("E4_base_tech","E4_dynamic_tech","H1_serve_tech"):
        old=a[a.model.eq(n)];new=b[b.model.eq(n)]
        marker="novel_tech_available" if n=="H1_serve_tech" else "technical_all_available"
        marker_b="serve_technical_all_available" if n=="H1_serve_tech" else "technical_all_available"
        z,_,_=align(old.assign(available=old[marker].eq(True)),new.assign(available=new[marker_b].eq(True)))
        for scope,k in (("all",z),("joint_available",z[z.available_a&z.available_b])):
            for phase,f in (("A",old),("B",new)):
                hold=f.merge(k[KEY],on=KEY,validate="one_to_one")
                if len(hold):
                    rows.append(dict(model=n,phase=phase,scope=scope,matches=hold.match_id.nunique(),**metrics(hold)))
    pd.DataFrame(rows).to_csv(out/"technical_ab_common.csv",index=False)


def run(work,first,out):
    out.mkdir(parents=True,exist_ok=False)
    table=lambda p:pd.read_parquet(p/"predictions.parquet")
    new=table(first/"expanded_development")
    fb=table(first/"feedback_verified")
    a=pd.concat([new[~new.model.isin(fb.model)],fb],ignore_index=True)
    b=table(work/"run_b_legacy")
    c=table(work/"run_c_legacy")
    u=table(work/"run_c_updated")
    d=table(work/"run_c_delayed")
    old1=fb[fb.model.eq("role_Beta")]
    old0=fb[fb.model.eq("H1")]
    for name in ("H1","M0_refit","EWMA","role_Beta"):
        z,ax,bx=align(a[a.model.eq(name)],b[b.model.eq(name)])
        if len(z)!=len(ax) or len(z)!=len(bx):raise ValueError("A/B public key change")
        for f in ("p_event","p_no_event","p_unknown"):
            np.testing.assert_allclose(z[f+"_a"],z[f+"_b"],rtol=1e-9,atol=1e-10)
    bits=[];sens=[]
    comparisons=[(old1,old0,"A_original_Beta_minus_H1")]
    for name in sorted(set(b.model)&set(a.model)):
        comparisons.extend([(b[b.model.eq(name)],a[a.model.eq(name)],"B_minus_A/"+name),
                            (c[c.model.eq(name)],b[b.model.eq(name)],"C_minus_B/"+name)])
    for name in ("H1","role_Beta"):
        comparisons.extend([(u[u.model.eq(name)],c[c.model.eq(name)],"Updated_minus_Legacy/"+name),
                            (d[d.model.eq(name)],u[u.model.eq(name)],"Delayed_minus_Updated/"+name)])
    for s,k in ((c,"Legacy"),(u,"Updated")):
        for bench in (("H1","M0_refit","EWMA") if k=="Legacy" else ("H1",)):
            comparisons.append((s[s.model.eq("role_Beta")],s[s.model.eq(bench)],k+"_Beta_minus_"+bench))
    for x,y,key in comparisons:
        r,s=paired_rows(x,y,key)
        bits.extend(r);sens.extend(s)
    pd.DataFrame(bits).to_csv(out/"paired.csv",index=False)
    pd.DataFrame(sens).to_csv(out/"event_sensitivity.csv",index=False)
    common_technical(a,b,out)
    temporal(first/"qualification_feedback",work/"input_b",out)
    print(f"Audited {len(comparisons)} paired contrasts")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for n in ("baseline","work","first-phase","out"):p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args()
    sys.path.insert(0,str(a.baseline.resolve()/"src"))
    run(a.work,a.first_phase,a.out)
