"""Collect observed failure cases, legal random reference and publication-ready figures."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit

from run_p12 import CFG, LABEL_VERSION, load, metrics, json_out


def random_reference(games,targets,out):
    from batch5 import labels
    from batch8b.portable import score_graph
    rng=np.random.default_rng(20241212)
    rows=[]
    for k,g in games.items():
        for j in range(-1,20):
            if j==-1:
                y,s=g.y,g.s+1
                l=targets[k]
                contrast=g.contrast
            else:
                _,edges,_,server,_,_=score_graph(g.rule)
                pos=int(g.position[0])
                yy=[];ss=[]
                while pos>=0 and len(yy)<1500:
                    a=int(rng.random()<expit(g.base[pos]))
                    yy.append(a);ss.append(server[pos]+1)
                    pos=edges[pos,1-a]
                if pos>=0:raise ArithmeticError(f"Reference did not finish: {k}")
                y,s=np.asarray(yy),np.asarray(ss)
                fake=pd.DataFrame(dict(match_id="sim-"+k,y=y,server=s,split="synthetic_fixed_ability"))
                raw=labels.series(fake,CFG,LABEL_VERSION,raw=True)[0]
                l=pd.DataFrame(raw)
                if len(l): l["segments"]=l.segments.map(json.dumps)
                contrast=labels.windows(y,s,CFG)[0]
            moments=contrast[np.isfinite(contrast)]
            cls=l.get("label_status",pd.Series(dtype=str))
            rows.append(dict(match_id=k,replicate=j,role="observed" if j<0 else "legal_fixed_ability_simulation",
                points=len(y),published=len(l),event=int(cls.eq("event").sum()),no_event=int(cls.eq("no_event").sum()),
                unknown=int(cls.eq("unknown").sum()),censored=int(cls.eq("censored").sum()),
                distinct_segments=len({tuple(u) for s in l.get("segments",[]) for u in json.loads(s)}),
                range_eligible_windows=float(np.ptp(moments)) if len(moments) else np.nan,
                mean_abs_eligible_window=float(abs(moments).mean()) if len(moments) else np.nan))
    pd.DataFrame(rows).to_csv(out/"legal_random_reference.csv",index=False)


def old_audit(games,targets,frames,old,out):
    from batch5 import evaluate as ev, labels
    rs=pd.read_parquet(old/"predictions.parquet")
    a=rs[rs.model.eq("M0_refit")].copy()
    a["threshold_distance"]=a.p_event-.35
    a["normal_end_within_H10"]=[bool(games[k].position[-1]<0 and len(games[k].y)-t<=10)
                                 for k,t in zip(a.match_id,a.prediction_origin)]
    a["absolute_contrast"]=a.obs_contrast.abs()
    a["role_minimum"]=np.minimum(a.opportunities1,a.opportunities2)
    a["true_E"]=a.label_status.eq("event")
    a["true_known"]=a.label_status.isin(["event","no_event"])
    a.to_csv(out/"origin_error_audit.csv",index=False)
    all_labels=[]
    for k,g in games.items():
        f=frames[k].assign(split=targets[k].split.iloc[0])
        rows=pd.DataFrame(labels.series(f,CFG,LABEL_VERSION)[0])
        rows=rows[rows.event_definition.eq("anchor")&rows.horizon.eq(10)].copy()
        rows["segments"]=rows.segments.map(json.dumps)
        all_labels.append(rows)
    pd.concat(all_labels,ignore_index=True).to_parquet(out/"common_origin_index_all.parquet",index=False)
    detail=pd.read_csv(old/"alerts.csv")
    p=detail[detail.model.eq("M0_refit")&detail.policy.eq("assessment_fixed")]
    items=[]
    for label in ("matched","false","missed_event","unscored"):
        q=p[p.status.eq(label)].drop_duplicates("match_id").head(2)
        for v in q.to_dict("records"):
            k=v["match_id"]; d=v["origin_direction"]
            if pd.isna(v["prediction_origin"]):
                h=a[a.match_id.eq(k)&a.origin_direction.eq(d)&
                    a.prediction_origin.ge(v["confirmation"]-10)&a.prediction_origin.lt(v["segment_start"])].copy()
                h=h[h.segments.map(lambda x:(int(v["segment_start"]),int(v["confirmation"]),int(-d)) in
                                   {tuple(xx) for xx in json.loads(x)})]
                z=h.sort_values("p_event",ascending=False).iloc[0]
            else:
                z=a[a.match_id.eq(k)&a.prediction_origin.eq(v["prediction_origin"])].iloc[0]
            r=rs[rs.model.eq("E3_double_scale")&rs.match_id.eq(k)&rs.prediction_origin.eq(z.prediction_origin)].iloc[0]
            g=games[k]; t=int(z.prediction_origin)
            at=g.position[t]
            _,_,_,servers,_,_=__import__("batch8b.portable",fromlist=["score_graph"]).score_graph(g.rule)
            mask=g.s[t-12:t]==0
            items.append(dict(case=label,match_id=k,origin=t,direction=d,
                set_gap=g.z[at,0],game_gap=g.z[at,1],next_server=int(servers[at]+1),H1_next_probability=expit(g.base[at]),
                label=z.label_status,window_role1=int(mask.sum()),window_role2=int((~mask).sum()),
                player1_wins_role1=int(g.y[t-12:t][mask].sum()),player1_wins_role2=int(g.y[t-12:t][~mask].sum()),
                contrast=z.obs_contrast,run=z.confirmed_run_count,three_prob_E=z.p_event,three_prob_N=z.p_no_event,
                three_prob_U=z.p_unknown,q=z.coverage,r=z.conditional_risk,E3_q=r.coverage,E3_r=r.conditional_risk,
                E3_pE=r.p_event,legal_leaves_E=z.leaves_event,legal_leaves_N=z.leaves_no_event,
                legal_leaves_U=z.leaves_unknown,confirmation=v["confirmation"],alert_threshold=.35,
                threshold_crossed=bool(z.p_event>=.35),eligible=bool(z.publish)))
    unknown=a[a.label_status.eq("unknown")].sort_values("p_unknown",ascending=False).drop_duplicates("match_id").head(2)
    for r in unknown.itertuples():
        items.append(dict(case="opportunity_unknown_later",match_id=r.match_id,origin=r.prediction_origin,
            direction=r.origin_direction,label=r.label_status,window_role1=r.opportunities1,window_role2=r.opportunities2,
            contrast=r.obs_contrast,q=r.coverage,r=r.conditional_risk,three_prob_E=r.p_event,
            three_prob_N=r.p_no_event,three_prob_U=r.p_unknown,eligible=bool(r.publish),alert_threshold=.35,
            threshold_crossed=r.p_event>=.35))
    pd.DataFrame(items).to_csv(out/"event_error_cases.csv",index=False)
    return a,rs,items


def extra_scores(new,feedback,out):
    from batch5.evaluate import score
    report=[]
    for root in (new,feedback):
        if not (root/"predictions.parquet").exists():continue
        s=pd.read_parquet(root/"predictions.parquet")
        v={m:score(q) for m,q in s.groupby("model")}
        rng=np.random.default_rng(20241212)
        ids=sorted(s.match_id.unique())
        boot=rng.integers(0,len(ids),(2000,len(ids)))
        for base in ("H1","EWMA","M0_refit"):
            for m,row in v.items():
                for name in ("LL2","BS2","LL3","BS3"):
                    a=row.groupby("match_id")[name].agg(["sum","count"]).reindex(ids,fill_value=0)
                    b=v[base].groupby("match_id")[name].agg(["sum","count"]).reindex(ids,fill_value=0)
                    sa=a["sum"].to_numpy()[boot].sum(1)
                    sb=b["sum"].to_numpy()[boot].sum(1)
                    na=a["count"].to_numpy()[boot].sum(1)
                    nb=b["count"].to_numpy()[boot].sum(1)
                    with np.errstate(divide="ignore",invalid="ignore"):
                        delta=sa/na-sb/nb
                    good=delta[np.isfinite(delta)]
                    cohorts=s[["match_id","cohort"]].drop_duplicates().set_index("match_id").reindex(ids)
                    leave=[row[~row.match_id.isin(cohorts.index[cohorts.cohort.eq(c)])][name].mean()-
                           v[base][~v[base].match_id.isin(cohorts.index[cohorts.cohort.eq(c)])][name].mean()
                           for c in cohorts.cohort.unique()]
                    report.append(dict(stage=root.name,model=m,baseline=base,metric=name,draws=len(delta),
                        finite_draws=len(good),point_delta=row[name].mean()-v[base][name].mean(),
                        point_low=np.quantile(good,.025) if len(good) else np.nan,
                        point_high=np.quantile(good,.975) if len(good) else np.nan,
                        leave_event_min=np.min(leave),leave_event_max=np.max(leave)))
    pd.DataFrame(report).to_csv(out/"point_pooled_paired.csv",index=False)


def figures(a,rs,items,old,new,feedback,folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    names=dict(H1="Historical legal paths", M0_refit="Score-context paths",
               EWMA="Exponentially weighted residual paths",dual_point="Two-scale point paths",
               E3_double_scale="Two-scale risk offset", E4_regularized="Regularized risk offset",
               E4D_projected="Projected multinomial", role_Beta="Serve-role Bayesian update",
               H1_spline_head="Historical path + spline", H1_HistGradientBoosting="Historical path + shallow trees")
    pa=pd.read_parquet(old/"point_predictions.parquet")
    scores_old=pd.read_csv(old/"scores.csv")
    s=pd.read_csv(new/"scores.csv")
    mc=pd.read_csv(old/"mc_vs_exact.csv").query("category=='p_event'")
    curve=pd.read_csv(new/"learning_curve.csv")
    q=pd.read_csv(new/"calibration.csv")
    pol=pd.read_csv(new/"policies.csv")
    if feedback.exists():
        sf=pd.read_csv(feedback/"scores.csv")
        sf=sf[~sf.model.isin(s.model)]
        s=pd.concat([s,sf],ignore_index=True)
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(folder/f"{name}.png",dpi=180,bbox_inches="tight")
        fig.savefig(folder/f"{name}.pdf",bbox_inches="tight")
        plt.close(fig)
    tag=["H1","M0_refit","EWMA","dual_point","E3_double_scale","E4_regularized","E4D_projected"]
    if feedback.exists():tag+=["role_Beta","H1_spline_head","H1_HistGradientBoosting"]
    show=s.set_index("model").reindex(tag)
    fig,axs=plt.subplots(1,2,figsize=(10,4.6))
    for ax,k in zip(axs,("LL2","BS3")):
        v=show[k]
        ax.barh([names.get(j,j) for j in v.index],v-show.loc["H1",k],color="#27747c")
        ax.invert_yaxis()
        ax.axvline(0,color="#999999")
        ax.set_xlabel(f"{k} difference vs historical legal paths")
    save(fig,"01_risk_candidates")
    fig,axs=plt.subplots(1,2,figsize=(9,4))
    for m,v in mc.groupby("model"):
        axs[0].hist(v.difference,bins=np.linspace(-.065,.065,40),histtype="step",label=m,linewidth=1.5)
        z=v[(v.mc.between(.29,.41))|(v.exact.between(.29,.41))]
        axs[1].scatter(z.mc,z.exact,label=m,alpha=.42,s=10)
    axs[0].set(xlabel="Exact minus Monte Carlo event probability",ylabel="Forecast origins")
    axs[1].set(xlabel="Monte Carlo p(E)",ylabel="Exact p(E)")
    axs[0].legend(frameon=False)
    axs[1].axhline(.35,color="black",linewidth=.7)
    axs[1].axvline(.35,color="black",linewidth=.7)
    save(fig,"02_monte_carlo")
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    show_pts=pa[pa.model.str.startswith("M0_ridge")|pa.model.eq("M0_refit")].copy()
    show_pts["ridge"]=show_pts.model.map(dict(zip(
        ["M0_ridge_x0","M0_ridge_x0.1","M0_refit","M0_ridge_x10","M0_ridge_x100"],range(5))))
    for role,v in show_pts.groupby("role"):
        d=v.groupby("ridge").LL.mean()
        axs[0].plot(d.index,d,marker="o",label=role)
    axs[0].set_xticks(range(5),["0","0.1","1","10","100"])
    axs[0].set(xlabel="Multiplier of original summed-loss ridge",ylabel="Point log loss")
    axs[0].legend(frameon=False)
    complete_folds=curve.loc[curve.n_point_matches.eq(curve.n_point_matches.max()),"fold"].unique()
    curve=curve[curve.fold.isin(complete_folds)]
    for m,v in curve.groupby("model"):
        d=v.groupby("n_point_matches").LL2.mean()
        axs[1].plot(d.index,d,marker="o",label=m)
    axs[1].set(xlabel="Training matches per eligible fold",ylabel="Mean H10 LL2, fixed assessment folds")
    axs[1].legend(frameon=False)
    save(fig,"03_regularization_learning")
    fig,axs=plt.subplots(1,3,figsize=(10,3.5))
    for ax,qty in zip(axs,("q","r","pE")):
        sub=q[q.quantity.eq(qty)&q.model.isin(["H1","M0_refit","dual_point"])]
        for m,v in sub.groupby("model"):
            ax.plot(v.predicted,v.observed,marker="o",label=m)
        ax.plot([0,1],[0,1],"--",color="#999999")
        ax.set_title(qty)
        ax.set(xlim=(-.02,1.02),ylim=(-.02,1.02),xlabel="Mean predicted",ylabel="Observed rate")
    axs[-1].legend(frameon=False,fontsize=8)
    save(fig,"04_probability_reliability")
    fig,ax=plt.subplots(figsize=(8,4))
    N=pd.read_csv(new/"by_match.csv").match_id.nunique()
    sel=["H1","M0_refit","EWMA","dual_point","E3_double_scale","E4_regularized","role_Beta"]
    if (feedback/"policies.csv").exists():
        px=pd.read_csv(feedback/"policies.csv")
        pol=pd.concat([pol,px[px.model.eq("role_Beta")]],ignore_index=True)
    po=pol[pol.role.isin(("assessment_fixed","assessment_nested"))&pol.model.isin(sel)]
    for i,(m,group) in enumerate(po.groupby("model")):
        for role,v in group.groupby("role"):
            x=(v.false.sum()+v.unscored.sum())/N
            y=v.matched.sum()/v.events.sum()
            if role=="assessment_fixed":
                ax.scatter(x,y,marker="o",color=f"C{i}",s=32)
                ax.annotate(names.get(m,m),(x,y),fontsize=8,xytext=(5,3),textcoords="offset points")
            else:
                ax.scatter(x,y,marker="^",facecolors="none",edgecolors=f"C{i}",s=78)
    ax.set(xlabel="False + unscored alerts per held match",ylabel="Eligible event segments matched")
    ax.margins(x=.21,y=.14)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([],[],marker="o",color="#555555",linestyle="None",label="Fixed 0.35"),
                       Line2D([],[],marker="^",color="#555555",markerfacecolor="none",linestyle="None",label="Inner matched burden")],
              frameon=False,loc="upper left",fontsize=8)
    save(fig,"05_alert_burden")
    if items:
        case=items[0]; k=case["match_id"]; t=case["origin"]
        points=pa[pa.role.eq("assessment")&pa.model.eq("M0_refit")&pa.match_id.eq(k)]
        rr=a[a.match_id.eq(k)]
        fig,ax=plt.subplots(3,1,figsize=(9,7),sharex=True)
        ax[0].plot(points.point_no,points.observed_contrast,label="Role-balanced observed",color="#3b764d")
        # Equal-role history and the joined observed contrast share a scale.
        ref=points.groupby("server").historical.first()
        history_reference=float(ref.sum()-1.)
        ax[0].axhline(history_reference,label="Historical equal-role contrast",color="#28799b",alpha=.8)
        ax[0].set_ylabel("Role-balanced contrast")
        ax[1].plot(points.point_no,points.residual.rolling(10,min_periods=1).mean(),label="Trailing point residual (10)",color="#7355aa")
        ax[1].plot(points.point_no,points.state,label="Additive point state",color="#a34828")
        for c,name in [("coverage","q"),("conditional_risk","r"),("p_event","p(E)")]:
            ax[2].scatter(rr.prediction_origin,rr[c],s=12,label=name)
        for j in ax:
            j.axvline(t,color="#aa4444",linestyle="--",label="Forecast origin" if j is ax[2] else None)
            if pd.notna(case["confirmation"]):j.axvline(case["confirmation"],color="#222222",alpha=.35,label="Event confirmation" if j is ax[2] else None)
            j.legend(frameon=False,ncol=2,fontsize=8)
        ax[2].axhline(.35,color="#888888")
        ax[2].set_xlabel("Completed match point")
        ax[0].set_title(f"{k}, contacted development | {case['case']}")
        save(fig,"06_observed_case")


def main(args):
    args.out.mkdir(parents=True,exist_ok=False)
    t=perf_counter()
    games,targets,_,frames,_,_=load(args.baseline,None,"old")
    a,rs,items=old_audit(games,targets,frames,args.old,args.out)
    random_reference(games,targets,args.out)
    extra_scores(args.new,args.feedback,args.out)
    f=args.out/"figures"
    f.mkdir()
    figures(a,rs,items,args.old,args.new,args.feedback,f)
    json_out(args.out/"run_summary.json",dict(elapsed_seconds=perf_counter()-t,simulations=20*len(games),
        old_test_prediction_rows_read=0,source="contacted old 24, expanded 173, and fixed ability simulation"))
    print(f"Diagnostics complete in {perf_counter()-t:.1f}s")


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    for n in ("baseline","old","new","feedback","out"):a.add_argument("--"+n,type=Path,required=True)
    u=a.parse_args()
    sys.path.insert(0,str(u.baseline.resolve()/"src"))
    main(u)
