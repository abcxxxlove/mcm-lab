"""Extend the legal men's development roster using only registered pre-test events."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
import shutil
import sys

import numpy as np
import pandas as pd

from sync import sha

CONFIG = (12,4,20,3)
EVENT_LIMIT = 72
SEED = "P12-eligibility-20241212"
TEST_RESERVE = {
    "cohort": "2024-usopen", "event_start": "2024-08-26",
    "metadata_tree": "https://api.github.com/repos/Aneeshers/tennis-sackmann-archive/git/trees/83733587353df8a41f2fd4f516147d5aa83f5a8d?recursive=1",
    "points_git_blob": "cad0cd4540f29656f8c61d743365915b122a4948",
    "points_bytes": 7260912,
    "matches_git_blob": "8d7f7ba88813b390838d99b568e7544e4d62d6ff",
    "points_fetched": False, "outcomes_opened": False,
    "role": "whole-event metadata reservation; physical outcomes remain unopened",
}
SOURCE = "https://raw.githubusercontent.com/Aneeshers/tennis-sackmann-archive/83733587353df8a41f2fd4f516147d5aa83f5a8d/slam_pointbypoint/"
CHART = "https://raw.githubusercontent.com/JeffSackmann/tennis_MatchChartingProject/1813a1309b7ed7ebf1c7e884b32bf675d00e4edf/"
TECH_FIELDS = ("P1Ace","P2Ace","P1Winner","P2Winner","P1UnfErr","P2UnfErr","P1NetPoint",
               "P2NetPoint","Speed_KMH","RallyCount","ServeNumber")


def register(path, relative_to, url, role):
    return dict(path=path.relative_to(relative_to).as_posix(),url=url,sha256=sha(path),bytes=path.stat().st_size,
                use=role,license="CC BY-NC-SA 4.0 for Sackmann point and history data; draws retained as identity evidence")


def tech_values(raw):
    """Completed-point technical fields, with value/source qualification below."""
    x = pd.DataFrame(index=raw.index)
    groups = [("ace","Ace"),("winner","Winner"),("ue","UnfErr"),("net","NetPoint")]
    for col,suffix in groups:
        pieces = [pd.to_numeric(raw.get(f"P{k}{suffix}",pd.Series(np.nan,index=raw.index)), errors="coerce")
                  for k in (1,2)]
        a,b = (q.where(q.isin([0,1])) for q in pieces)
        if col in ["ace", "winner"]:
            a = a.where(~a.eq(1)|raw.y.eq(1))
            b = b.where(~b.eq(1)|raw.y.eq(0))
        if col == "ue":
            a = a.where(~a.eq(1)|raw.y.eq(0))
            b = b.where(~b.eq(1)|raw.y.eq(1))
        # Provider-match zero-only streams can denote missingness. Admit
        # zeros only after a compatible positive has appeared in the same
        # completed prefix, independently for the two source columns.
        a,b = (v.where(v.eq(1).cummax()) for v in (a,b))
        if col == "winner":
            p1 = pd.to_numeric(raw.get("P1Ace",pd.Series(np.nan,index=raw.index)),errors="coerce")
            p2 = pd.to_numeric(raw.get("P2Ace",pd.Series(np.nan,index=raw.index)),errors="coerce")
            # An ace changes the non-ace winner count only where both
            # fields have source evidence at this point.
            a = a.mask(a.notna() & p1.eq(1),0.).where(p1.notna())
            b = b.mask(b.notna() & p2.eq(1),0.).where(p2.notna())
        x[f"x_{dict(ace='ace',winner='non_ace_winner',ue='unforced_error',net='net_approach')[col]}_rate_w10_delta"] = (
            a.rolling(10,min_periods=7).mean()-b.rolling(10,min_periods=7).mean())
    return x.reset_index(drop=True)


def new_serve_features(raw):
    """Disjoint windows in each server's own recent completed opportunities."""
    out={}
    for column,lo,hi in (("Speed_KMH",70,240),("ServeNumber",1,2)):
        x=pd.to_numeric(raw[column],errors="coerce") if column in raw else pd.Series(np.nan,index=raw.index)
        x=x.where((x.between(lo,hi) if column=="Speed_KMH" else x.isin([1,2])))
        if column=="ServeNumber":
            x=x-1
        by=[]
        for s in (1,2):
            mask=raw.server.eq(s)
            vals=x[mask]
            current=vals.rolling(12,min_periods=8).mean()
            earlier=vals.shift(12).rolling(24,min_periods=16).mean()
            by.append((current-earlier).reindex(raw.index,method="ffill"))
        # At alternating points fill the most recent estimate for the other
        # server, but never forward-fill through a newly disqualified serve.
        out[column+"_p1_delta"]=by[0]
        out[column+"_p2_delta"]=by[1]
    return pd.DataFrame(out).reset_index(drop=True)


def charting_roland_garros_only(root):
    """Stage only the permitted event before any match/point CSV parsing."""
    from batch8b.external_study import RAW, mcp_cohort

    match_name="charting-m-matches.csv"
    point_name="charting-m-points-2020s.csv"
    master=Path("研究与开发/外部数据/raw/sackmann/atp/atp_players.csv")
    with TemporaryDirectory(prefix="P12 R2 charting ") as temp:
        dest=Path(temp)
        (dest/RAW).mkdir(parents=True)
        (dest/master).parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(root/master,dest/master)
        admitted=set()
        with (root/RAW/match_name).open("rb") as source, (dest/RAW/match_name).open("wb") as sink:
            sink.write(source.readline())
            for line in source:
                key=line.partition(b",")[0].strip(b'"')
                if key.startswith(b"2024") and key[8:].startswith(b"-M-Roland_Garros-"):
                    admitted.add(key)
                    sink.write(line)
        if not admitted:
            raise ValueError("No admissible Roland Garros charting entries")
        with (root/RAW/point_name).open("rb") as source, (dest/RAW/point_name).open("wb") as sink:
            sink.write(source.readline())
            for line in source:
                if line.partition(b",")[0].strip(b'"') in admitted:
                    sink.write(line)
        yield from mcp_cohort(dest)


def extend(root, baseline, out, *, expanded=False, additions=None, legacy_input=None):
    from batch3.history_calendar import legal_pool, KEY
    from batch8b.external_study import (EVENTS, DRAWS, EXT, RAW, name, resolve,
        identity_source, actual_point_data, refs)
    from batch3.historical_ability import Hyper, fit
    from batch8b.portable import MODERN5

    start=perf_counter()
    manifest=json.loads((baseline/"sync_manifest.json").read_text(encoding="utf-8"))
    old,past=set(manifest["old_development"]),set(manifest["official_seven_prohibited"])
    selected=pd.read_csv(baseline/"inputs/selected_frozen_before_forecasts.csv").query("sex=='M'")
    known=set(selected.match_id)
    if len(known)!=80 or (known&(old|past)):
        raise ValueError("Bad archived external roster.")
    pool=legal_pool(root)
    oriented_path=root/"研究与开发/实验结果/第三批/P4/historical_directions.parquet"
    oriented=pd.read_parquet(oriented_path)
    legal_keys=pool[KEY]
    if len(oriented)!=2*len(legal_keys) or len(oriented.merge(legal_keys,on=KEY,validate="many_to_one"))!=len(oriented):
        raise ValueError("Oriented history differs from accepted pool")
    raw_master=root/"研究与开发/外部数据/raw/sackmann/atp/atp_players.csv"
    names=defaultdict(list)
    for row in pd.read_csv(raw_master,usecols=["name_first","name_last","player_id"]).dropna(subset=["name_first","name_last"]).itertuples():
        names[name(f"{row.name_first} {row.name_last}")].append(int(row.player_id))
    records=[register(raw_master,root,"https://github.com/Aneeshers/tennis-sackmann-archive","player_identity"),
             register(oriented_path,root,"P4 verified derived directions","pre-event ability"),
             register(root/EXT/"USTA_2023_draw_roster.csv",root,DRAWS["US23"],"official draw-derived player identity")]
    data=[]; metadata=[]; availability=[]; history=[]
    new_history=pd.read_parquet(additions) if additions is not None else None
    prior=pd.read_parquet(legacy_input,columns=["match_id","eta_ref_1","eta_ref_2"]).drop_duplicates()         if legacy_input is not None else None
    if prior is not None:
        if prior.match_id.duplicated().any() or set(prior.match_id)&past:
            raise ValueError("Invalid P12 legacy reference snapshot")
        prior=prior.set_index("match_id")

    def accept(candidates, cohort, cutoff, surface, tag):
        candidates.sort(key=lambda u:(u[0]["match_id"] not in known,
            sha256(f"{SEED}/{u[0]['identity_key']}".encode()).digest()))
        ids_list={row["identity_key"] for row,_ in candidates}
        if len(ids_list)!=len(candidates): raise ValueError("Duplicate canonical matchup")
        target=candidates if expanded else candidates[:EVENT_LIMIT]
        if not target: return
        ids=sorted({row[c] for row,q in target for c in ("p1_id","p2_id")})
        sel=json.loads((baseline/"inputs/selection.json").read_text(encoding="utf-8"))
        if (sel["years"],sel["half_life_days"])!=(3,365): raise ValueError("H1 configuration changed")
        date=pd.Timestamp(cutoff)
        lower=date-pd.DateOffset(years=3)
        last_time=min(date,pd.Timestamp("2023-07-03"))
        available=oriented[oriented.eligible_end.ge(lower)&oriented.eligible_end.lt(last_time)&
                           ~oriented.event_id.str.startswith(tag)]
        ages=(date-available.eligible_end).dt.days.to_numpy()
        if len(available)==0 or ages.min()<1: raise ValueError("Illegal history time")
        hist=fit(available,date,Hyper(**sel["hyper"]),2.**(-ages/365),extra_ids=ids)
        if not hist.diagnostics["success"]: raise ArithmeticError(f"History optimizer: {cohort}")
        history.append(dict(cohort=cohort,cutoff=cutoff,lower=str(lower.date()),pool_capture_bound=str(last_time.date()),
                            maximum_included_date=str(available.eligible_end.max().date()),n=len(available)//2,
                            age_min=int(ages.min()),eligible_rows_sha256=sha256(
                                available[KEY].drop_duplicates().to_csv(index=False,lineterminator="\n").encode()).hexdigest(),
                            optimization=hist.diagnostics, excluded_event_tag=tag))
        support=available[available.surface.eq(surface)]
        updated=alt=None
        if new_history is not None:
            extra=new_history[new_history.eligible_end.ge(lower)&new_history.available_proxy.lt(date)&
                              ~new_history.event_id.str.startswith(tag)]
            # Refitting the original structure on a wider legal/proxy pool.
            joined=pd.concat([available,extra],ignore_index=True)
            if joined.duplicated(KEY+["server_id"]).any() or not joined.eligible_end.lt(date).all():
                raise ValueError("Updated history duplicate or future entry")
            weights=2.**(-(date-joined.eligible_end).dt.days.to_numpy()/365)
            updated=fit(joined,date,Hyper(**sel["hyper"]),weights,extra_ids=ids)
            sensitivity=pd.concat([available,extra[extra.available_proxy.add(pd.Timedelta(days=14)).lt(date)]])
            alt=fit(sensitivity,date,Hyper(**sel["hyper"]),
                    2.**(-(date-sensitivity.eligible_end).dt.days.to_numpy()/365),extra_ids=ids)
            from p12_history_r2 import fit_record
            history[-1].update(updated=fit_record(updated,joined,extra,date,surface,ids),
                delayed_sensitivity=fit_record(alt,sensitivity,sensitivity.iloc[len(available):],date,surface,ids))
            if not updated.diagnostics["success"] or not alt.diagnostics["success"]:
                raise ArithmeticError(f"Updated history optimizer: {cohort}")
        archived=selected[selected.cohort.eq(cohort)].set_index("match_id")
        for i,(row,raw) in enumerate(candidates):
            key=row["match_id"]
            if not expanded and i>=EVENT_LIMIT:
                row.update(use="valid_above_predeclared_cap")
                continue
            a,b=refs(hist,row["p1_id"],row["p2_id"],surface)
            if prior is not None and key in prior.index:
                a,b=map(float,prior.loc[key,["eta_ref_1","eta_ref_2"]])
            previous=key in known
            if previous:
                # r3 historical fit used a different extra-ID set. Record rather
                # than silently ignore a possible numerical or data discrepancy.
                old_ref=archived.loc[key,["eta_ref_1","eta_ref_2"]].to_numpy(float)
                row["max_ref_delta_from_r3"]=float(np.max(abs(old_ref-[a,b])))
            row.update(use="contacted_external_development" if previous else "new_development_in_contacted_event",
                       eta_ref_1=a,eta_ref_2=b,maximum_history_date=history[-1]["maximum_included_date"],
                       minimum_surface_role_support=min(
                           int(support[side].eq(row[k]).sum()) for k in ("p1_id","p2_id")
                           for side in ("server_id","receiver_id")))
            qc=raw[["point_no","server","y"]].reset_index(drop=True).assign(
                match_id=key,cohort=cohort,rule=row["rule"],eta_ref_1=a,eta_ref_2=b,
                p1_id=row["p1_id"],p2_id=row["p2_id"],surface=surface,use=row["use"])
            if updated is not None:
                qc["updated_ref_1"],qc["updated_ref_2"]=refs(updated,row["p1_id"],row["p2_id"],surface)
                qc["delayed_ref_1"],qc["delayed_ref_2"]=refs(alt,row["p1_id"],row["p2_id"],surface)
            data.append(pd.concat([qc,tech_values(raw),new_serve_features(raw)],axis=1))
            for field in TECH_FIELDS:
                vals=pd.to_numeric(raw.get(field,pd.Series(np.nan,index=raw.index)),errors="coerce")
                availability.append(dict(match_id=key,cohort=cohort,field=field,rows=len(raw),
                    observed=int(vals.notna().sum()),positive=int(vals.gt(0).sum()),zero=int(vals.eq(0).sum()),
                    role="completed point only" if field.endswith(("Ace","Winner","UnfErr","NetPoint")) else "audited, excluded from model"))
    for cohort,(surface,lo,hi,zone,label,era) in EVENTS.items():
        roster,ev=identity_source(root,label,"M")
        if not roster: raise ValueError(f"No draw {label}")
        mpath=root/RAW/f"{cohort}-matches.csv"
        ppath=root/RAW/f"{cohort}-points.csv"
        records += [register(mpath,root,SOURCE+mpath.name,"match metadata"),
                    register(ppath,root,SOURCE+ppath.name,"replay development only")]
        if ev and (root/ev["file"]).suffix==".pdf":
            records.append(register(root/ev["file"],root,DRAWS[label],"official draw identity"))
        m=pd.read_csv(mpath)
        m=m[m.match_num.astype(str).str.startswith("1")]
        if not m.match_id.is_unique or set(m.match_id)&(old|past):
            raise ValueError("Source overlaps old official roster.")
        p=pd.read_csv(ppath,low_memory=False)
        groups={key:q for key,q in p[p.match_id.isin(m.match_id)].groupby("match_id")}
        rule="RG2021_advantage_BO5" if label=="RG21" else MODERN5
        passed=[]
        for u in m.itertuples():
            a,i=resolve(u.player1,roster)
            b,j=resolve(u.player2,roster)
            ids1,ids2=names[a],names[b]
            rnd=int(str(u.match_num)[1])
            row=dict(match_id=u.match_id,cohort=cohort,surface=surface,sex="M",event_start=lo,event_end=hi,
                     era=era,rule=rule,round=rnd,source_name1=u.player1,source_name2=u.player2,
                     already_predicted=u.match_id in known,first_release_verified=False,exact_match_date_verified=False,
                     use="excluded",status="")
            metadata.append(row)
            if not (a and b and i!=j and len(ids1)==len(ids2)==1):
                row["status"]="unresolved_or_ambiguous_identity";continue
            if not 1<=rnd<=7 or ((i-1)^(j-1)).bit_length()!=rnd or int(str(u.match_num)[2:])>2**(7-rnd):
                row["status"]="draw_round_conflict";continue
            row.update(identity_key=f"{cohort}|{min(ids1[0],ids2[0])}|{max(ids1[0],ids2[0])}|{rnd}",
                       p1_id=ids1[0],p2_id=ids2[0])
            try:
                q,end,mismatch=actual_point_data(groups.get(u.match_id,pd.DataFrame()),rule)
            except (ValueError,IndexError) as exc:
                row["status"]=str(exc);continue
            row.update(status="legal_complete",points=len(q),legacy_display_mismatch=mismatch,sets1=end.sets[0],sets2=end.sets[1])
            passed.append((row,q))
        tag={"RG21":"2021-520","US23":"2023-560","W24":"2024-540"}[label]
        # Convert event local midnight to UTC date as in the archived H1.
        from zoneinfo import ZoneInfo
        cutoff=str(pd.Timestamp(lo).tz_localize(ZoneInfo(zone)).tz_convert("UTC").date())
        accept(passed,cohort,cutoff,surface,tag)
    for k,sex,code,surface,lo,hi,era,passed,rows in charting_roland_garros_only(root):
        for filename in ("charting-m-matches.csv","charting-m-points-2020s.csv","data_dictionary.txt"):
            records.append(register(root/RAW/filename,root,CHART+filename,"charting source or field dictionary"))
        for row in rows:
            row.update(use="excluded",already_predicted=row["match_id"] in known,event_start=lo[:10],event_end=hi[:10])
        metadata+=rows
        accept(passed,k,"2024-05-25",surface,"2024-520")
    if not data: raise ValueError("No eligible development data")
    points=pd.concat(data,ignore_index=True)
    ids=set(points.match_id)
    if (old|past)&ids or not known<=ids or points.duplicated(["match_id","point_no"]).any():
        raise ValueError(f"Detected roster mismatch: missing {known-ids}.")
    out.mkdir(parents=True,exist_ok=False)
    points.to_parquet(out/"expanded_development.parquet",index=False)
    pd.DataFrame(metadata).to_csv(out/"data_qualification.csv",index=False)
    pd.DataFrame(records).to_csv(out/"data_registry.csv",index=False)
    pd.DataFrame(availability).to_csv(out/"feature_availability.csv",index=False)
    data_roles=dict(official_seven_prohibited=sorted(past),old_24=sorted(old),previously_contacted_external=sorted(known),
                    new_development=sorted(ids-known),cohort_order=["2021-frenchopen","2023-wimbledon","2023-usopen",
                    "2024-roland-garros-charting","2024-wimbledon"],test_reservation=TEST_RESERVE)
    for n,value in {"history_qualification":history,"split_manifest":data_roles,
                    "setup_run":dict(elapsed_seconds=perf_counter()-start,rows=len(points),matches=len(ids))}.items():
        (out/f"{n}.json").write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str)+"\n",encoding="utf-8")
    print(points.groupby(["cohort","use"]).agg(matches=("match_id","nunique"),points=("point_no","count")).to_string())


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("project",type=Path);ap.add_argument("baseline",type=Path);ap.add_argument("out",type=Path)
    ap.add_argument("--expanded",action="store_true")
    ap.add_argument("--history-additions",type=Path)
    ap.add_argument("--legacy-input",type=Path)
    args=ap.parse_args()
    sys.path.insert(0,str(args.baseline.resolve()/"src"))
    extend(args.project.resolve(),args.baseline.resolve(),args.out.resolve(),expanded=args.expanded,
           additions=args.history_additions,legacy_input=args.legacy_input)
