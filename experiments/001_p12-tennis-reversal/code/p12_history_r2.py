"""Build a conservative date-proxy extension to frozen oriented ATP history."""
from argparse import ArgumentParser
import csv
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import sys

import pandas as pd

from run_p12 import json_out
from sync import sha

GUIDES = {
    "2023": "https://www.atptour.com/-/media/files/media-guide/2024/2024-atp-media-guide-full.pdf#page=121",
    "2024": "https://www.atptour.com/-/media/files/media-guide/2025/2025-atp-media-guide-full.pdf#page=120",
}
# Completed tournament dates in the ATP tour-level finals tables. Restrict
# extensions to main draws with a confirmed date and unchanged score rules.
DATES = {
    "2023-0314":"07-23", "2023-0316":"07-23", "2023-0315":"07-23",
    "2023-6116":"07-30", "2023-0414":"07-30", "2023-0439":"07-30",
    "2023-0319":"08-05", "2023-7480":"08-05", "2023-0418":"08-06",
    "2023-0421":"08-13", "2023-0422":"08-20", "2023-6242":"08-26",
    "2023-560":"09-10", "2023-7581":"09-26", "2023-9164":"09-26",
    "2023-0747":"10-04", "2023-5014":"10-15", "2023-0328":"10-29",
    "2023-0337":"10-29", "2023-0352":"11-05", "2023-0605":"11-19",
    "2024-0339":"01-07", "2024-0336":"01-07", "2024-0301":"01-13",
    "2024-580":"01-28", "2024-0375":"02-04", "2024-0407":"02-18",
    "2024-0451":"02-24", "2024-6932":"02-25", "2024-0495":"03-02",
    "2024-0807":"03-02", "2024-0404":"03-17", "2024-0403":"03-31",
    "2024-0410":"04-14", "2024-0425":"04-21", "2024-0308":"04-21",
    "2024-1536":"05-05", "2024-0416":"05-19", "2024-520":"06-09",
    "2024-0321":"06-16", "2024-0440":"06-16", "2024-0500":"06-23", "2024-0311":"06-23",
}


def fit_record(result, joined, extra, cutoff, surface, ids):
    ss=joined[joined.surface.eq(surface)]
    key=["source_file","source_csv_row"]
    return dict(historical_matches=len(joined)//2,additional_matches=len(extra)//2,
                cutoff=str(cutoff.date()),half_life_days=365,
                earliest_actual_upper=str(joined.eligible_end.min().date()),
                latest_actual_upper=str(joined.eligible_end.max().date()),
                latest_addition_availability_proxy=str(extra.available_proxy.max()),
                surface_matches=len(ss)//2,players_target=len(ids),
                surface_both_roles_supported=len(set(ids)&set(ss.server_id)&set(ss.receiver_id)),
                global_both_roles_supported=len(set(ids)&set(joined.server_id)&set(joined.receiver_id)),
                eligible_keys_sha256=sha256(joined[key].drop_duplicates().to_csv(index=False,lineterminator="\n").encode()).hexdigest(),
                optimization=result.diagnostics,parameter_vector=result.vector.tolist())


def prepare(project, baseline, source, out):
    from history_data import quality_reasons, normalized_matches
    from historical_scoring import load_rules, classify_score
    from batch3.history_calendar import orient

    master=project/"研究与开发/外部数据/raw/sackmann/atp/atp_players.csv"
    prior=project/"研究与开发/外部数据/raw/sackmann/atp/atp_matches_2023.csv"
    files=[prior,source]
    def read_allowlist(path):
        with path.open(encoding="utf-8",newline="") as f:
            header=next(csv.reader([f.readline()]))
            for index,line in enumerate(f,2):
                if line.split(",",1)[0] not in DATES:continue
                fields=next(csv.reader([line]))
                if len(fields)!=len(header):raise ValueError("Unexpected CSV record layout")
                yield dict(zip(header,fields,strict=True),source_csv_row=index,source_file=path.name)
    raw=pd.DataFrame([r for path in files for r in read_allowlist(path)])
    if set(raw.tourney_id)!=set(DATES) or raw.tourney_id.str.match("2024-560|2023-540").any():
        raise ValueError("Event allowlist coverage error")
    raw["tourney_date_marker"]=pd.to_datetime(raw.tourney_date,format="%Y%m%d")
    endings={k:pd.Timestamp(f"{k[:4]}-{d}") for k,d in DATES.items()}
    raw["declared_end"]=raw.tourney_id.map(endings)
    if (raw.declared_end<raw.tourney_date_marker).any() or (raw.declared_end-raw.tourney_date_marker).dt.days.max()>23:
        raise ValueError("Source event marker incompatible with ATP completion date")
    # End date is local civil time. Use the following UTC date conservatively.
    raw["event_end_date_verified"]=raw.declared_end+pd.Timedelta(days=1)
    raw["date_basis"]="ATP finals date + one UTC calendar day"
    rules=load_rules(project)
    rules["years"]=list(set(rules["years"])|{2024})
    audits=pd.DataFrame([asdict(classify_score(r,rules)) for r in raw.to_dict("records")],index=raw.index)
    ids=set(pd.read_csv(master,dtype=str).player_id)
    reasons=quality_reasons(raw,ids,audits)
    flags=[]
    for idx,row in raw.iterrows():
        why=list(reasons.get(idx,[]))
        if row["surface"] not in ("Hard","Clay","Grass"):why.append("unknown_surface")
        flags.append("|".join(why))
    raw["exclusion"]=flags
    qualified=raw[raw.exclusion.eq("")].copy()
    qualified["effective_best_of"]=audits.loc[qualified.index,"effective_best_of"]
    # Existing quality audit outputs use integer best-of values.
    qualified["effective_best_of"]=qualified.effective_best_of.astype(int)
    combined=normalized_matches(qualified)
    combined["event_id"]=combined.tourney_id+"@"+combined.tourney_date_marker.dt.strftime("%Y-%m-%d")
    combined["eligible_end"]=combined.event_end_date_verified
    rule_entries=qualified.assign(rule_id=audits.loc[qualified.index,"rule_id"])[["source_file","source_csv_row","rule_id"]]
    combined=combined.merge(rule_entries,on=["source_file","source_csv_row"],validate="one_to_one")
    directions=orient(combined)
    # The snapshot is retrospective. A_m is unknown. Use end bound + 7 days
    # as an availability scenario and compare end bound + 21 days.
    directions["available_proxy"]=directions.eligible_end+pd.Timedelta(days=7)
    out.mkdir(parents=True,exist_ok=False)
    directions.to_parquet(out/"additions.parquet",index=False)
    audit=raw.groupby(["tourney_id","tourney_name","declared_end","exclusion"],dropna=False).size().rename("matches").reset_index()
    audit["evidence_url"]=audit.tourney_id.str[:4].map(GUIDES)
    audit.to_csv(out/"history_event_audit.csv",index=False)
    json_out(out/"history_source_lock.json",dict(files=[dict(name=x.name,sha256=sha(x)) for x in files],
        snapshot="83733587353df8a41f2fd4f516147d5aa83f5a8d",archive_2024_blob="c401319bc1dec4633dd2c730aa5a7a7376e176f8",
        provider="Jeff Sackmann / Tennis Abstract, CC BY-NC-SA 4.0",qualified_matches=len(qualified),eligible_events=len(DATES),
        exact_stat_availability_verified=False,main_proxy="documented local final date + 1 UTC buffer day + 7 days",
        sensitivity="14 additional days",sealed_tour_point_files_read=0))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("project","baseline","source","out"):p.add_argument(name,type=Path)
    a=p.parse_args()
    sys.path.insert(0,str(a.baseline.resolve()/"src"))
    prepare(a.project,a.baseline,a.source,a.out)
