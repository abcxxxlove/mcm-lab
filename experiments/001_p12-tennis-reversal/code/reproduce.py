"""Fresh P12 join from audited snapshots, with numerical and semantic comparison."""
from argparse import ArgumentParser
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from sync import sha

HERE=Path(__file__).resolve().parent
SUITE=("old","new","feedback")
ATOL=1e-10
RTOL=1e-9


def checked(command,env,log):
    run=[sys.executable,*map(str,command)]
    t=perf_counter()
    with log.open("x",encoding="utf-8") as f:
        child=subprocess.run(run,env=env,stdout=f,stderr=subprocess.STDOUT,check=False)
    result=dict(command=run,exit_status=child.returncode,elapsed=perf_counter()-t,log=log.name)
    print(result,flush=True)
    child.check_returncode()
    return result


def compare(work, reference):
    checked_tables=[]
    for stage in SUITE:
        folder=reference/stage
        files=("predictions.parquet","point_predictions.parquet","scores.csv","by_match.csv",
               "paired.csv","alerts.csv","policies.csv","calibration.csv")
        for filename in files:
            if not (folder/filename).exists():
                raise FileNotFoundError(folder/filename)
            reader=pd.read_csv if filename.endswith(".csv") else pd.read_parquet
            a=reader(work/stage/filename)
            b=reader(folder/filename)
            pd.testing.assert_frame_equal(a,b,check_dtype=False,rtol=RTOL,atol=ATOL)
            checked_tables.append(dict(stage=stage,file=filename,rows=len(a),columns=len(a.columns)))
    return checked_tables


def main(a):
    work=a.out.resolve()
    report=a.material.resolve()
    p11=a.p11.resolve()
    work.mkdir(parents=True,exist_ok=False)
    t=perf_counter()
    env=os.environ.copy()
    baseline=work/"baseline"
    env["P12_BASELINE"]=str(baseline)
    runs=[]
    def launch(n,*argv):
        runs.append(checked(argv,env,work/f"{n}.log"))
    launch("sync",HERE/"sync.py",p11,baseline)
    launch("tests","-m","pytest","-q",HERE/"test_p12.py")
    for n in ("old","new"):
        more=[] if n=="old" else ["--data",report/"data/qualification_feedback"]
        launch(n,HERE/"run_p12.py",n,"--baseline",baseline,"--out",work/n,*more)
    launch("feedback",HERE/"feedback.py","--baseline",baseline,"--data",report/"data/qualification_feedback",
           "--primary",work/"new","--out",work/"feedback")
    launch("diagnostics",HERE/"diagnostics.py","--baseline",baseline,"--old",work/"old","--new",work/"new",
           "--feedback",work/"feedback","--out",work/"diagnostics")
    launch("solver",HERE/"solver_audit.py","--baseline",baseline,"--old",work/"old","--out",work/"diagnostics")
    files=compare(work,report/"results") if a.compare else []
    summary=dict(completed_at=datetime.now(timezone.utc).isoformat(),seconds=perf_counter()-t,
                 executed=runs,compared=files,float_atol=ATOL,float_rtol=RTOL,python=sys.version,
                 platform=sys.platform,official_seven_outcomes_read=0,new_test_outcomes_read=0)
    (work/"reproduce_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(f"Core workflow complete. Compared {len(files)} result tables.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for n in ("p11","material","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--compare",action="store_true")
    main(p.parse_args())
