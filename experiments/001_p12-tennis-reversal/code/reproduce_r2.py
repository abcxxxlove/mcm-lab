"""R2 independent rebuild or normalized-input reproduction and comparison."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from reproduce import checked
from run_p12 import json_out
from sync import sha

HERE=Path(__file__).resolve().parent


def compare_parameters(a,b,location):
    if isinstance(a,dict):
        keys=set(a)-{"seconds"}
        if keys!=set(b)-{"seconds"}:raise AssertionError(location)
        for k in sorted(keys):compare_parameters(a[k],b[k],f"{location}/{k}")
    elif isinstance(a,list):
        for i,(x,y) in enumerate(zip(a,b,strict=True)):compare_parameters(x,y,f"{location}/{i}")
    elif isinstance(a,float):
        np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-9,err_msg=location)
    elif a!=b:
        raise AssertionError(location)


def execute(a):
    tic=perf_counter()
    work=a.out.resolve()
    a.project=a.project.resolve()
    a.first_phase=a.first_phase.resolve()
    a.baseline=a.baseline.resolve()
    a.reference=a.reference.resolve()
    work.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy()
    env["P12_BASELINE"]=str(a.baseline)
    trace=[]
    def call(n,*argv):
        trace.append(checked(argv,env,work/f"{n}.log"))
    if a.source is not None:
        call("history_sources",HERE/"p12_history_r2.py",a.project,a.baseline,a.source.resolve(),work/"history_update")
        for group in ("b","c"):
            opt=[] if group=="b" else ["--expanded","--history-additions",work/"history_update/additions.parquet"]
            call("qualification_"+group,HERE/"qualify.py",a.project,a.baseline,work/f"input_{group}",
                 "--legacy-input",a.first_phase/"qualification_feedback/expanded_development.parquet",*opt)
    else:
        for group in ("b","c"):
            (work/f"input_{group}").mkdir()
            for stem in ("expanded_development.parquet","split_manifest.json"):
                shutil.copy2(a.reference/f"input_{group}"/stem,work/f"input_{group}"/stem)
    for group,n in (("b","legacy"),("c","legacy"),("c","updated"),("c","delayed")):
        opts=[] if n=="legacy" else ["--legacy-run",work/"run_c_legacy"]
        cmd=(HERE/"run_r2.py","--baseline",a.baseline,"--input",work/f"input_{group}",
             "--out",work/f"run_{group}_{n}","--first-phase",a.first_phase,"--group",group.upper(),"--reference",n,*opts)
        call(f"run_{group}_{n}",*cmd)
    call("audit",HERE/"audit_r2.py","--baseline",a.baseline,"--work",work,"--first-phase",a.first_phase,"--out",work/"audit")
    if a.p10_fixture:
        fixture=a.p10_fixture.resolve()
        env["P10_TEST_RUN"]=str(a.baseline/"p10")
        call("test_p10","-m","pytest","-q",fixture/"研究与开发/开发代码/P10/test_p10.py")
    call("test_p12","-m","pytest","-q",HERE/"test_p12.py",HERE/"test_r2_public.py",HERE/"test_r2_boundaries.py")
    from importlib.metadata import version
    comparisons=[]
    for folder in ("run_b_legacy","run_c_legacy","run_c_updated","run_c_delayed","audit"):
        names=("paired.csv","event_sensitivity.csv","technical_ab_common.csv","temporal_feature_impact.csv") if folder=="audit" else (
            "predictions.parquet","point_predictions.parquet","scores.csv","common_scores.csv","event_scores.csv",
            "by_match.csv","reliability.csv","policies.csv","common_policies.csv","role_counts.csv","alerts.csv")
        for name in names:
            read=pd.read_csv if name.endswith(".csv") else pd.read_parquet
            q=read(a.reference/folder/name); z=read(work/folder/name)
            pd.testing.assert_frame_equal(q,z,atol=1e-10,rtol=1e-9,check_dtype=False)
            comparisons.append(dict(file=f"{folder}/{name}",rows=len(q)))
        if folder!="audit":
            t="parameters.json"
            q=json.loads((a.reference/folder/t).read_text()); z=json.loads((work/folder/t).read_text())
            compare_parameters(q,z,folder)
            comparisons.append(dict(file=f"{folder}/{t}",rows=len(q)))
    compiler=subprocess.run(["c++","--version"],check=True,capture_output=True,text=True)
    json_out(work/"reproduction.json",dict(elapsed=perf_counter()-tic,commands=trace,comparisons=comparisons,
        source_rebuilt=a.source is not None,platform=platform.platform(),python=sys.version,compiler=compiler.stdout.splitlines()[0],
        packages={p:version(p) for p in ("numpy","pandas","scipy","pyarrow","pytest")},
        inputs={n:sha(work/n) for n in ("input_b/expanded_development.parquet","input_c/expanded_development.parquet")},
        official_seven_opened=False,usopen_2024_opened=False,tolerances=dict(atol=1e-10,rtol=1e-9)))
    print(f"Compared {len(comparisons)} files; {perf_counter()-tic:.2f}s")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for n in ("project","baseline","first-phase","reference","out"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--source",type=Path)
    p.add_argument("--p10-fixture",type=Path)
    a=p.parse_args()
    execute(a)
