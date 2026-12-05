"""Independent scoring of exact changes, path timing and high-MC arithmetic."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from run_p12 import load,metrics


def main(baseline,old,out):
    from batch5.evaluate import KEY,PROBS,alarms
    from batch5.forecast import risk_seed
    from exact_path import distribution
    from p12_models import Prefix, FIX

    games,targets,*_=load(baseline,None,"old")
    params=json.loads((old/"parameters.json").read_text(encoding="utf-8"))
    sol=pd.read_parquet(old/"predictions.parquet")
    original=pd.read_parquet(baseline/"p10/held_predictions.parquet")
    rows=[]; high=[];timing=[]
    for current,legacy in (("H1","history"),("M0_refit","M0"),("EWMA","EWMA")):
        cm=sol[sol.model.eq(current)].sort_values(KEY)
        pm=original[original.model.eq(legacy)].sort_values(KEY)
        pd.testing.assert_frame_equal(cm[KEY].reset_index(drop=True),pm[KEY].reset_index(drop=True))
        for solver,q in (("exact",cm),("p10_mc1000",pm)):
            detail,alert=alarms(q,.35)
            rows.append(dict(model=current,solver=solver,**metrics(q),**{f"alert_{k}":v for k,v in alert.items()}))
        for i,((fold,key),q) in enumerate(cm.groupby(["fold","match_id"])):
            f=FIX if current=="H1" else next(x["parameters"] for x in params if x["fold"]==fold and
                                              x["model"]==current and x["role"]=="point")
            pre=Prefix(games[key],f)
            t=q.prediction_origin.to_numpy()
            distribution(pre,t)
            start=perf_counter()
            d=distribution(pre,t)
            delta=perf_counter()-start
            np.testing.assert_allclose(d["p"],q[PROBS],atol=3e-13,rtol=0)
            timing.append(dict(model=current,fold=fold,match_id=key,origins=len(t),seconds=delta))
            if i>=3:continue
            ix=np.argmax(q.p_event.to_numpy())
            for seed in range(3):
                n=150000
                x=d["p"][ix]
                p=pre.observed_paths(int(t[ix]),n,risk_seed("P12-high",current,key,seed),(10,))[0,0,:3]/n
                se=np.sqrt(x*(1-x)/n)
                if np.any(abs(x-p)>5*se+2/n):
                    raise ArithmeticError("High-MC check outside tolerance")
                for k,w in enumerate(PROBS):
                    high.append(dict(model=current,match_id=key,origin=t[ix],seed=seed,category=w,
                                     N=n,exact=x[k],MC=p[k],SE=se[k],abs_delta=abs(p[k]-x[k])))
    for n,x in dict(solver_scores=rows,solver_high_MC=high,solver_timing=timing).items():
        pd.DataFrame(x).to_csv(out/f"{n}.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for n in ("baseline","old","out"):p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args()
    sys.path.insert(0,str(a.baseline.resolve()/"src"))
    main(a.baseline,a.old,a.out)
