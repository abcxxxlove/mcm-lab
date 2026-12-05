"""Re-score the locked P12 development evidence without the model or scorer."""
import argparse
from functools import lru_cache
from itertools import product
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["match_id", "prediction_origin", "event_definition", "label_source",
       "label_version", "horizon", "origin_direction"]
ORDER = ["2021-frenchopen", "2023-wimbledon", "2023-usopen",
         "2024-roland-garros-charting", "2024-wimbledon"]
LABELS = ["event", "no_event", "unknown"]
ROLES = ["train", "calibration", "policy", "assessment"]
METRICS = ["LL2", "BS2", "LL3", "BS3"]
TOL = {"rtol": 1e-9, "atol": 1e-10}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def locked_points(path):
    manifest = read_json(path / "split_manifest.json")
    roster = manifest["previously_contacted_external"] + manifest["new_development"]
    assert len(roster) == len(set(roster)) and all(k.startswith(tuple(ORDER)) or
               re.match(r"^2024[0-9]{4}-M-Roland_Garros-", k) for k in roster)
    points = pd.read_parquet(path / "expanded_development.parquet",
                             filters=[("match_id", "in", roster)])
    assert set(points.match_id) == set(roster) and set(points.cohort) <= set(ORDER)
    assert not points.duplicated(["match_id", "point_no"]).any()
    assert not set(roster) & set(manifest["old_24"] + manifest["official_seven_prohibited"])
    manifest['old_roster_cohorts'] = {key: '2023-wimbledon' for key in manifest['old_24']}
    return points, manifest


def binary_loss(p, y):
    with np.errstate(divide="ignore"):
        return -np.log(np.where(y, p, 1 - p))


def scores(frame):
    z = frame.loc[frame.qualified & frame.label_status.isin(LABELS)].copy()
    p = z[["p_event", "p_no_event", "p_unknown"]].to_numpy()
    y = np.array([LABELS.index(k) for k in z.label_status])
    chosen = np.take_along_axis(p, y[:, None], axis=1)[:, 0]
    r = z.conditional_risk.to_numpy()
    both = (y != 2) & np.isfinite(r)
    with np.errstate(divide="ignore"):
        z["LL3"] = -np.log(chosen)
    z["p_true_zero"] = chosen == 0
    z["BS3"] = np.square(p - (y[:, None] == np.arange(3))).sum(axis=1)
    z["LL2"] = np.where(both, binary_loss(r, y == 0), np.nan)
    z["BS2"] = np.where(both, np.square(r - (y == 0)), np.nan)
    return z


def summarize(frame):
    z = scores(frame)
    e, q = z.label_status.eq("event"), z.label_status.ne("unknown")
    cond = z.LL2.notna()
    tied = (z.loc[cond].assign(event=e[cond]).groupby("conditional_risk", sort=True)
            .event.agg(["sum", "size"]).iloc[::-1])
    ap = ((tied["sum"].cumsum() / tied["size"].cumsum()) * tied["sum"]).sum() / e[cond].sum()
    return dict(issued=len(frame), n3=len(z), n2=int(cond.sum()), positive=int(e.sum()),
                unknown=int((~q).sum()), censored=int(frame.label_status.eq("censored").sum()),
                failures=int((~frame.qualified).sum()), p_true_zero=int(z.p_true_zero.sum()),
                AP=ap, predicted_coverage=z.coverage.mean(), observed_coverage=q.mean(),
                BS_q=((z.coverage - q)**2).mean(), LL_q=binary_loss(z.coverage, q).mean(),
                BS_pE=((z.p_event - e)**2).mean(), LL_pE=binary_loss(z.p_event, e).mean(),
                observed_pE=e.mean(), mean_pE=z.p_event.mean(),
                **{metric: z[metric].mean() for metric in METRICS})


def validate_predictions(pred, folds, points, old_cohorts):
    assert set(pred.horizon) == {10} and set(pred.event_definition) == {"anchor"}
    assert pred.publish.all() and pred.qualified.all() and not pred.failures.any()
    assert not pred.duplicated(["model", *KEY]).any()
    p = pred[["p_event", "p_no_event", "p_unknown"]].to_numpy()
    reachable = pred[["reachable_event", "reachable_no_event", "reachable_unknown"]].to_numpy()
    assert np.isfinite(p).all() and (p >= 0).all() and (p[~reachable] == 0).all()
    np.testing.assert_allclose(p.sum(axis=1), 1, **TOL)
    np.testing.assert_allclose(p[:, :2].sum(axis=1), pred.coverage, **TOL)
    ok = pred.coverage.gt(0)
    assert pred.loc[~ok, "conditional_risk"].isna().all()
    np.testing.assert_allclose(pred.loc[ok, "conditional_risk"],
                               pred.loc[ok, "p_event"] / pred.loc[ok, "coverage"], **TOL)
    reference = pred[pred.model.eq("H1")].set_index(KEY).sort_index()
    for _, x in pred.groupby("model"):
        t = x.set_index(KEY).sort_index()
        pd.testing.assert_frame_equal(t[["label_status", "fold"]],
                                      reference[["label_status", "fold"]])
    cohort = points[["match_id", "cohort"]].drop_duplicates().set_index("match_id").cohort
    cohort = pd.concat([cohort, pd.Series(old_cohorts)])
    assert cohort.index.is_unique
    for fold in folds:
        a, b, c, d = (set(fold[r]) for r in ROLES)
        assert len(a | b | c | d) == sum(len(fold[r]) for r in ROLES)
        event = ORDER.index(fold["assessment_event"])
        assert all(ORDER.index(cohort[s]) < event for s in a | b | c)
        assert {cohort[s] for s in d} == {ORDER[event]}
        assert set(pred.loc[pred.fold.eq(fold["fold"]), "match_id"]) == d


@lru_cache(maxsize=50000)
def segments(encoded):
    return {tuple(x) for x in json.loads(encoded)}


def event_ledger(frame, threshold):
    details = []
    for (match, direction), x in frame.groupby(["match_id", "origin_direction"]):
        # Start a notification at the first qualifying origin of each contiguous run.
        high = x[x.qualified & x.p_event.ge(threshold)].sort_values("prediction_origin")
        first = high[high.prediction_origin.diff().ne(1)]
        available = set.union(set(), *(segments(s) for s in x.segments.unique()))
        for a in first.itertuples():
            t = a.prediction_origin
            scoreable = a.label_status in LABELS[:2]
            candidates = [e for e in available & segments(a.segments)
                          if e[0] > t and t < e[1] <= t + a.horizon] if scoreable else []
            if candidates:
                start, stop, d = min(candidates, key=lambda e: (e[1], e[0], e[2]))
                available.remove((start, stop, d))
                details.append((match, direction, t, "matched", start, stop))
            else:
                details.append((match, direction, t, "false" if scoreable else "unscored",
                                np.nan, np.nan))
        details.extend((match, direction, np.nan, "missed_event", s, e) for s, e, _ in available)
    return pd.DataFrame(details, columns=["match_id", "origin_direction", "prediction_origin",
                                         "status", "segment_start", "confirmation"])


def policy_metrics(ledger, n_matches):
    counts = ledger.status.value_counts()
    h, miss, false, unscored = (int(counts.get(k, 0)) for k in
                                ["matched", "missed_event", "false", "unscored"])
    hits = ledger[ledger.status.eq("matched")]
    return dict(events=h + miss, matched=h, missed=miss, false=false, unscored=unscored,
                precision=h / (h + false) if h + false else np.nan,
                recall=h / (h + miss) if h + miss else np.nan,
                F1=2*h / (2*h + miss + false) if 2*h + miss + false else np.nan,
                burden=(false + unscored) / n_matches,
                lead_confirm_median=(hits.confirmation - hits.prediction_origin).median(),
                lead_onset_median=(hits.segment_start - hits.prediction_origin).median())


def audit_models(run, phase, pred, points, old_cohorts):
    scores_file = pd.read_csv(run / "scores.csv").set_index("model")
    policies = pd.read_csv(run / "policies.csv")
    archived_alerts = pd.read_csv(run / "alerts.csv")
    folds = read_json(run / "folds.json")
    validate_predictions(pred, folds, points, old_cohorts)
    point = pd.read_parquet(run / "point_predictions.parquet",
                            filters=[("match_id", "in", sorted(set(pred.match_id)))])
    assert not point.duplicated(["model", "match_id", "point_no"]).any()
    point_ll = binary_loss(point.p, point.y)
    np.testing.assert_allclose(point_ll, point.LL, **TOL)
    point = point.assign(independent_LL=point_ll)
    rows, alerts, gaps = [], [], []
    calibration = pd.read_csv(run / "reliability.csv")
    for model, group in pred.groupby("model"):
        row = summarize(group)
        np.testing.assert_allclose(list(row.values()), scores_file.loc[model, list(row)], **TOL)
        rows.append(dict(run=phase, model=model, point_LL=point.loc[point.model.eq(model),
                         "independent_LL"].mean(), **row))
        for name, prob, target, use in [
            ("q", "coverage", group.label_status.ne("unknown"), group.index),
            ("pE", "p_event", group.label_status.eq("event"), group.index),
            ("r", "conditional_risk", group.label_status.eq("event"),
             group.index[group.label_status.isin(LABELS[:2]) & group.conditional_risk.notna()]),
        ]:
            x = group.loc[use, ["match_id", prob]].rename(columns={prob: "predicted"})
            x["observed"] = target.loc[use]
            x["bin"] = np.minimum(9, np.floor(10*x.predicted)).astype(int)
            actual = x.groupby("bin").agg(count=("match_id", "size"), matches=("match_id", "nunique"),
                                         predicted=("predicted", "mean"), observed=("observed", "mean"))
            saved = calibration.query("model == @model and quantity == @name").set_index("bin")
            pd.testing.assert_frame_equal(actual, saved[actual.columns], check_dtype=False, **TOL)
        for mode in ("assessment_fixed", "assessment_nested"):
            tables = []
            for fold, x in group.groupby("fold"):
                entry = policies.query("model == @model and fold == @fold and role == @mode").iloc[0]
                observed = event_ledger(x, entry.threshold)
                saved = archived_alerts.query("model == @model and fold == @fold and policy == @mode")
                columns = list(observed.columns)
                pd.testing.assert_frame_equal(
                    observed.sort_values(columns).reset_index(drop=True),
                    saved[columns].sort_values(columns).reset_index(drop=True), check_dtype=False)
                stats = policy_metrics(observed, x.match_id.nunique())
                for metric in stats.keys() & entry.index:
                    np.testing.assert_allclose(stats[metric], entry[metric], **TOL)
                if mode == "assessment_nested":
                    gaps.append(dict(run=phase, model=model, fold=fold, threshold=entry.threshold,
                                     delta=entry.inner_burden_delta))
                tables.append(observed)
            alerts.append(dict(run=phase, model=model, policy=mode,
                               **policy_metrics(pd.concat(tables), group.match_id.nunique())))
    return rows, alerts, gaps


def reconstruct_choices(policies, reference):
    for fold, candidates in policies[policies.role.eq("policy_frontier_inner")].groupby("fold"):
        base = reference.query(
            "fold == @fold and model == 'M0_refit' and role == 'policy_frontier_inner' and threshold == 0.35"
        ).burden.item()
        for model, x in candidates.groupby("model"):
            gap = abs(x.burden - base)
            chosen = (x.assign(excess=(gap - .10).clip(lower=0), gap=gap,
                               middle=abs(x.threshold - .35))
                      .sort_values(["excess", "matched", "gap", "middle", "threshold"],
                                   ascending=[True, False, True, True, True]).iloc[0])
            recorded = policies.query("fold == @fold and model == @model and role == 'assessment_nested'").iloc[0]
            np.testing.assert_allclose([chosen.threshold, chosen.burden - base],
                                       [recorded.threshold, recorded.inner_burden_delta], **TOL)


def paired(candidate, reference, tag):
    columns = ["cohort", "label_status", *METRICS]
    a, b = (scores(f).set_index(KEY)[columns] for f in (candidate, reference))
    both = pd.merge(a, b, left_index=True, right_index=True,
                    suffixes=("_a", "_b"), validate="one_to_one").sort_index()
    assert both.label_status_a.equals(both.label_status_b)
    match_id = both.index.get_level_values("match_id")
    match_order = match_id.unique()
    cohorts = both.cohort_a.groupby(level="match_id").first().reindex(match_order)
    groups = [np.where(cohorts == e)[0] for e in sorted(cohorts.unique())]
    rng = np.random.default_rng(20241212)
    samples = {
        "matches": rng.integers(0, len(match_order), (2000, len(match_order))),
        "within_event": np.column_stack([rng.choice(g, (2000, len(g))) for g in groups]),
        "event_combinations": [np.concatenate(sets) for sets in product(groups, repeat=len(groups))],
    }
    rows, sensitivity = [], []
    for metric in METRICS:
        x, y = both[metric+"_a"], both[metric+"_b"]
        assert x.isna().equals(y.isna())
        d = (x-y).groupby(level="match_id").agg(["sum", "count"]).reindex(match_order)
        sums, counts = d["sum"].to_numpy(), d["count"].to_numpy()
        def estimate(indices, pool):
            with np.errstate(invalid="ignore", divide="ignore"):
                if pool:
                    return sums[indices].sum(axis=-1)/counts[indices].sum(axis=-1)
                return np.nanmean(sums[indices]/counts[indices], axis=-1)
        all_idx = np.arange(len(counts))
        for pool, name in [(True, "point_pooled"), (False, "match_equal")]:
            for method, draws in samples.items():
                value = np.asarray([estimate(draw, pool) for draw in draws])
                value = value[np.isfinite(value)]
                low, high = np.quantile(value, [.025, .975])
                rows.append(dict(comparison=tag, metric=metric, estimator=name, method=method,
                                 value=estimate(all_idx, pool), low=low, high=high,
                                 n_points=counts.sum(), n_matches=int((counts>0).sum()),
                                 n_excluded=int((counts==0).sum()), n_events=len(groups),
                                 draws=len(draws), finite_draws=len(value)))
        for event, idx in zip(sorted(cohorts.unique()), groups, strict=True):
            for scope, ix in (("only_event", idx), ("leave_event_out", np.setdiff1d(all_idx, idx))):
                sensitivity.append(dict(comparison=tag, metric=metric, event=event, scope=scope,
                                        matches=int((counts[ix]>0).sum()), n_points=counts[ix].sum(),
                                        point_pooled=estimate(ix, True), match_equal=estimate(ix, False)))
    return rows, sensitivity


def compare_table(computed, saved, key):
    x = computed.set_index(key).sort_index()
    y = pd.read_csv(saved).set_index(key).sort_index()[x.columns]
    pd.testing.assert_frame_equal(x, y, check_dtype=False, **TOL)


def audit_exact(evidence, old_roster, output):
    """Check archived solver results from their paired class probabilities and leaf counts."""
    old = evidence / "old"
    t = pd.read_csv(old / "mc_vs_exact.csv")
    assert set(t.match_id) == set(old_roster) and not t.duplicated(
        ["model", "match_id", "origin", "category"]).any()
    x = pd.read_parquet(old / "predictions.parquet", filters=[("match_id", "in", old_roster)])
    high = pd.read_csv(evidence / "diagnostics/solver_high_MC.csv")
    assert set(high.match_id) <= set(old_roster)
    assert high.shape[0] == 81 and high.N.eq(150000).all()
    r = pd.read_csv(evidence / "diagnostics/solver_scores.csv")
    np.testing.assert_allclose(t.exact - t.mc, t.difference, **TOL)
    np.testing.assert_allclose(high.SE, np.sqrt(high.exact * (1 - high.exact) / high.N), **TOL)
    np.testing.assert_allclose((high.exact - high.MC).abs(), high.abs_delta, **TOL)
    assert (high.abs_delta <= 5 * high.SE + 5 / high.N).all()
    categories = ["p_event", "p_no_event", "p_unknown"]
    counts = ["leaves_event", "leaves_no_event", "leaves_unknown"]
    out = []
    for model, y in t.groupby("model"):
        z = x.loc[x.model.eq(model) & x.horizon.eq(10) & x.event_definition.eq("anchor")].copy()
        z = z.set_index(["match_id", "prediction_origin"]).sort_index()
        n = z[counts].to_numpy()
        assert (n.sum(axis=1) >= 1).all() and (n.sum(axis=1) <= 1024).all()
        index = ["match_id", "origin"]
        ext = y.pivot(index=index, columns="category", values="exact")[categories]
        mc = y.pivot(index=index, columns="category", values="mc")[categories]
        np.testing.assert_allclose(z[categories], ext, **TOL)
        structural = y.pivot(index=index, columns="category", values="structural")[categories]
        np.testing.assert_array_equal(n == 0, structural)
        np.testing.assert_array_equal((mc == 0) & ~structural,
            y.pivot(index=index, columns="category", values="finite_sampling_zero")[categories])
        np.testing.assert_allclose(y.fit_parameter_max_delta, 0, atol=1e-12, rtol=0)
        crossing = ext.p_event.ge(.35) != mc.p_event.ge(.35)
        np.testing.assert_array_equal(crossing, y[y.category.eq("p_event")].set_index(index)
                                      .sort_index().alert_boundary_change)
        for version, f in [("exact", ext), ("p10_mc1000", mc)]:
            candidate = z.copy()
            candidate[categories] = f.to_numpy()
            candidate["coverage"] = candidate.p_event + candidate.p_no_event
            candidate["conditional_risk"] = candidate.p_event.div(candidate.coverage.where(
                candidate.coverage.gt(0)))
            candidate = candidate.reset_index()
            actual_score = summarize(candidate)
            actual_alarm = policy_metrics(event_ledger(candidate, .35), len(old_roster))
            expected = r.query("model == @model and solver == @version").iloc[0]
            for k, v in actual_score.items():
                np.testing.assert_allclose(v, expected[k], **TOL)
            for k in ("events", "matched", "false", "unscored", "precision", "recall", "F1"):
                np.testing.assert_allclose(actual_alarm[k], expected["alert_"+k], **TOL)
            out.append(dict(model=model, solver=version, max_leaves=int(n.sum(axis=1).max()),
                            pE_mae=(ext.p_event - mc.p_event).abs().mean(),
                            pE_max_difference=(ext.p_event - mc.p_event).abs().max(),
                            event_structural_zeros=int(structural.p_event.sum()),
                            event_mc_sampling_zeros=int((~structural.p_event & mc.p_event.eq(0)).sum()),
                            boundary_crossings=int(crossing.sum()), **actual_score, **actual_alarm))
    pd.DataFrame(out).to_csv(output / "exact_path.csv", index=False)


def main(work, first, output, solver_evidence):
    output.mkdir(parents=True, exist_ok=False)
    p_b, mb = locked_points(work/"input_b")
    p_c, _ = locked_points(work/"input_c")
    p_a, _ = locked_points(first/"qualification_feedback")
    points_b, points_c = set(p_b.match_id), set(p_c.match_id)
    assert len(mb["old_24"]) == 24 and len(mb["official_seven_prohibited"]) == 7
    assert points_b < points_c and set(p_a.match_id) == points_b
    cohorts = (p_c[~p_c.match_id.isin(points_b)].groupby("cohort")
               .agg(matches=("match_id", "nunique"), points=("point_no", "size")))
    runs = {"B": "run_b_legacy", "Legacy": "run_c_legacy",
            "Updated": "run_c_updated", "Delayed": "run_c_delayed"}
    pred, scores_out, alert_out, gap_out = {}, [], [], []
    policies = {}
    for version, folder in runs.items():
        run = work/folder
        points = p_b if version == "B" else p_c
        pred[version] = pd.read_parquet(run/"predictions.parquet",
                                        filters=[("match_id", "in", sorted(set(points.match_id)))])
        values, alarms, gaps = audit_models(run, version, pred[version], points, mb["old_roster_cohorts"])
        scores_out.extend(values)
        alert_out.extend(alarms)
        gap_out.extend(gaps)
        policies[version] = pd.read_csv(run/"policies.csv")
        reconstruct_choices(policies[version], policies[version] if version in ("B", "Legacy")
                            else policies["Legacy"])

    phase1_filter = [("match_id", "in", sorted(points_b))]
    base = pd.read_parquet(first/"expanded_development/predictions.parquet", filters=phase1_filter)
    feedback = pd.read_parquet(first/"feedback_verified/predictions.parquet", filters=phase1_filter)
    a = pd.concat([base[~base.model.isin(feedback.model)], feedback], ignore_index=True)
    b, c, u, d = [pred[v] for v in runs]
    def pick(f, name):
        return f[f.model.eq(name)]
    comparisons = [(pick(feedback, "role_Beta"), pick(feedback, "H1"), "A_original_Beta_minus_H1")]
    for name in sorted(set(a.model) & set(b.model)):
        comparisons.extend([(pick(b, name), pick(a, name), "B_minus_A/"+name),
                            (pick(c, name), pick(b, name), "C_minus_B/"+name)])
        if name in ("H1", "M0_refit", "EWMA", "role_Beta"):
            probs = ["p_event", "p_no_event", "p_unknown"]
            left = pick(a, name).set_index(KEY)[probs].sort_index()
            right = pick(b, name).set_index(KEY)[probs].sort_index()
            pd.testing.assert_frame_equal(left, right, **TOL)
    for name in ("H1", "role_Beta"):
        comparisons.extend([(pick(u, name), pick(c, name), "Updated_minus_Legacy/"+name),
                            (pick(d, name), pick(u, name), "Delayed_minus_Updated/"+name)])
    for x, version, names in [(c, "Legacy", ("H1", "M0_refit", "EWMA")), (u, "Updated", ("H1",))]:
        comparisons.extend((pick(x, "role_Beta"), pick(x, n), version+"_Beta_minus_"+n) for n in names)
    paired_out, sensitivity = [], []
    for left, right, tag in comparisons:
        intervals, by_event = paired(left, right, tag)
        paired_out.extend(intervals)
        sensitivity.extend(by_event)

    technical = []
    for model in ["E4_base_tech", "E4_dynamic_tech", "H1_serve_tech"]:
        old, new = (pick(x, model).set_index(KEY) for x in (a, b))
        assert old.index.is_unique and new.index.is_unique
        pd.testing.assert_index_equal(old.index.sort_values(), new.index.sort_values())
        marker = "novel_tech_available" if model == "H1_serve_tech" else "technical_all_available"
        replacement = "serve_technical_all_available" if model == "H1_serve_tech" else marker
        joint = old[marker].eq(True) & new[replacement].reindex(old.index).eq(True)
        for scope, key in [("all", old.index), ("joint_available", old.index[joint])]:
            for phase, x in [("A", old), ("B", new)]:
                sample = x.loc[key].reset_index()
                technical.append(dict(model=model, phase=phase, scope=scope,
                                      matches=sample.match_id.nunique(), **summarize(sample)))

    for name, values, keys in (
        ("paired", paired_out, ["comparison", "metric", "estimator", "method"]),
        ("event_sensitivity", sensitivity, ["comparison", "metric", "event", "scope"]),
        ("technical_ab_common", technical, ["model", "phase", "scope"]),
    ):
        x = pd.DataFrame(values)
        compare_table(x, work/"audit"/(name+".csv"), keys)
        x.to_csv(output/(name+".csv"), index=False)
    for name, values in [("scores", scores_out), ("alerts", alert_out), ("inner_thresholds", gap_out)]:
        pd.DataFrame(values).to_csv(output/(name+".csv"), index=False)
    cohorts.to_csv(output/"added_cohorts.csv")
    audit_exact(solver_evidence, mb["old_24"], output)
    print(f"B: {len(points_b)} matches, {len(p_b)} points; C: {len(points_c)} matches, {len(p_c)} points")
    print(f"{len(scores_out)} model/run comparisons; {len(alert_out)} aggregate policies; "
          f"{len(comparisons)} paired contrasts independently reproduced")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "first-phase", "output", "solver-evidence"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    main(args.work, args.first_phase, args.output, args.solver_evidence)
