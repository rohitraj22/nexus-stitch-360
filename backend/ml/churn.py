"""
Gradient-boosted (LightGBM) 30-day churn model with SHAP explanations.

Features come from what the pipeline observed, never from ground truth:
events attributed to a customer by the identity GNN, sessions stitched by
Flink, sliding-window friction incidents from Flink, plus CRM attributes
(tenure, spend, tier).

SHAP values (TreeExplainer) are reported per customer. They are additive in
log-odds; for display each customer's log-odds contributions are rescaled into
"risk points" that sum exactly to (predicted risk - base risk), so an analyst
can read e.g. "+18.2 pts from unresolved sessions in the last 45 days".

Baselines on the same split: logistic regression on the same features, and
the hand-written Friction Index formula the project used before.
"""

from __future__ import annotations

import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backend import config

TIER_RANK = {"Classic": 0, "Gold": 1, "Platinum": 2, "Elite": 3}

FEATURES = {
    # journey friction
    "mean_friction": "Average friction per touch",
    "max_friction": "Worst single touch friction",
    "p90_friction": "90th percentile friction",
    "share_high_friction": "Share of touches with high friction",
    "max_friction_30d": "Worst friction, last 30 days",
    "top3_session_friction": "Mean friction of the 3 worst sessions",
    "n_friction_incidents": "Flink cross-channel friction incidents",
    "n_incidents_30d": "Friction incidents, last 30 days",
    # resolution
    "n_failed_events": "Failed touches",
    "n_failed_30d": "Failed touches, last 30 days",
    "n_unresolved_sessions": "Sessions ending unresolved",
    "unresolved_sessions_45d": "Sessions ending in failure, last 45 days",
    "no_resolution_sessions_45d": "Sessions with no resolution, last 45 days",
    "abandon_share": "Share of sessions abandoned without resolution",
    "escalations_45d": "Digital-to-assisted escalations, last 45 days",
    "n_negative_sentiment": "Frustrated or angry touches",
    # channel behaviour
    "n_sessions": "Stitched sessions",
    "n_events": "Total touches",
    "events_per_session": "Touches per session",
    "n_channels_used": "Distinct channels used",
    "share_cross_channel_sessions": "Share of sessions spanning channels",
    "channel_switches": "Channel switches inside sessions",
    "share_assisted": "Share of touches via call center / in person",
    "days_since_last_event": "Days since last touch",
    "n_events_30d": "Touches, last 30 days",
    # relationship
    "tenure_months": "Tenure (months)",
    "log_annual_spend": "Annual spend (log)",
    "tier_rank": "Card tier",
}
FRICTION_FEATURES = {"mean_friction", "max_friction", "p90_friction", "share_high_friction", "max_friction_30d",
                     "top3_session_friction", "no_resolution_sessions_45d", "abandon_share", "escalations_45d",
                     "n_friction_incidents", "n_incidents_30d", "n_failed_events", "n_failed_30d",
                     "n_unresolved_sessions", "unresolved_sessions_45d", "n_negative_sentiment",
                     "channel_switches", "share_cross_channel_sessions"}


def _risk_level(p: float) -> str:
    return "CRITICAL" if p >= 0.5 else "HIGH" if p >= 0.3 else "MODERATE" if p >= 0.15 else "LOW"


def _next_best_action(level: str, top_driver: str | None) -> str:
    if level == "LOW":
        return "Routine relationship management; no intervention needed"
    by_driver = {
        "unresolved_sessions_45d": "Assign a case owner to close the open issue and confirm resolution by phone",
        "n_unresolved_sessions": "Assign a case owner to close the open issue and confirm resolution by phone",
        "n_failed_30d": "Proactive outreach about the recent failed transactions, with a service credit",
        "n_failed_events": "Proactive outreach about the recent failed transactions, with a service credit",
        "max_friction_30d": "Service-recovery call from a senior agent within 24 hours",
        "n_incidents_30d": "Service-recovery call from a senior agent within 24 hours",
        "n_friction_incidents": "Fix the digital journey that keeps sending this customer to the call center",
        "channel_switches": "Fix the digital journey that keeps sending this customer to the call center",
        "share_assisted": "Offer a dedicated concierge line to cut repeat contacts",
        "days_since_last_event": "Re-engagement offer: the customer has gone quiet",
    }
    action = by_driver.get(top_driver or "", "Personalised retention offer reviewed by the account team")
    return ("URGENT: " if level == "CRITICAL" else "") + action


def friction_index(df: pd.DataFrame) -> pd.Series:
    """The project's original descriptive KPI (0-100), kept as a baseline score."""
    base = df["mean_friction"] * 50
    switches = np.minimum(df["channel_switches"] * 12, 30)
    unresolved = np.minimum(df["n_unresolved_sessions"] * 15, 30)
    return np.minimum(base + switches + unresolved, 100).round(1)


def build_features(customers: pd.DataFrame, events: pd.DataFrame, stitched: pd.DataFrame,
                   sessions: pd.DataFrame, incidents: pd.DataFrame) -> pd.DataFrame:
    now = events["ts"].max()
    ev = events[["event_id", "ts", "channel", "friction_score", "sentiment", "resolution_status"]].merge(
        stitched[["event_id", "person_id", "session_id"]], on="event_id")
    ev = ev[ev["person_id"].isin(customers["cust_id"])].rename(columns={"person_id": "cust_id"})
    ev["recent30"] = ev["ts"] >= now - 30 * 86400
    ev["high"] = ev["friction_score"] >= 0.6
    ev["failed"] = ev["resolution_status"] == "failed"
    ev["negative"] = ev["sentiment"].isin(["frustrated", "angry"])
    ev["assisted"] = ev["channel"].isin(["call_center", "in_person"])

    g = ev.groupby("cust_id")
    f = pd.DataFrame({
        "n_events": g.size(),
        "mean_friction": g["friction_score"].mean(),
        "max_friction": g["friction_score"].max(),
        "p90_friction": g["friction_score"].quantile(0.9),
        "share_high_friction": g["high"].mean(),
        "n_failed_events": g["failed"].sum(),
        "n_negative_sentiment": g["negative"].sum(),
        "share_assisted": g["assisted"].mean(),
        "n_channels_used": g["channel"].nunique(),
        "days_since_last_event": (now - g["ts"].max()) / 86400,
    })
    r = ev[ev["recent30"]].groupby("cust_id")
    f["n_events_30d"] = r.size()
    f["max_friction_30d"] = r["friction_score"].max()
    f["n_failed_30d"] = r["failed"].sum()

    # channel switches inside stitched sessions (events ordered by event time)
    ev = ev.sort_values(["session_id", "ts"])
    ev["switch"] = (ev["session_id"] == ev["session_id"].shift()) & (ev["channel"] != ev["channel"].shift())
    f["channel_switches"] = ev.groupby("cust_id")["switch"].sum()
    # escalation: within one session, a digital touch followed later by an assisted one
    recent_ev = ev[ev["ts"] >= now - 45 * 86400]
    keys = ["cust_id", "session_id"]
    first_digital = recent_ev[~recent_ev["assisted"]].groupby(keys)["ts"].min()
    last_assisted = recent_ev[recent_ev["assisted"]].groupby(keys)["ts"].max()
    both = pd.concat([first_digital.rename("d"), last_assisted.rename("a")], axis=1).dropna()
    f["escalations_45d"] = both[both["d"] < both["a"]].groupby(level=0).size()

    s = sessions[sessions["person_id"].isin(customers["cust_id"])].copy()
    s["unresolved"] = (s["n_resolved"] == 0) & (s["n_failed"] >= 1)
    s["recent45"] = s["session_end"] >= pd.Timestamp(now - 45 * 86400, unit="s", tz="UTC")
    sg = s.groupby("person_id")
    f["n_sessions"] = sg.size()
    f["share_cross_channel_sessions"] = (s["n_channels"] >= 2).groupby(s["person_id"]).mean()
    f["n_unresolved_sessions"] = sg["unresolved"].sum()
    f["unresolved_sessions_45d"] = s[s["recent45"]].groupby("person_id")["unresolved"].sum()
    s["no_resolution"] = s["n_resolved"] == 0
    s["abandoned"] = (s["n_resolved"] == 0) & (s["n_failed"] == 0)
    f["no_resolution_sessions_45d"] = s[s["recent45"]].groupby("person_id")["no_resolution"].sum()
    f["abandon_share"] = s.groupby("person_id")["abandoned"].mean()
    f["top3_session_friction"] = (s.sort_values("max_friction", ascending=False).groupby("person_id").head(3)
                                  .groupby("person_id")["max_friction"].mean())
    f["events_per_session"] = f["n_events"] / f["n_sessions"]

    inc = incidents[incidents["person_id"].isin(customers["cust_id"])]
    f["n_friction_incidents"] = inc.groupby("person_id").size()
    f["n_incidents_30d"] = inc[inc["end"] >= pd.Timestamp(now - 30 * 86400, unit="s", tz="UTC")] \
        .groupby("person_id").size()

    c = customers.set_index("cust_id")
    out = f.reindex(c.index)
    out["days_since_last_event"] = out["days_since_last_event"].fillna(365)
    out = out.fillna(0)
    out["tenure_months"] = c["tenure_months"]
    out["log_annual_spend"] = np.log1p(c["annual_spend_usd"])
    out["tier_rank"] = c["tier"].map(TIER_RANK)
    return out[list(FEATURES)].astype(float)


def _shap_values(model: lgb.LGBMClassifier, X: pd.DataFrame) -> tuple[np.ndarray, float, str]:
    try:
        import shap
        explainer = shap.TreeExplainer(model.booster_)
        sv = explainer.shap_values(X)
        sv = sv[1] if isinstance(sv, list) else sv
        base = explainer.expected_value
        base = float(base[1] if np.ndim(base) else base)
        return np.asarray(sv), base, "shap.TreeExplainer"
    except Exception:  # shap unavailable: LightGBM's built-in TreeSHAP gives the same numbers
        contrib = model.booster_.predict(X, pred_contrib=True)
        return contrib[:, :-1], float(contrib[0, -1]), "LightGBM pred_contrib (TreeSHAP)"


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def train(features: pd.DataFrame, labels: pd.Series, seed: int = 42, log=print,
          oracle: pd.Series | None = None):
    """`oracle` (optional) is the generator's true churn probability, used only to report the
    best AUC any model could reach on this data."""
    X, y = features, labels.astype(int)
    X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.125, stratify=y_tmp,
                                                      random_state=seed)
    model = lgb.LGBMClassifier(
        n_estimators=2000, learning_rate=0.02, num_leaves=15, min_child_samples=40, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0, random_state=seed, verbose=-1)
    t0 = time.time()
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], eval_metric="auc",
              callbacks=[lgb.early_stopping(100, verbose=False)])
    train_seconds = time.time() - t0
    p = model.predict_proba(X_test)[:, 1]

    logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    logreg.fit(X_train, y_train)
    p_lr = logreg.predict_proba(X_test)[:, 1]
    fi = friction_index(X_test)

    order = np.argsort(-p)
    top10 = order[: max(1, len(p) // 10)]
    base_rate = y_test.mean()
    metrics = {
        "model": "LightGBM gradient-boosted decision trees",
        "customers": int(len(X)), "train": int(len(X_train)), "test": int(len(X_test)),
        "features": len(FEATURES), "churn_rate": round(float(y.mean()), 4),
        "best_iteration": int(model.best_iteration_ or model.n_estimators),
        "train_seconds": round(train_seconds, 1),
        "test_roc_auc": round(float(roc_auc_score(y_test, p)), 4),
        "test_pr_auc": round(float(average_precision_score(y_test, p)), 4),
        "test_brier": round(float(brier_score_loss(y_test, p)), 4),
        "top_decile_lift": round(float(y_test.values[top10].mean() / base_rate), 2),
        "baselines": {
            "logistic_regression_roc_auc": round(float(roc_auc_score(y_test, p_lr)), 4),
            "friction_index_formula_roc_auc": round(float(roc_auc_score(y_test, fi)), 4),
        },
    }
    if oracle is not None:
        metrics["baselines"]["oracle_true_probability_roc_auc"] = round(
            float(roc_auc_score(y_test, oracle.reindex(y_test.index))), 4)
    log(json.dumps(metrics, indent=2))
    return model, metrics


def explain_all(model: lgb.LGBMClassifier, X: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    sv, base_logit, method = _shap_values(model, X)
    p = model.predict_proba(X)[:, 1]
    base_p = float(_sigmoid(base_logit))
    total = sv.sum(1)
    scale = np.where(np.abs(total) > 1e-9, (p - base_p) * 100 / np.where(total == 0, 1, total), 0.0)
    points = sv * scale[:, None]

    names = list(FEATURES)
    rows = []
    for i, cid in enumerate(X.index):
        idx = np.argsort(-np.abs(points[i]))[:6]
        contribs = [{"feature": names[j], "label": FEATURES[names[j]], "value": round(float(X.iat[i, j]), 3),
                     "shap_log_odds": round(float(sv[i, j]), 4), "risk_points": round(float(points[i, j]), 2)}
                    for j in idx]
        top_up = next((c["feature"] for c in contribs if c["risk_points"] > 0), None)
        level = _risk_level(float(p[i]))
        friction_pts = float(sum(points[i, j] for j, n in enumerate(names) if n in FRICTION_FEATURES))
        rows.append({"cust_id": cid, "churn_prob": round(float(p[i]), 4), "risk_level": level,
                     "next_best_action": _next_best_action(level, top_up),
                     "friction_risk_points": round(friction_pts, 2),
                     "shap": json.dumps(contribs)})
    scores = pd.DataFrame(rows)
    scores["friction_index"] = friction_index(X).values

    mean_abs = np.abs(sv).mean(0)
    importance = sorted(({"feature": n, "label": FEATURES[n], "mean_abs_shap": round(float(v), 4)}
                         for n, v in zip(names, mean_abs)), key=lambda r: -r["mean_abs_shap"])
    high = scores["churn_prob"] >= 0.3
    summary = {
        "explainer": method,
        "base_risk_pct": round(base_p * 100, 2),
        "global_importance": importance,
        "friction_share_of_shap": round(float(mean_abs[[n in FRICTION_FEATURES for n in names]].sum()
                                              / mean_abs.sum()), 4),
        "avg_friction_risk_points_high_risk": round(float(scores.loc[high, "friction_risk_points"].mean()), 2)
        if high.any() else 0.0,
    }
    return scores, summary


def run(log=print) -> dict:
    config.ensure_dirs()
    customers = pd.read_parquet(config.DATA_DIR / "customers.parquet")
    events = pd.read_parquet(config.DATA_DIR / "events.parquet")
    stitched = pd.read_parquet(config.FLINK_DIR / "stitched_events.parquet")
    sessions = pd.read_parquet(config.FLINK_DIR / "sessions.parquet")
    incidents = pd.read_parquet(config.FLINK_DIR / "incidents.parquet")

    X = build_features(customers, events, stitched, sessions, incidents)
    y = customers.set_index("cust_id")["churned_30d"].reindex(X.index)
    oracle = customers.set_index("cust_id")["churn_probability_true"].reindex(X.index)
    model, metrics = train(X, y, log=log, oracle=oracle)
    scores, summary = explain_all(model, X)
    metrics["explanations"] = summary

    model.booster_.save_model(str(config.MODEL_DIR / "churn_lgbm.txt"))
    X.reset_index().rename(columns={"index": "cust_id"}).to_parquet(
        config.MODEL_DIR / "churn_features.parquet", index=False)
    scores.to_parquet(config.MODEL_DIR / "churn_scores.parquet", index=False)
    return metrics


if __name__ == "__main__":
    run()
