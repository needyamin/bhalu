// t_ms.mt — smoke test for dataset splitting, CV and hyper-parameter search.
import "landlord/lib" as ll;
import "src/utils" as u;
import { RandomState } from "src/utils";
import "src/core" as core;
import { BaseEstimator } from "src/core";
import "src/metrics" as met;
import "src/regression" as R;
import { Ridge, DecisionTreeRegressor, LinearRegression } from "src/regression";
import "src/classification" as C;
import { LogisticRegression, KNeighborsClassifier } from "src/classification";
import "src/model_selection" as ms;
import { KFold, StratifiedKFold, RepeatedKFold, LeaveOneOut, LeavePOut,
         GroupKFold, GridSearchCV, RandomizedSearchCV, HalvingGridSearchCV,
         BayesianSearchCV } from "src/model_selection";

fn check(cond: bool, msg: string) {
    if not cond {
        throw "FAIL: " + msg;
    }
}

fn check_near(got: float, want: float, tol: float, msg: string) {
    if abs(got - want) > tol {
        throw "FAIL: " + msg + " (got " + string(got) + ", want " + string(want) + ")";
    }
}

fn pad(name: string, w: int) -> string {
    let s = name;
    while len(s) < w {
        s = s + " ";
    }
    return s;
}

fn round(v: float, nd: int) -> float {
    let f = u.pow_scalar(10.0, float(nd));
    return float(int(v * f + 0.5)) / f;
}

fn main() {
    let rng = RandomState(17);
    // ---- classification data
    let rows = list();
    let y = list();
    let centres = list(list(0.0, 0.0), list(4.0, 0.0), list(2.0, 4.0));
    let c = 0;
    while c < 3 {
        let i = 0;
        while i < 40 {
            rows.push(list(centres[c][0] + rng.normal(), centres[c][1] + rng.normal()));
            y.push(float(c));
            i += 1;
        }
        c += 1;
    }
    let X = u.from_rows(rows, 2);
    let Y = u.from_list(y);

    // ---- splitting
    let sp = ms.train_test_split(X, Y, 0.3, true, 3);
    print(pad("train_test_split", 30) + " train=" + string(sp["X_train"].shape[0])
        + " test=" + string(sp["X_test"].shape[0]));
    let ss = ms.stratified_split(X, Y, 0.3, 3);
    print(pad("stratified_split", 30) + " train=" + string(ss["X_train"].shape[0])
        + " test=" + string(ss["X_test"].shape[0]));
    let groups = list();
    let i = 0;
    while i < 120 {
        groups.push(i / 10);
        i += 1;
    }
    let gs = ms.group_split(X, Y, groups, 0.3, 3);
    print(pad("group_split", 30) + " train=" + string(gs["X_train"].shape[0])
        + " test=" + string(gs["X_test"].shape[0]));
    let tss = ms.time_series_split(X, Y, 4, 12);
    print(pad("time_series_split", 30) + " folds=" + string(len(tss))
        + " first_test=" + string(len(tss[0]["test_index"])));
    let tvt = ms.train_validation_test_split(X, Y, 0.2, 0.2, 3);
    print(pad("train_val_test_split", 30) + " train=" + string(tvt["X_train"].shape[0])
        + " val=" + string(tvt["X_validation"].shape[0])
        + " test=" + string(tvt["X_test"].shape[0]));

    // ---- CV iterators
    let kf = KFold(5, true, 3).split(120);
    print("");
    print(pad("KFold(5)", 30) + " folds=" + string(len(kf)) + " test0=" + string(len(kf[0]["test_index"])));
    let skf = StratifiedKFold(4, true, 3).split(y);
    print(pad("StratifiedKFold(4)", 30) + " folds=" + string(len(skf)));
    let rkf = RepeatedKFold(3, 2, 3).split(120);
    print(pad("RepeatedKFold(3x2)", 30) + " folds=" + string(len(rkf)));
    let loo = LeaveOneOut().split(20);
    print(pad("LeaveOneOut", 30) + " folds=" + string(len(loo)));
    let lpo = LeavePOut(2).split(8);
    print(pad("LeavePOut(2) on 8", 30) + " folds=" + string(len(lpo)));
    let gkf = GroupKFold(4).split(groups);
    print(pad("GroupKFold(4)", 30) + " folds=" + string(len(gkf)));

    // ---- cross_val_score
    print("");
    let lr = LogisticRegression(1.0, "l2", true, 300, 1.0e-6, null, "auto");
    let scores = ms.cross_val_score(lr, X, Y, 5, "accuracy", null);
    print(pad("cv accuracy", 30) + " mean=" + string(round(ms.mean_of(scores), 4))
        + " std=" + string(round(ms.std_of(scores), 4))
        + " n=" + string(len(scores)));
    let cv = ms.cross_validate(lr, X, Y, 5, "accuracy", null);
    print(pad("cross_validate", 30) + " mean=" + string(round(cv["mean"], 4))
        + " fit_ms0=" + string(cv["fit_time"][0]));
    let oof = ms.cross_val_predict(lr, X, Y, 5);
    print(pad("cross_val_predict", 30) + " n=" + string(len(oof.data))
        + " acc=" + string(round(met.accuracy_score(Y, oof), 4)));

    // ---- GridSearchCV on regression
    let rrows = list();
    let ry = list();
    let r2 = RandomState(23);
    let j = 0;
    while j < 100 {
        let a = r2.uniform(-3.0, 3.0);
        let b = r2.uniform(-3.0, 3.0);
        rrows.push(list(a, b));
        ry.push(1.5 * a - 2.0 * b + 0.5 + 0.3 * r2.normal());
        j += 1;
    }
    let XR = u.from_rows(rrows, 2);
    let YR = u.from_list(ry);
    print("");
    let grid = map("alpha", list(0.001, 0.01, 0.1, 1.0, 10.0));
    let gs2 = GridSearchCV(Ridge(1.0, true), grid, 4, "r2", true);
    gs2.fit(XR, YR);
    print(pad("GridSearchCV", 30) + " best_alpha=" + string(gs2.best_params_["alpha"])
        + " best=" + string(round(gs2.best_score_, 4))
        + " cands=" + string(gs2.n_candidates_));
    print(pad("  predict r2", 30) + " " + string(round(met.r2_score(YR, gs2.predict(XR)), 4)));

    let rdist = map("alpha", map("low", 0.001, "high", 5.0),
                    "fit_intercept", list(true, false));
    let rs = RandomizedSearchCV(Ridge(1.0, true), rdist, 8, 4, "r2", true, 5);
    rs.fit(XR, YR);
    print(pad("RandomizedSearchCV", 30) + " best=" + string(round(rs.best_score_, 4))
        + " alpha=" + string(round(float(rs.best_params_["alpha"]), 4)));

    let hs = HalvingGridSearchCV(Ridge(1.0, true), grid, 3, "r2", 2, 0.3, 1.0, true, 5);
    hs.fit(XR, YR);
    print(pad("HalvingGridSearchCV", 30) + " best=" + string(round(hs.best_score_, 4))
        + " alpha=" + string(hs.best_params_["alpha"])
        + " rounds=" + string(len(hs.cv_results_["rounds"])));

    let bspace = map("alpha", map("low", 0.001, "high", 10.0));
    let bs = BayesianSearchCV(Ridge(1.0, true), bspace, 12, 3, "r2", 4, true, 5);
    bs.fit(XR, YR);
    print(pad("BayesianSearchCV", 30) + " best=" + string(round(bs.best_score_, 4))
        + " alpha=" + string(round(float(bs.best_params_["alpha"]), 4))
        + " trials=" + string(len(bs.history_)));

    // ---- diagnostics
    print("");
    let lc = ms.learning_curve(Ridge(0.1, true), XR, YR, 3, null, "r2");
    print(pad("learning_curve", 30) + " sizes=" + string(lc["train_sizes"]));
    print(pad("  test_mean", 30) + " " + string(round(lc["test_score_mean"][0], 3))
        + " -> " + string(round(lc["test_score_mean"][len(lc["test_score_mean"]) - 1], 3)));
    let vc = ms.validation_curve(Ridge(1.0, true), XR, YR, "alpha", list(0.001, 0.1, 1.0, 10.0), 3, "r2");
    print(pad("validation_curve", 30) + " test=" + string(round(vc["test_score"][0], 3))
        + "," + string(round(vc["test_score"][1], 3))
        + "," + string(round(vc["test_score"][2], 3))
        + "," + string(round(vc["test_score"][3], 3)));
    let cmp = ms.compare_models(list(
        list("ridge", Ridge(0.1, true)),
        list("tree", DecisionTreeRegressor(6, 2, 1, null, "squared_error", "best", 3)),
        list("ols", LinearRegression(true))
    ), XR, YR, 4, "r2");
    let q = 0;
    while q < len(cmp) {
        print(pad("compare " + string(cmp[q]["name"]), 30) + " mean=" + string(round(cmp[q]["mean"], 4)));
        q += 1;
    }
    let nc = ms.nested_cross_validate(GridSearchCV(Ridge(1.0, true), grid, 3, "r2", true), XR, YR, 3, 3, "r2");
    print(pad("nested CV", 30) + " mean=" + string(round(nc["mean"], 4)));
    // ---- regression guards ------------------------------------------------
    // `scoring=null` must dispatch on the estimator *family*. A previous
    // version compared kind() (the class name, e.g. "Ridge") against the
    // family string "regressor", fell through to "accuracy", and returned
    // 0.0 for every fold of a regression model.
    let bare = ms.cross_val_score(Ridge(0.1, true), XR, YR, 3);
    check(len(bare) == 3, "cross_val_score returns one score per fold");
    let bi = 0;
    while bi < len(bare) {
        check(bare[bi] > 0.5,
              "default scoring on a regressor must be R2, not accuracy (fold " +
              string(bi) + " = " + string(bare[bi]) + ")");
        bi += 1;
    }
    check(ms.default_scoring(Ridge(0.1, true), YR) == "r2",
          "default_scoring(Ridge) == r2");
    check(ms.default_scoring(LogisticRegression(), Y) == "accuracy",
          "default_scoring(LogisticRegression) == accuracy");
    check(Ridge(0.1, true).family() == "regressor", "Ridge.family() == regressor");
    check(LogisticRegression().family() == "classifier",
          "LogisticRegression.family() == classifier");

    // A fitted search object must report itself fitted, and must inherit the
    // family of the estimator it wraps.
    let g2 = GridSearchCV(Ridge(1.0, true), grid, 3);
    check(not g2.is_fitted(), "search is unfitted before fit");
    g2.fit(XR, YR);
    check(g2.is_fitted(), "search reports fitted after fit");
    check(g2.family() == "regressor", "search inherits the wrapped family");
    check(g2.predict(XR).shape[0] == XR.shape[0],
          "search delegates predict to the best estimator");

    print("done");
}
