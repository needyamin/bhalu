// examples/13_model_selection.mt — the 9 splitters and 5 search objects in
// `ml/model_selection`, plus the cross-validation entry points.
//
//   spid3r run examples/13_model_selection.mt
//
// A splitter answers one question: which rows are allowed to be seen during
// fitting. Getting that wrong is the most common way a model looks better than
// it is, so the example spends most of its length on the splitters and only
// then shows the searches built on top of them.
//
//   random          KFold, RepeatedKFold
//   class-aware     StratifiedKFold
//   exhaustive      LeaveOneOut, LeavePOut
//   group-aware     GroupKFold, GroupShuffleSplit, StratifiedGroupKFold
//   temporal        TimeSeriesSplit
//
//   search          GridSearchCV, RandomizedSearchCV, HalvingGridSearchCV,
//                   HalvingRandomSearchCV, BayesianSearchCV

import "landlord/lib" as ll;
import "src/utils" as u;
import { RandomState } from "src/utils";
import "src/model_selection" as ms;
import {
    KFold, StratifiedKFold, RepeatedKFold, LeaveOneOut, LeavePOut,
    GroupKFold, TimeSeriesSplit, GroupShuffleSplit, StratifiedGroupKFold,
    GridSearchCV, RandomizedSearchCV, HalvingGridSearchCV, HalvingRandomSearchCV,
    BayesianSearchCV,
    cross_val_score, cross_validate, cross_val_predict, learning_curve,
    validation_curve, permutation_test_score, nested_cross_validate,
    train_validation_test_split, train_test_split, stratified_split,
    stratified_group_rows
} from "src/model_selection";
import { Ridge, DecisionTreeRegressor, RandomForestRegressor } from "src/regression";
import { LogisticRegression } from "src/classification";
import "src/preprocessing" as pp;
import { StandardScaler } from "src/preprocessing";
import "src/pipeline" as pl;
import { Pipeline } from "src/pipeline";
import "src/metrics" as met;

fn main() {
    println("SPID3R ML " + u.ML_VERSION + " — model selection");
    println("");

    let n = 60;
    println("n = " + string(n) + " rows for every splitter below");
    println("");

    // -----------------------------------------------------------------------
    // 1. the splitters
    // -----------------------------------------------------------------------
    println("1. splitters -> fold sizes");
    println("   " + u.pad_right("splitter", 26) + u.pad_right("folds", 7) + "first fold (train / test)");

    // KFold takes the row count.
    let kf = KFold(5, true, 1);
    report("KFold(5, shuffle)", kf.split(n));

    // RepeatedKFold is KFold run several times with different seeds — the
    // variance of the score estimate shrinks, the bias does not.
    let rkf = RepeatedKFold(5, 3, 1);
    report("RepeatedKFold(5, 3)", rkf.split(n));

    // StratifiedKFold takes the labels, not the count, so each fold keeps the
    // class ratio. With 3 classes of 20 the folds should be exactly balanced.
    let y3 = list();
    let i = 0;
    while i < n {
        y3.push(float(i % 3));
        i += 1;
    }
    report("StratifiedKFold(5)", StratifiedKFold(5, true, 1).split(y3));

    // Leave-one-out: n folds, each test set is a single row.
    report("LeaveOneOut", LeaveOneOut().split(n));

    // Leave-p-out is the combinatorial version; p=2 on 60 rows is 1770 folds.
    let lpo = LeavePOut(2);
    report("LeavePOut(2)", lpo.split(n));

    // Group-aware: rows from the same subject must not straddle the split.
    let groups = list();
    i = 0;
    while i < n {
        groups.push(string(i % 6));
        i += 1;
    }
    report("GroupKFold(6)", GroupKFold(6).split(groups));

    // GroupShuffleSplit is the cheap version: one random draw of whole groups.
    report("GroupShuffleSplit", GroupShuffleSplit(1, 0.25, 1).split(groups));

    // StratifiedGroupKFold needs both labels and groups at once, which is why
    // it takes a list of maps rather than one list.
    let sg_rows = stratified_group_rows(y3, groups);
    report("StratifiedGroupKFold", StratifiedGroupKFold(5).split(sg_rows));

    // TimeSeriesSplit never trains on the future: fold k tests on the block
    // after the block it trained on.
    report("TimeSeriesSplit(5)", TimeSeriesSplit(5, null).split(n));
    println("");

    // -----------------------------------------------------------------------
    // 2. the cross-validation entry points
    // -----------------------------------------------------------------------
    println("2. cross-validation functions");
    let rng = RandomState(88);
    let rows = list();
    let ys = list();
    i = 0;
    while i < 120 {
        let a = rng.normal();
        let b = rng.normal();
        let c = rng.normal();
        rows.push(list(a, b, c));
        ys.push(3.0 * a - 2.0 * b + 0.5 * c + rng.normal() * 0.4);
        i += 1;
    }
    let X = u.from_rows(rows, 3);
    let y = u.from_list(ys);
    let model = Ridge(1.0, true);

    // scores only
    let scores = cross_val_score(model, X, y, 5, "r2", null);
    println("   cross_val_score(5, r2)      " + scores_string(scores));

    // scores + timings + fitted estimators
    let cv = cross_validate(model, X, y, 5, "r2", null);
    println("   cross_validate mean / std   " + u.fmt_float(cv["mean"], 4) +
            " / " + u.fmt_float(cv["std"], 4));

    // out-of-fold predictions: every row predicted exactly once, by a model
    // that did not see it
    let oof = cross_val_predict(model, X, y, 5, "predict");
    println("   cross_val_predict           " + string(oof.shape) +
            "  (R2 of the pooled out-of-fold predictions = " +
            u.fmt_float(met.r2_score(y, oof), 4) + ")");

    // a three-way split when you need a final untouched set as well
    let tv = train_validation_test_split(X, y, 0.2, 0.2, 3);
    println("   train_validation_test_split train " + string(tv["X_train"].shape[0]) +
            "  val " + string(tv["X_validation"].shape[0]) +
            "  test " + string(tv["X_test"].shape[0]));

    // learning curve: does more data help, or is the model saturated?
    let lc = learning_curve(model, X, y, 4, list(20.0, 40.0, 60.0, 80.0), "r2");
    println("   learning_curve              train " +
            u.fmt_float(lc["train_score_mean"][0], 3) + " -> " +
            u.fmt_float(lc["train_score_mean"][3], 3) + "   test " +
            u.fmt_float(lc["test_score_mean"][0], 3) + " -> " +
            u.fmt_float(lc["test_score_mean"][3], 3));

    // validation curve: one hyper-parameter, swept
    let vc = validation_curve(model, X, y, "alpha", list(0.01, 1.0, 100.0, 1000.0), 4, "r2");
    println("   validation_curve(alpha)     " + u.fmt_float(vc["test_score"][0], 4) +
            " / " + u.fmt_float(vc["test_score"][1], 4) +
            " / " + u.fmt_float(vc["test_score"][2], 4) +
            " / " + u.fmt_float(vc["test_score"][3], 4));

    // permutation test: is the score better than what a shuffled target gives?
    let pt = permutation_test_score(model, X, y, 4, "r2", null, 20, 3);
    println("   permutation_test_score      score " + u.fmt_float(pt["score"], 4) +
            "  null mean " + u.fmt_float(pt["null_mean"], 4) +
            "  p = " + u.fmt_float(pt["pvalue"], 4));
    println("");

    // -----------------------------------------------------------------------
    // 3. the five search objects
    // -----------------------------------------------------------------------
    // A pipeline so the search has a nested parameter name to work with:
    // `model__alpha` addresses the step called "model".
    let steps = list();
    steps.push(map("name", "scale", "est", StandardScaler()));
    steps.push(map("name", "model", "est", Ridge(1.0, true)));
    let pipe = Pipeline(steps);

    println("3. searches over model__alpha on the same pipeline");
    println("   " + u.pad_right("search", 30) + u.pad_left("best score", 11) +
            "   best alpha");

    let grid = map("model__alpha", list(0.01, 0.1, 1.0, 10.0, 100.0));

    let gs = GridSearchCV(pipe, grid, 4, "r2", true);
    gs.fit(X, y);
    println("   " + u.pad_right("GridSearchCV", 30) +
            u.pad_left(u.fmt_float(gs.best_score_, 4), 11) +
            "   " + string(gs.best_params_["model__alpha"]));

    let rs = RandomizedSearchCV(pipe, grid, 3, 4, "r2", true, 5);
    rs.fit(X, y);
    println("   " + u.pad_right("RandomizedSearchCV(3)", 30) +
            u.pad_left(u.fmt_float(rs.best_score_, 4), 11) +
            "   " + string(rs.best_params_["model__alpha"]));

    // halving searches evaluate many candidates on a small budget first, then
    // keep the survivors — the same answer for a fraction of the fits
    let hg = HalvingGridSearchCV(pipe, grid, 3, "r2", 3, 0.3, 1.0, true);
    hg.fit(X, y);
    println("   " + u.pad_right("HalvingGridSearchCV", 30) +
            u.pad_left(u.fmt_float(hg.best_score_, 4), 11) +
            "   " + string(hg.best_params_["model__alpha"]));

    let hr = HalvingRandomSearchCV(pipe, grid, 4, 3, "r2", 3, 0.3, 1.0, true, 5);
    hr.fit(X, y);
    println("   " + u.pad_right("HalvingRandomSearchCV", 30) +
            u.pad_left(u.fmt_float(hr.best_score_, 4), 11) +
            "   " + string(hr.best_params_["model__alpha"]));

    // Bayesian search models the response surface instead of sampling it
    let space = map("model__alpha", map("low", 0.01, "high", 100.0));
    let bs = BayesianSearchCV(pipe, space, 15, 3, "r2", 6, true, 5);
    bs.fit(X, y);
    println("   " + u.pad_right("BayesianSearchCV(15)", 30) +
            u.pad_left(u.fmt_float(bs.best_score_, 4), 11) +
            "   " + u.fmt_float(float(bs.best_params_["model__alpha"]), 4));
    println("   (BayesianSearchCV takes a *space*, not a value list: either a" +
            " map with low/high for a continuous range, or a plain list for a" +
            " discrete one. There is no log-scale option, so give it a range" +
            " you would actually consider — over six decades of alpha, twelve" +
            " uniform draws are all it has to go on.)");
    println("");

    // -----------------------------------------------------------------------
    // 4. nested CV: the only honest number after a search
    // -----------------------------------------------------------------------
    println("4. nested cross-validation");
    let outer = GridSearchCV(pipe, grid, 3, "r2", true);
    let ncv = nested_cross_validate(outer, X, y, 4, 3, "r2");
    println("   inner search best score  = " + u.fmt_float(gs.best_score_, 4) +
            "  <- optimistically biased");
    println("   nested outer mean        = " + u.fmt_float(ncv["mean"], 4) +
            "  <- honest");
    println("   here the two agree to four decimals: the grid is coarse and the" +
            " pipeline is already well specified, so there is little for the" +
            " search to overfit. The gap opens when the search has many" +
            " candidates and the folds are small — which is exactly when a" +
            " single cross-validated score after tuning is not the number to" +
            " quote.");
    println("");

    // -----------------------------------------------------------------------
    // 5. compare_models: the leaderboard helper
    // -----------------------------------------------------------------------
    println("5. compare_models");
    let cm = ms.compare_models(
        list(list("ridge", Ridge(1.0, true)), list("rf", RandomForestRegressor(60))),
        X, y, 5, "r2");
    let ci = 0;
    while ci < len(cm) {
        let e = cm[ci];
        println("   " + u.pad_right(string(e["name"]), 10) +
                "mean " + u.fmt_float(float(e["mean"]), 4) +
                "  std " + u.fmt_float(float(e["std"]), 4) +
                "  folds " + string(len(e["scores"])));
        ci += 1;
    }
    println("   it is cross_val_score in a loop, with the mean and std filled in." +
            " Useful for the first look; not a substitute for a nested search.");

    println("");
    println("done");
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// Print fold count and the sizes of the first fold.
fn report(name: string, folds: list) {
    let f = folds[0];
    let tr = f["train_index"];
    let te = f["test_index"];
    println("   " + u.pad_right(name, 26) + u.pad_right(string(len(folds)), 7) +
            string(len(tr)) + " / " + string(len(te)) +
            "   (remaining folds: " + string(len(folds) - 1) + ")");
}

fn scores_string(xs: list) -> string {
    let out = "";
    let i = 0;
    while i < len(xs) {
        if i > 0 {
            out += " ";
        }
        out += u.fmt_float(float(xs[i]), 4);
        i += 1;
    }
    return out;
}
