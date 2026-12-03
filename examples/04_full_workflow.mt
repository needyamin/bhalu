// examples/04_full_workflow.mt — the "professional modelling" workflow.
//
//   spid3r run examples/04_full_workflow.mt
//
// Demonstrates, in order:
//   1. a leakage-safe preprocessing + model Pipeline
//   2. cross-validation and a hyper-parameter search over `step__param`
//   3. nested cross-validation for an unbiased performance estimate
//   4. global and local explanations (permutation importance, SHAP, PDP)
//   5. versioned persistence with an integrity check
//   6. anomaly screening of the held-out data

import "landlord/lib" as ll;
import "src/utils" as u;
import { RandomState, Progress } from "src/utils";
import "src/preprocessing" as pp;
import { StandardScaler, SimpleImputer, PolynomialFeatures } from "src/preprocessing";
import "src/regression" as reg;
import { Ridge, RandomForestRegressor } from "src/regression";
import "src/pipeline" as pl;
import { Pipeline, make_pipeline } from "src/pipeline";
import "src/model_selection" as ms;
import { train_test_split, cross_validate, GridSearchCV, nested_cross_validate,
         learning_curve } from "src/model_selection";
import "src/explain" as ex;
import "src/anomaly" as anom;
import { IsolationForest } from "src/anomaly";
import "src/persistence" as pers;
import "src/metrics" as met;

fn main() {
    // ---- data: y depends non-linearly on x0, linearly on x1, and x2/x3 are noise
    let rng = RandomState(808);
    let rows = list();
    let ys = list();
    let i = 0;
    while i < 500 {
        let a = rng.normal();
        let b = rng.normal();
        let c = rng.normal();
        let d = rng.normal();
        rows.push(list(a, b, c, d));
        ys.push(2.0 * a * a + 1.5 * b - 0.8 * c + rng.normal() * 0.1);
        i += 1;
    }
    let X = u.from_rows(rows, 4);
    let y = u.from_list(ys);
    println("dataset: " + string(X.shape) + "  (x0 quadratic, x1 linear, x2/x3 noise)");

    // ---- 1. a leakage-safe pipeline
    let steps = list();
    steps.push(map("name", "scale", "est", StandardScaler()));
    // interaction_only=false so that x0*x0 is available to the model
    steps.push(map("name", "poly", "est", PolynomialFeatures(2, false, true)));
    steps.push(map("name", "model", "est", Ridge(1.0, true)));
    let pipe = Pipeline(steps);
    println("");
    println("pipeline: " + pipe.describe());

    let split = train_test_split(X, y, 0.25, true, 4);
    let Xtr = split["X_train"];
    let Xte = split["X_test"];
    let ytr = split["y_train"];
    let yte = split["y_test"];

    // ---- 2. cross-validation and a search over nested parameters
    let cv = cross_validate(pipe, Xtr, ytr, 5, "r2", 1);
    println("");
    println("cross_validate (5-fold, r2)");
    println("  scores  = " + string(cv["test_score"]));
    println("  mean    = " + u.fmt_float(cv["mean"], 6) + "  std = " + u.fmt_float(cv["std"], 6));
    println("  fit ms  = " + string(cv["fit_time"]));

    let grid = map("model__alpha", list(0.01, 0.1, 1.0, 10.0, 100.0));
    let gs = GridSearchCV(pipe, grid, 5, "r2", true);
    gs.fit(Xtr, ytr);
    println("");
    println("GridSearchCV");
    println("  best params = " + string(gs.best_params_));
    println("  best score  = " + u.fmt_float(gs.best_score_, 6));
    println("  best model  = " + gs.best_estimator_.describe());
    println("  hold-out r2 = " + u.fmt_float(gs.best_estimator_.score(Xte, yte), 6));

    // The same sweep written by hand, with a Progress reporter. `Progress` is
    // the package's only output helper: it counts stages, optionally prints one
    // line per tick, and reports elapsed time at the end. Everything else in
    // the library is silent, so wrapping a long loop in it is how you keep a
    // batch job from looking hung.
    let alphas = list(0.01, 0.1, 1.0, 10.0, 100.0);
    let prog = Progress("alpha sweep", len(alphas), 1);
    let best_a = 0.0;
    let best_s = -1.0e18;
    let aj = 0;
    while aj < len(alphas) {
        let a = float(alphas[aj]);
        let cand = make_pipeline(list(StandardScaler(),
                                      PolynomialFeatures(2, false, false),
                                      Ridge(a, true)));
        cand.fit(Xtr, ytr);
        let as_ = cand.score(Xte, yte);
        if as_ > best_s {
            best_s = as_;
            best_a = a;
        }
        prog.tick("alpha = " + u.pad_left(u.fmt_float(a, 2), 6) + "  hold-out r2 = " + u.fmt_float(as_, 6));
        aj += 1;
    }
    prog.done();
    println("  hand-rolled best: alpha = " + u.fmt_float(best_a, 2) +
            "  r2 = " + u.fmt_float(best_s, 6) +
            "  (matches GridSearchCV: " + string(gs.best_params_["model__alpha"] == best_a) + ")");

    // ---- 3. nested CV: an estimate that the search itself cannot inflate
    let search = GridSearchCV(pipe, grid, 3, "r2", true);
    let ncv = nested_cross_validate(search, X, y, 4, 3, "r2");
    println("");
    println("nested_cross_validate");
    println("  outer mean = " + u.fmt_float(ncv["mean"], 6) + "  std = " + u.fmt_float(ncv["std"], 6));

    // learning curve: does more data help?
    let lc = learning_curve(pipe, Xtr, ytr, 5, null, "r2");
    println("");
    println("learning_curve");
    println("  train sizes = " + string(lc["train_sizes"]));
    println("  train score = " + string(lc["train_score_mean"]));
    println("  test score  = " + string(lc["test_score_mean"]));

    // ---- 4. explanations
    let best = gs.best_estimator_;
    println("");
    println("permutation importance (hold-out, 7 repeats)");
    let pi = ex.permutation_importance(best, Xte, yte, "r2", 7, 3);
    let k = 0;
    while k < len(pi["ranked"]) {
        let row = pi["ranked"][k];
        println("  " + u.pad_right(row["feature"], 6) + " mean = " +
                u.pad_left(u.fmt_float(row["importance"], 6), 12) +
                "  std = " + u.fmt_float(row["std"], 6));
        k += 1;
    }

    let probe = u.take_rows(Xte, list(0));
    let sx = ex.shap_explanation(best, probe, Xtr, 10, 3);
    println("");
    println("SHAP for hold-out row 0 (exact = " + string(sx["exact"]) + ")");
    println("  base value = " + u.fmt_float(sx["base_value"], 6) +
            "   prediction = " + u.fmt_float(sx["prediction"], 6));
    k = 0;
    while k < len(sx["ranked"]) {
        let row = sx["ranked"][k];
        println("  " + u.pad_right(row["feature"], 6) + " contribution = " +
                u.fmt_float(row["contribution"], 6));
        k += 1;
    }

    let pd = ex.partial_dependence(best, Xte, 0, 11, false);
    println("");
    println("partial dependence on x0 (the quadratic feature)");
    let g = 0;
    while g < len(pd["grid"]) {
        println("  x0=" + u.pad_left(u.fmt_float(pd["grid"][g], 3), 9) +
                "  E[y] = " + u.fmt_float(pd["average"][g], 4));
        g += 1;
    }

    // ---- 5. persistence
    println("");
    let info = pers.save_model(best, "example_workflow.model",
                               map("purpose", "example 04", "r2", gs.best_score_));
    println("saved " + string(info["bytes"]) + " bytes -> " + info["path"]);
    let compat = pers.check_compatibility("example_workflow.model");
    println("compatibility: ok=" + string(compat["ok"]) + " (" + compat["reason"] + ")");
    let restored = pers.load_model("example_workflow.model");
    println("reloaded: " + restored.describe());
    println("metadata: " + string(restored.get_metadata()));
    println("predictions identical: " +
            string(restored.predict(Xte).data[0] == best.predict(Xte).data[0]));

    // ---- 6. anomaly screening of the hold-out data
    let iso = IsolationForest(100, 128, 0.05, 6);
    iso.fit(Xtr);
    let flags = iso.predict(Xte);
    let flagged = 0;
    let j = 0;
    while j < len(flags.data) {
        if flags.data[j] < 0.0 {
            flagged += 1;
        }
        j += 1;
    }
    println("");
    println("anomaly screening: " + string(flagged) + "/" + string(len(flags.data)) +
            " hold-out rows flagged (contamination 0.05)");
}
