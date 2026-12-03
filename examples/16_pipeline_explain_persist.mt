// examples/16_pipeline_explain_persist.mt — composition, explanation and
// persistence: the three modules that wrap a model rather than build one.
//
//   spid3r run examples/16_pipeline_explain_persist.mt
//
//   pipeline   Pipeline, FeatureUnion, ColumnTransformer, LambdaTransformer,
//              CachedTransformer
//   explain    permutation importance, impurity importance, SHAP, LIME,
//              partial dependence (1-D and 2-D), ICE curves, decision boundary
//   persist    save / load, export / import, metadata, compatibility check,
//              round-trip verification
//
// The unifying idea: everything downstream of `fit` has to be able to treat a
// composite object exactly like a plain estimator, and everything upstream of a
// saved file has to survive a trip through text.

import "landlord/lib" as ll;
import "src/utils" as u;
import { RandomState } from "src/utils";
import "src/preprocessing" as pp;
import { StandardScaler, MinMaxScaler, PolynomialFeatures, SimpleImputer } from "src/preprocessing";
import "src/core" as core;
import { BaseEstimator, BaseRegressor, BaseClassifier, BaseClusterer,
         BaseTransformer, BaseOutlierDetector } from "src/core";
import "src/pipeline" as pl;
import {
    Pipeline, FeatureUnion, ColumnTransformer, LambdaTransformer, CachedTransformer,
    make_pipeline, make_union, make_column_transformer
} from "src/pipeline";
import { Ridge, RandomForestRegressor } from "src/regression";
import { LogisticRegression, RandomForestClassifier } from "src/classification";
import { KMeans } from "src/cluster";
import { IsolationForest } from "src/anomaly";
import "src/explain" as ex;
import "src/feature" as feat;
import "src/persistence" as pers;
import "src/model_selection" as ms;
import { train_test_split } from "src/model_selection";
import "src/metrics" as met;

fn main() {
    println("SPID3R ML " + u.ML_VERSION + " — pipelines, explanations, persistence");
    println("");

    // -----------------------------------------------------------------------
    // data: 6 columns, a quadratic effect in x0, linear in x1, and 4 columns
    // that are noisy copies of the first two — the sort of thing a real table
    // looks like
    // -----------------------------------------------------------------------
    let rng = RandomState(1616);
    let rows = list();
    let ys = list();
    let i = 0;
    while i < 240 {
        let a = rng.normal();
        let b = rng.normal();
        rows.push(list(a, b,
                       a + rng.normal() * 0.3,
                       b + rng.normal() * 0.3,
                       rng.normal(),
                       rng.normal()));
        ys.push(1.8 * a * a - 1.2 * b + 0.6 * a + rng.normal() * 0.2);
        i += 1;
    }
    let X = u.from_rows(rows, 6);
    let y = u.from_list(ys);
    let names = list("x0", "x1", "x2", "x3", "x4", "x5");
    let split = train_test_split(X, y, 0.25, true, 7);
    let Xtr = split["X_train"];
    let Xte = split["X_test"];
    let ytr = split["y_train"];
    let yte = split["y_test"];
    println("data: " + string(X.shape) + "   y = 1.8*x0^2 - 1.2*x1 + 0.6*x0");
    println("");

    // -----------------------------------------------------------------------
    // 0. the estimator hierarchy everything else is built on
    // -----------------------------------------------------------------------
    // Six classes, one contract. `BaseEstimator` guarantees `fit`, `predict`,
    // `get_params`, `clone`, `describe` and `kind`; the five specialisations
    // add the fields their family can promise. Because these are real types,
    // a function annotated with one of them accepts any estimator in that
    // family — which is how Pipeline, the searches and the explain functions
    // stay generic.
    println("0. the estimator hierarchy");
    let r0 = Ridge(1.0, true);
    r0.fit(X, y);
    let yc = list();
    let i0 = 0;
    while i0 < 240 {
        if float(ys[i0]) > 0.0 {
            yc.push(1.0);
        } else {
            yc.push(0.0);
        }
        i0 += 1;
    }
    let c0 = LogisticRegression(1.0);
    c0.fit(X, u.from_list(yc));
    let k0 = KMeans(3, 100, 1.0e-4, 5, "k-means++", 3);
    k0.fit(X);
    let t0 = StandardScaler();
    t0.fit(X);
    let d0 = IsolationForest(20, 64, 0.05, 3);
    d0.fit(X);

    println("   " + u.pad_right("BaseRegressor", 22) + reg_info(r0));
    println("   " + u.pad_right("BaseClassifier", 22) + clf_info(c0));
    println("   " + u.pad_right("BaseClusterer", 22) + clu_info(k0));
    println("   " + u.pad_right("BaseTransformer", 22) + tr_info(t0));
    println("   " + u.pad_right("BaseOutlierDetector", 22) + od_info(d0));
    println("   every one of them is also a BaseEstimator: " +
            base_common(r0) + " / " + base_common(c0) + " / " + base_common(d0));
    println("");

    // -----------------------------------------------------------------------
    // 1. the five pipeline objects
    // -----------------------------------------------------------------------
    println("1. composition");

    // Pipeline: named steps, a transformer chain and a final estimator
    let steps = list();
    steps.push(map("name", "scale", "est", StandardScaler()));
    steps.push(map("name", "poly", "est", PolynomialFeatures(2, false, false)));
    steps.push(map("name", "model", "est", Ridge(1.0, true)));
    let pipe = Pipeline(steps);
    pipe.fit(Xtr, ytr);
    println("   Pipeline            " + pipe.describe());
    println("   Pipeline            hold-out R2 = " +
            u.fmt_float(pipe.score(Xte, yte), 4) +
            "  (the quadratic term is reachable through 'poly')");

    // make_pipeline: same thing without naming the steps
    let auto = make_pipeline(list(StandardScaler(), PolynomialFeatures(2, false, false), Ridge(1.0, true)));
    auto.fit(Xtr, ytr);
    println("   make_pipeline       " + auto.describe());

    // FeatureUnion: run several transformers on the same input and concatenate
    let union_specs = list();
    union_specs.push(map("name", "keep", "est", LambdaTransformer(fn(A) { return A; }, null, "identity")));
    union_specs.push(map("name", "sq", "est", LambdaTransformer(fn(A) { return square_cols(A, 2); }, null, "square02")));
    let union = FeatureUnion(union_specs, null);
    let Xu = union.fit_transform(Xtr);
    println("   FeatureUnion        6 columns -> " + string(Xu.shape[1]) +
            " (original + squares of x0, x1)");

    // ColumnTransformer: different transformers for different columns
    let cspecs = list();
    cspecs.push(list("scale", StandardScaler(), list(0, 1)));
    // each transformer inside a ColumnTransformer sees only its own columns,
    // so "keep x2" is the identity here, not a column selection
    cspecs.push(list("keep", LambdaTransformer(fn(A) { return A; }, null, "x2"), list(2)));
    let ct = make_column_transformer(cspecs, "drop");
    let Xc = ct.fit_transform(Xtr);
    println("   ColumnTransformer   6 columns -> " + string(Xc.shape[1]) +
            " (x0,x1 scaled; x2 kept; x3-x5 dropped by remainder)");

    // LambdaTransformer: any function as a pipeline step
    let lt = LambdaTransformer(fn(A) { return u.take_cols(A, list(0, 1)); }, null, "first_two");
    println("   LambdaTransformer   " + string(lt.fit_transform(Xtr).shape) + "  " + lt.describe());

    // CachedTransformer: memoise an expensive step
    let store = map();
    let cached = CachedTransformer(PolynomialFeatures(2, false, false), store);
    let first = cached.fit_transform(Xtr);
    let second = cached.transform(Xtr);
    println("   CachedTransformer   " + string(first.shape) + " then " +
            string(second.shape) + "  hits=" + string(cached.hits_) +
            "  misses=" + string(cached.misses_));
    println("   the second call returns the stored matrix instead of recomputing" +
            " the 27-column expansion.");
    println("");

    // -----------------------------------------------------------------------
    // 2. explanations
    // -----------------------------------------------------------------------
    // A forest on the same data: impurity importance needs a tree, and the
    // other methods work on any estimator.
    let forest = RandomForestRegressor(60, 8, 2, 1, null, true, "squared_error", false, 3);
    forest.fit(Xtr, ytr);
    println("2. global explanations (forest, " + string(60) + " trees)");

    let imp = ex.feature_importance(forest, names);
    println("   feature_importance (impurity decrease)");
    let k = 0;
    while k < len(imp) {
        println("     " + u.pad_right(string(imp[k]["feature"]), 6) +
                u.fmt_float(float(imp[k]["importance"]), 4));
        k += 1;
    }

    // permutation importance measures the *drop in score* when a column is
    // shuffled, which is what you actually care about and works for any model
    let perm = ex.permutation_importance(forest, Xte, yte, "r2", 7, 3);
    println("   permutation_importance (hold-out, 7 repeats)");
    k = 0;
    while k < len(perm["ranked"]) {
        let row = perm["ranked"][k];
        println("     " + u.pad_right(string(row["feature"]), 6) +
                u.fmt_float(float(row["importance"]), 4) +
                "  +/- " + u.fmt_float(float(row["std"]), 4));
        k += 1;
    }
    println("   the two rankings disagree about columns 2 and 3: impurity" +
            " importance rewards columns that make splits (and they are noisy" +
            " copies of x0 and x1, so they do), while permutation importance" +
            " measures what the model would lose without them. The second is" +
            " the one to quote.");

    // estimator_importance is the generic hook: it asks the estimator for
    // whatever importance it natively exposes
    // estimator_importance lives in ml/feature: it is the generic hook that
    // asks any estimator for whatever importance it natively exposes
    let ei = feat.estimator_importance(forest, 6);
    println("   estimator_importance  " + string(len(ei)) + " values, first = " +
            u.fmt_float(float(ei[0]), 4));
    println("");

    // local explanations for one row
    let probe = u.take_rows(Xte, list(0));
    println("3. local explanations for hold-out row 0 (true y = " +
            u.fmt_float(yte.data[0], 3) + ", predicted " +
            u.fmt_float(forest.predict(probe).data[0], 3) + ")");

    // SHAP: exact Shapley values for a small feature set
    let sx = ex.shap_explanation(forest, probe, Xtr, 6, 3);
    println("   shap_explanation  exact = " + string(sx["exact"]) +
            "   base = " + u.fmt_float(sx["base_value"], 3) +
            "   prediction = " + u.fmt_float(sx["prediction"], 3));
    k = 0;
    while k < len(sx["ranked"]) {
        let row = sx["ranked"][k];
        println("     " + u.pad_right(string(row["feature"]), 6) +
                u.fmt_float(float(row["contribution"]), 4));
        k += 1;
    }
    println("   contributions + base value = the prediction, by construction.");

    // shap_values is the batch form
    let sv = ex.shap_values(forest, u.take_rows(Xte, list(0, 1, 2)), Xtr, 6, 60, 3);
    println("   shap_values       " + string(len(sv["values"])) + " x " +
            string(len(sv["values"][0])) + " (rows x features), one matrix per call");

    // LIME: a local linear surrogate fitted on perturbed samples
    let lime = ex.lime_explain(forest, probe, Xtr, 200, 0.75, 1.0, 3);
    println("   lime_explain      local linear fit, intercept " +
            u.fmt_float(float(lime["intercept"]), 4) + ", top feature " +
            string(lime["ranked"][0]["feature"]) + " at " +
            u.fmt_float(float(lime["ranked"][0]["contribution"]), 4));

    // feature_contribution is the cheap decomposition for linear models only:
    // it reads est.coef_ directly, and returns null for anything without one
    // (which is why the forest above cannot use it).
    let lin = Ridge(1.0, true);
    lin.fit(Xtr, ytr);
    let fc = ex.feature_contribution(lin, probe, names);
    println("   feature_contribution  " + string(len(fc)) + " entries on a Ridge," +
            " null on the forest");

    // explain_prediction is the dispatcher: it picks the cheapest method that
    // will work — linear decomposition first, then SHAP if the feature count
    // is small, then LIME. One entry point, three methods behind it.
    let auto_lin = ex.explain_prediction(lin, probe, null, 10, true, 3);
    println("   explain_prediction (Ridge)   method = " + string(auto_lin["method"]) +
            ", " + string(len(auto_lin["result"])) + " contributions");
    let auto_for = ex.explain_prediction(forest, probe, Xtr, 10, true, 3);
    println("   explain_prediction (forest)  method = " + string(auto_for["method"]) +
            ", " + string(len(auto_for["result"])) + " contributions");
    println("   the forest falls through to SHAP because feature_contribution" +
            " returned null; that fall-through is the whole point of the wrapper.");

    // model_values and default_names: the inputs the explainers share
    let mv = ex.model_values(forest, probe, -1);
    println("   model_values       " + string(len(mv)) + " predicted value(s) for the probe");
    println("   default_names(6)   " + string(ex.default_names(6)) +
            "   generated when the caller passes no feature names");

    // model_inspection: the one-call health check a report wants first
    let ins = ex.model_inspection(forest);
    println("   model_inspection   kind = " + string(ins["kind"]) +
            ", fitted = " + string(ins["fitted"]) +
            ", importances = " + string(ins["has_feature_importances"]) +
            ", keys = " + u.join_keys(ins));

    // compare_local_methods: run SHAP and LIME on the same row and line them up
    let cl = ex.compare_local_methods(forest, probe, Xtr, 3);
    println("   compare_local_methods  keys = " + u.join_keys(cl));
    println("");

    // partial dependence: the average prediction as one feature sweeps
    println("4. partial dependence on x0 (the quadratic feature)");
    let pd = ex.partial_dependence(forest, Xte, 0, 11, true);
    k = 0;
    while k < len(pd["grid"]) {
        println("   x0=" + u.pad_left(u.fmt_float(float(pd["grid"][k]), 2), 7) +
                "   E[y]=" + u.pad_left(u.fmt_float(float(pd["average"][k]), 3), 8));
        k += 1;
    }
    println("   the U shape is the quadratic term. Across the whole grid the" +
            " individual curves span " + u.fmt_float(float(pd["lower"]), 3) +
            " to " + u.fmt_float(float(pd["upper"]), 3) + ", so rows disagree a" +
            " lot about the level even where they agree about the shape.");

    let ice = ex.ice_curves(forest, Xte, 0, 11, 20);
    println("   ice_curves        " + string(ice.shape) + " (rows x grid)");

    // 2-D partial dependence: the interaction surface
    let pd2 = ex.partial_dependence_2d(forest, Xte, 0, 1, 7);
    println("   partial_dependence_2d(x0, x1) -> " +
            string(len(pd2["grid_x"])) + " x " + string(len(pd2["grid_y"])) +
            " surface");
    println("");

    // decision boundary needs a classifier on two features
    println("5. decision boundary of a 2-D classifier");
    let bx = list();
    let by = list();
    i = 0;
    while i < 200 {
        let a = rng.normal();
        let b = rng.normal();
        bx.push(list(a, b));
        // a curved boundary: the label depends on the radius
        if a * a + b * b > 1.4 {
            by.push(1.0);
        } else {
            by.push(0.0);
        }
        i += 1;
    }
    let Xb = u.from_rows(bx, 2);
    let yb = u.from_list(by);
    let clf = RandomForestClassifier(30, 6, 2, 1, null, true, "gini", null, 3);
    clf.fit(Xb, yb);
    let db = ex.decision_boundary_2d(clf, Xb, null, 30);
    println("   decision_boundary_2d -> " + string(len(db["grid_x"])) + " x " +
            string(len(db["grid_y"])) + " label grid (shape " +
            string(db["shape"]) + "), training accuracy " +
            u.fmt_float(met.accuracy_score(yb, clf.predict(Xb)), 4));
    println("");

    // -----------------------------------------------------------------------
    // 6. persistence
    // -----------------------------------------------------------------------
    println("6. persistence");
    let path = "example_pipeline.model";

    // save_model writes the versioned text format and returns what it wrote
    let info = pers.save_model(pipe, path, map("purpose", "example 16", "r2", pipe.score(Xte, yte)));
    println("   save_model        " + string(info["bytes"]) + " bytes -> " + info["path"]);

    // metadata is readable without loading the model
    let meta = pers.model_metadata(path);
    println("   model_metadata    " + string(meta));

    // inspect_model_file reports the header without parsing the body
    // inspect_model_file parses the payload as well as the header, so it can
    // report the estimator's parameters without you instantiating anything
    let insp = pers.inspect_model_file(path);
    println("   inspect_model_file kind = " + string(insp["kind"]) +
            "  fitted = " + string(insp["fitted"]) +
            "  state keys = " + string(len(insp["state_keys"])));

    // compatibility check against the running package version
    let compat = pers.check_compatibility(path);
    println("   check_compatibility ok=" + string(compat["ok"]) + " (" + compat["reason"] + ")");

    // load and prove the predictions are identical
    let restored = pers.load_model(path);
    let p1 = pipe.predict(Xte);
    let p2 = restored.predict(Xte);
    let same = true;
    i = 0;
    while i < len(p1.data) {
        if p1.data[i] != p2.data[i] {
            same = false;
        }
        i += 1;
    }
    println("   load_model        predictions identical: " + string(same));
    println("   load_model        " + restored.describe());

    // verify_roundtrip does all of the above in one call
    let rt = pers.verify_roundtrip(forest, Xte, "example_forest.model");
    println("   verify_roundtrip  identical = " + string(rt["identical"]) +
            "  max |difference| = " + u.fmt_float(float(rt["max_abs_diff"]), 12) +
            "  on " + string(rt["n"]) + " rows");

    // export_model / import_model are the same format without the convenience
    // of a metadata block
    // export_model writes the same format with no metadata block; the
    // estimator still has to be fitted, because an unfitted model has no state
    // worth saving
    let lin2 = Ridge(0.5, true);
    lin2.fit(Xtr, ytr);
    let exported = pers.export_model(lin2, "example_ridge.model", null);
    let imported = pers.import_model("example_ridge.model", null);
    println("   export_model      " + exported);
    println("   import_model      " + imported.describe());
    println("");
    println("   the format is text on purpose: no pickle, no code, no binary" +
            " blobs. A model file can be diffed, reviewed and stored in git," +
            " and loading one cannot execute anything.");
    println("");
    println("done");
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

// The five family-typed helpers below are the point of the section: each one
// takes the base type, not a concrete class, and still reaches the fields that
// type guarantees.
fn reg_info(m: BaseRegressor) -> string {
    return "coef_ (" + string(len(m.coef_)) + "), intercept_ = " +
           u.fmt_float(m.intercept_, 3);
}

fn clf_info(m: BaseClassifier) -> string {
    return "classes_ = " + string(m.classes_) + ", n_classes_ = " + string(m.n_classes_);
}

fn clu_info(m: BaseClusterer) -> string {
    return "labels_ (" + string(len(m.labels_)) + "), n_clusters_ = " + string(m.n_clusters_);
}

fn tr_info(m: BaseTransformer) -> string {
    return "n_features_in_ = " + string(m.n_features_in_);
}

fn od_info(m: BaseOutlierDetector) -> string {
    return "labels_ (" + string(len(m.labels_)) + "), decision_scores_ (" +
           string(len(m.decision_scores_)) + ")";
}

/// The one method every estimator has, whatever its family.
fn base_common(m: BaseEstimator) -> string {
    return m.kind();
}

/// Square columns `j` and `j+1` of a matrix, keeping the rest — a step that has
/// no class in the package, which is exactly what LambdaTransformer is for.
fn square_cols(A, j: int) {
    let nr = int(A.shape[0]);
    let nc = int(A.shape[1]);
    let rows = list();
    let i = 0;
    while i < nr {
        let row = u.row_list(A, i, nc);
        row[j] = float(row[j]) * float(row[j]);
        row[j + 1] = float(row[j + 1]) * float(row[j + 1]);
        rows.push(row);
        i += 1;
    }
    return u.from_rows(rows, nc);
}
