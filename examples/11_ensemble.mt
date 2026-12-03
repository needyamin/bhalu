// examples/11_ensemble.mt — the ten combiners in `ml/ensemble`.
//
//   spid3r run examples/11_ensemble.mt
//
// These are *meta*-estimators: they take any estimator that follows the
// protocol (fit / predict / predict_proba / clone) and combine several of them.
// They are not the tree ensembles — RandomForest, ExtraTrees, AdaBoost,
// GradientBoosting and HistGradientBoosting live next to the trees they are
// built from, in regression.mt and classification.mt.
//
//   classification  Bagging, Voting(hard), Voting(soft + weights), Stacking,
//                   Stacking(passthrough), Blending, RandomSubspace
//   regression      Bagging, Voting, Stacking, Blending, RandomSubspace
//
// Each is compared against the same single decision tree, so the number in the
// table is the ensemble's actual contribution and not a dataset effect.

import "landlord/lib" as ll;
import "src/utils" as u;
import { RandomState } from "src/utils";
import "src/ensemble" as ens;
import {
    BaggingClassifier, BaggingRegressor, VotingClassifier, VotingRegressor,
    StackingClassifier, StackingRegressor, BlendingClassifier, BlendingRegressor,
    RandomSubspaceClassifier, RandomSubspaceRegressor
} from "src/ensemble";
import { LogisticRegression, DecisionTreeClassifier, KNeighborsClassifier } from "src/classification";
import { Ridge, DecisionTreeRegressor, KNeighborsRegressor } from "src/regression";
import "src/model_selection" as ms;
import { train_test_split, stratified_split } from "src/model_selection";
import "src/metrics" as met;

fn main() {
    println("SPID3R ML " + u.ML_VERSION + " — ensembles");
    println("");

    // -----------------------------------------------------------------------
    // classification data: 3 blobs, 180 rows
    // -----------------------------------------------------------------------
    let rng = RandomState(31);
    let rows = list();
    let yv = list();
    let centres = list(list(0.0, 0.0), list(2.3, 0.0), list(1.15, 2.3));
    let c = 0;
    while c < 3 {
        let i = 0;
        while i < 60 {
            // sigma 1.0 against a 2.3 separation: the blobs overlap heavily,
            // so no single member is perfect and the combination has room to
            // help. The third column is pure noise, which is what makes the
            // feature-subspace ensemble interesting.
            rows.push(list(centres[c][0] + rng.normal() * 1.0,
                           centres[c][1] + rng.normal() * 1.0,
                           rng.normal() * 0.8));
            yv.push(float(c));
            i += 1;
        }
        c += 1;
    }
    let X = u.from_rows(rows, 3);
    let y = u.from_list(yv);
    let sp = stratified_split(X, y, 0.3, 5);
    let Xtr = sp["X_train"];
    let Xte = sp["X_test"];
    let ytr = sp["y_train"];
    let yte = sp["y_test"];
    println("classification: train " + string(Xtr.shape) + "  test " + string(Xte.shape) +
            "  3 classes");
    println("");

    // three deliberately different base learners: a linear model, an
    // axis-aligned tree and a local voter. Ensembles work when the members
    // make *different* mistakes.
    let bases = list();
    bases.push(list("lr", LogisticRegression(1.0, "l2", true, 300, 1.0e-6, null, "auto")));
    bases.push(list("tree", DecisionTreeClassifier(8, 2, 1, null, "gini", "best", null, 3)));
    bases.push(list("knn", KNeighborsClassifier(5, "uniform", "euclidean", 2.0)));

    println("1. classification ensembles (held-out accuracy / macro F1)");
    println("   " + u.pad_right("model", 34) + u.pad_left("accuracy", 10) +
            u.pad_left("f1_macro", 10) + "   note");

    let clfs = list();
    let cnotes = list();
    add(clfs, cnotes, DecisionTreeClassifier(8, 2, 1, null, "gini", "best", null, 3),
        "baseline: one tree, no ensemble");
    add(clfs, cnotes, BaggingClassifier(DecisionTreeClassifier(8, 2, 1, null, "gini", "best", null, null), 15, 1.0, 1.0, true, false, 3),
        "15 trees on bootstrap samples");
    add(clfs, cnotes, VotingClassifier(bases, "hard", null),
        "majority vote of the 3 bases");
    add(clfs, cnotes, VotingClassifier(bases, "soft", list(1.0, 2.0, 1.0)),
        "average of probabilities, tree up-weighted");
    add(clfs, cnotes, StackingClassifier(bases, null, 3, false, 3),
        "out-of-fold predictions -> meta-learner");
    add(clfs, cnotes, StackingClassifier(bases, null, 3, true, 3),
        "same, with the raw features passed through");
    add(clfs, cnotes, BlendingClassifier(bases, null, 0.3, 3),
        "single hold-out instead of folds");
    add(clfs, cnotes, RandomSubspaceClassifier(DecisionTreeClassifier(8, 2, 1, "sqrt", "gini", "best", null, null), 15, 0.6, 3),
        "trees on random feature subsets");

    let r = 0;
    while r < len(clfs) {
        let m = clfs[r];
        m.fit(Xtr, ytr);
        let pred = m.predict(Xte);
        println("   " + u.pad_right(m.kind(), 34) +
                u.pad_left(u.fmt_float(met.accuracy_score(yte, pred), 4), 10) +
                u.pad_left(u.fmt_float(met.f1_score(yte, pred, "macro"), 4), 10) +
                "   " + cnotes[r]);
        r += 1;
    }
    println("");

    // -----------------------------------------------------------------------
    // regression data: the same shape, continuous target
    // -----------------------------------------------------------------------
    let rrows = list();
    let rys = list();
    let i2 = 0;
    while i2 < 180 {
        let a = rng.normal();
        let b = rng.normal();
        let cc = rng.normal();
        rrows.push(list(a, b, cc));
        rys.push(3.0 * a - 2.0 * b + 0.8 * cc + 1.2 * a * cc + rng.normal() * 0.4);
        i2 += 1;
    }
    let Xr = u.from_rows(rrows, 3);
    let yr = u.from_list(rys);
    let rsp = train_test_split(Xr, yr, 0.3, true, 5);
    println("regression: train " + string(rsp["X_train"].shape) +
            "  test " + string(rsp["X_test"].shape) +
            "  y has an a*c interaction");
    println("");

    let rbases = list();
    rbases.push(list("ridge", Ridge(1.0, true)));
    rbases.push(list("tree", DecisionTreeRegressor(8, 2, 1, null, "squared_error", "best", null)));
    rbases.push(list("knn", KNeighborsRegressor(5, "uniform", "euclidean", 2.0)));

    println("2. regression ensembles (held-out R2 / RMSE)");
    println("   " + u.pad_right("model", 34) + u.pad_left("R2", 10) +
            u.pad_left("RMSE", 10) + "   note");

    let regs = list();
    let rnotes = list();
    add(regs, rnotes, DecisionTreeRegressor(8, 2, 1, null, "squared_error", "best", null),
        "baseline: one tree");
    add(regs, rnotes, BaggingRegressor(DecisionTreeRegressor(8, 2, 1, null, "squared_error", "best", null), 15, 1.0, 1.0, true, false, 3),
        "15 trees, averaged");
    add(regs, rnotes, VotingRegressor(rbases, null),
        "plain average of the 3 bases");
    add(regs, rnotes, VotingRegressor(rbases, list(1.0, 2.0, 1.0)),
        "weighted average");
    add(regs, rnotes, StackingRegressor(rbases, null, 3, false, 3),
        "out-of-fold -> meta-learner");
    add(regs, rnotes, BlendingRegressor(rbases, null, 0.3, 3),
        "hold-out blending");
    add(regs, rnotes, RandomSubspaceRegressor(DecisionTreeRegressor(8, 2, 1, "sqrt", "squared_error", "best", null), 15, 0.7, 3),
        "feature-subspace trees");

    r = 0;
    while r < len(regs) {
        let m = regs[r];
        m.fit(rsp["X_train"], rsp["y_train"]);
        let pred = m.predict(rsp["X_test"]);
        println("   " + u.pad_right(m.kind(), 34) +
                u.pad_left(u.fmt_float(met.r2_score(rsp["y_test"], pred), 4), 10) +
                u.pad_left(u.fmt_float(met.root_mean_squared_error(rsp["y_test"], pred), 4), 10) +
                "   " + rnotes[r]);
        r += 1;
    }
    println("");

    // -----------------------------------------------------------------------
    // what the fitted object actually contains
    // -----------------------------------------------------------------------
    println("3. inspecting a fitted ensemble");
    let vc = VotingClassifier(bases, "soft", list(1.0, 2.0, 1.0));
    vc.fit(Xtr, ytr);
    println("   VotingClassifier   estimator_names_ = " + string(vc.estimator_names_));
    println("   VotingClassifier   estimators_ = " + string(len(vc.estimators_)) +
            " fitted clones (the prototypes are untouched, which is why an" +
            " ensemble can be refitted)");

    let st = StackingClassifier(bases, null, 3, false, 3);
    st.fit(Xtr, ytr);
    if st.final_estimator_ == null {
        println("   StackingClassifier final_estimator_ = null (a default" +
                " learner is fitted internally)");
    } else {
        println("   StackingClassifier final_estimator_ = " +
                st.final_estimator_.kind());
    }

    // the same three bases, disagreeing: the ensemble's whole premise
    println("");
    println("4. do the members actually disagree?");
    let k = 0;
    while k < len(bases) {
        let pair = bases[k];
        let m = pair[1];
        m.fit(Xtr, ytr);
        println("   " + u.pad_right(string(pair[0]), 8) +
                " accuracy = " + u.fmt_float(m.score(Xte, yte), 4));
        k += 1;
    }
    println("   soft voting only helps when the errors are not perfectly" +
            " correlated — if all three fail on the same rows, averaging cannot" +
            " recover the label.");
    println("");
    println("done");
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn add(models: list, notes: list, m, note: string) {
    models.push(m);
    notes.push(note);
    return null;
}
