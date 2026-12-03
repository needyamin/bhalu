// examples/09_classification_zoo.mt — all 27 classifiers in
// `ml/classification`, on two datasets, because they do not all accept the
// same input.
//
//   spid3r run examples/09_classification_zoo.mt
//
//   group A  22 classifiers on real-valued features
//   group B   4 naive Bayes variants that require non-negative counts
//             (Multinomial, Bernoulli, Complement, Categorical)
//   group C   1 meta-estimator that needs a 2-D target (MultiOutputClassifier)
//
// Every model is scored on the same held-out third: accuracy, macro F1, and
// log-loss where the model exposes calibrated probabilities. Several do not —
// Perceptron, LinearSVC and friends are margin classifiers with no probability
// model — so that column is a dash rather than a silently wrong number.

import "landlord/lib" as ll;
import "src/utils" as u;
import { RandomState } from "src/utils";
import "src/preprocessing" as pp;
import { StandardScaler } from "src/preprocessing";
import "src/classification" as clf;
import {
    LogisticRegression, RidgeClassifier, Perceptron, SGDClassifier,
    PassiveAggressiveClassifier,
    DecisionTreeClassifier, RandomForestClassifier, ExtraTreesClassifier,
    GradientBoostingClassifier, AdaBoostClassifier, HistGradientBoostingClassifier,
    KNeighborsClassifier, SVC, LinearSVC, KernelSVM,
    GaussianNB, MultinomialNB, BernoulliNB, ComplementNB, CategoricalNB,
    LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis,
    GaussianProcessClassifier, MultiOutputClassifier, OneVsRestClassifier,
    CalibratedClassifierCV, MLPClassifier
} from "src/classification";
import "src/model_selection" as ms;
import { train_test_split, stratified_split } from "src/model_selection";
import "src/metrics" as met;

fn main() {
    println("SPID3R ML " + u.ML_VERSION + " — classification zoo");
    println("");

    // -----------------------------------------------------------------------
    // data: three overlapping Gaussian blobs — overlapping on purpose, so a
    // perfect score is impossible and the differences between models are real
    // -----------------------------------------------------------------------
    let rng = RandomState(2024);
    let rows = list();
    let ys = list();
    let c = 0;
    while c < 3 {
        let ang = 6.283185307179586 * float(c) / 3.0;
        let i = 0;
        while i < 60 {
            rows.push(list(2.2 * cos(ang) + rng.normal() * 1.0,
                           2.2 * sin(ang) + rng.normal() * 1.0,
                           rng.normal() * 0.8));
            ys.push(float(c));
            i += 1;
        }
        c += 1;
    }
    let X = u.from_rows(rows, 3);
    let y = u.from_list(ys);
    let split = stratified_split(X, y, 0.33, 11);
    let Xtr = split["X_train"];
    let Xte = split["X_test"];
    let ytr = split["y_train"];
    let yte = split["y_test"];
    println("train " + string(Xtr.shape) + "   test " + string(Xte.shape) + "   3 classes");
    println("");

    // -----------------------------------------------------------------------
    // group A: real-valued features
    // -----------------------------------------------------------------------
    println("A. real-valued features (held-out)");
    println("   " + u.pad_right("model", 30) + u.pad_left("accuracy", 10) +
            u.pad_left("f1_macro", 10) + u.pad_left("log_loss", 10) + "   note");

    let models = list();
    let notes = list();

    add(models, notes, LogisticRegression(1.0, "l2", true, 300, 1.0e-6, null, "auto"), "linear, softmax");
    add(models, notes, RidgeClassifier(1.0, true, null), "least squares + sign");
    add(models, notes, Perceptron(1.0e-4, 500, 1.0e-3, true, 7, true, null), "first mistake wins");
    add(models, notes, SGDClassifier("log_loss", "l2", 1.0e-4, 0.01, "invscaling", 0.25, 500, 1.0e-3, true, 7, true, null), "online gradient");
    add(models, notes, PassiveAggressiveClassifier(1.0, 500, 1.0e-3, true, 7, true, "hinge", false), "margin repair");
    add(models, notes, DecisionTreeClassifier(6, 2, 1, null, "gini", "best", null, 7), "axis-aligned cuts");
    add(models, notes, RandomForestClassifier(60, null, 2, 1, "sqrt", true, "gini", null, 7), "bagged trees");
    add(models, notes, ExtraTreesClassifier(60, null, 2, 1, "sqrt", false, null, 7), "random split points");
    add(models, notes, GradientBoostingClassifier(60, 0.1, 3, 2, 1, 1.0, null, 7), "boosted trees");
    add(models, notes, AdaBoostClassifier(40, 1.0, 2, "SAMME", 7), "reweighted stumps");
    add(models, notes, HistGradientBoostingClassifier(60, 0.1, null, 10, 0.0, 64, false, 0.1, 10, 7), "binned histograms");
    add(models, notes, KNeighborsClassifier(7, "distance", "euclidean", 2.0), "local vote");
    add(models, notes, SVC(10.0, "rbf", 3, "scale", 0.0, 1.0e-3, 500, true, null, 7), "kernel margin, gamma-sensitive");
    add(models, notes, LinearSVC(1.0, "hinge", "l2", 1000, 1.0e-4, true, null, 7), "linear margin");
    add(models, notes, KernelSVM(10.0, "rbf", 3, "scale", 0.0, 1.0e-3, 500, null, 7), "same solver, no probabilities");
    add(models, notes, GaussianNB(1.0e-9, null), "one Gaussian per class");
    add(models, notes, LinearDiscriminantAnalysis(null, null), "shared covariance");
    add(models, notes, QuadraticDiscriminantAnalysis(0.1, null), "per-class covariance");
    add(models, notes, GaussianProcessClassifier("rbf", 1.0, 1.0e-6, true, 50, 7), "posterior over functions");
    add(models, notes, OneVsRestClassifier(LogisticRegression(1.0, "l2", true, 300, 1.0e-6, null, "auto")), "3 binary problems");
    // calibration wraps a model that already has predict_proba and maps its
    // over-confident scores onto observed frequencies — a tree is the textbook
    // case, since it emits 0 and 1 and nothing in between
    add(models, notes, CalibratedClassifierCV(DecisionTreeClassifier(6, 2, 1, null, "gini", "best", null, 7), "sigmoid", 3, 7), "tree probabilities, recalibrated");
    add(models, notes, MLPClassifier(list(24, 12), "relu", "adam", 0.01, 150, 32, 1.0e-4, 10, 7), "one hidden stack");

    let r = 0;
    while r < len(models) {
        let m = models[r];
        m.fit(Xtr, ytr);
        let pred = m.predict(Xte);
        println("   " + u.pad_right(m.kind(), 30) +
                u.pad_left(u.fmt_float(met.accuracy_score(yte, pred), 4), 10) +
                u.pad_left(u.fmt_float(met.f1_score(yte, pred, "macro"), 4), 10) +
                u.pad_left(logloss_or_dash(m, Xte, yte), 10) +
                "   " + notes[r]);
        r += 1;
    }
    println("");

    // -----------------------------------------------------------------------
    // group B: non-negative counts
    // -----------------------------------------------------------------------
    // MultinomialNB models word counts, ComplementNB the complement of the
    // class distribution, CategoricalNB a categorical distribution per feature,
    // and BernoulliNB only presence/absence. All four reject negative inputs,
    // so they get their own dataset rather than a transformed one.
    println("B. non-negative counts (held-out)");
    // each class has one dominant feature: rates (6,1,1), (1,6,1), (1,1,6).
    // Counts are drawn around those rates, so the classes are separable in
    // count space but not by a straight line in the raw features.
    let rates = list(list(6.0, 1.0, 1.0), list(1.0, 6.0, 1.0), list(1.0, 1.0, 6.0));
    let count_rows = list();
    let count_y = list();
    c = 0;
    while c < 3 {
        let rate = rates[c];
        let i = 0;
        while i < 60 {
            count_rows.push(list(round_pos(rate[0] + rng.normal() * 1.2),
                                 round_pos(rate[1] + rng.normal() * 1.2),
                                 round_pos(rate[2] + rng.normal() * 1.2)));
            count_y.push(float(c));
            i += 1;
        }
        c += 1;
    }
    let Xc = u.from_rows(count_rows, 3);
    let yc = u.from_list(count_y);
    let csplit = stratified_split(Xc, yc, 0.33, 11);

    println("   " + u.pad_right("model", 30) + u.pad_left("accuracy", 10) +
            u.pad_left("f1_macro", 10) + u.pad_left("log_loss", 10) + "   note");
    let nb = list();
    let nbnotes = list();
    add(nb, nbnotes, MultinomialNB(1.0, true, null), "multinomial likelihood");
    // binarize at 3 so "present" means "count above 3", not "above zero" —
    // with binarize=0 every count is present and the model has no signal
    add(nb, nbnotes, BernoulliNB(1.0, 3.0, true), "presence / absence");
    add(nb, nbnotes, ComplementNB(1.0, false, true), "imbalance-robust");
    add(nb, nbnotes, CategoricalNB(1.0, true, null), "categorical per feature");

    let b = 0;
    while b < len(nb) {
        let m = nb[b];
        m.fit(csplit["X_train"], csplit["y_train"]);
        let pred = m.predict(csplit["X_test"]);
        println("   " + u.pad_right(m.kind(), 30) +
                u.pad_left(u.fmt_float(met.accuracy_score(csplit["y_test"], pred), 4), 10) +
                u.pad_left(u.fmt_float(met.f1_score(csplit["y_test"], pred, "macro"), 4), 10) +
                u.pad_left(logloss_or_dash(m, csplit["X_test"], csplit["y_test"]), 10) +
                "   " + nbnotes[b]);
        b += 1;
    }
    println("");

    // -----------------------------------------------------------------------
    // group C: one classifier per output column
    // -----------------------------------------------------------------------
    println("C. two labels at once: MultiOutputClassifier(DecisionTree)");
    let multi_y = list();
    let i = 0;
    while i < 180 {
        let lab_a = float(int(rows[i][0] + 6.0) % 2);
        let lab_b = float(int(rows[i][1] + 6.0) % 2);
        multi_y.push(list(lab_a, lab_b));
        i += 1;
    }
    let Y2 = u.from_rows(multi_y, 2);
    let idx = u.split_indices(180, 0.33, true, u.random_state(11));
    let mo = MultiOutputClassifier(DecisionTreeClassifier(5, 2, 1, null, "gini", "best", null, 7));
    mo.fit(u.take_rows(X, idx["train"]), u.take_rows(Y2, idx["train"]));
    let pred2 = mo.predict(u.take_rows(X, idx["test"]));
    let Yte = u.take_rows(Y2, idx["test"]);
    println("   estimators = " + string(len(mo.estimators_)) +
            "   prediction shape = " + string(pred2.shape));
    let o = 0;
    while o < int(pred2.shape[1]) {
        println("   output " + string(o) + " accuracy = " +
                u.fmt_float(column_accuracy(Yte, pred2, o), 4));
        o += 1;
    }
    println("   (each output column is fitted independently — no label" +
            " correlation is modelled.)");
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

/// Log-loss, or "-" when the model has no probability model at all. A margin
/// classifier asked for `predict_proba` throws; that is the honest answer, and
/// it is better than substituting a fake probability.
fn logloss_or_dash(m, X, y) -> string {
    try {
        let P = m.predict_proba(X);
        return u.fmt_float(met.log_loss(y, P), 4);
    } catch (e) {
        return "-";
    }
}

fn round_pos(v: float) -> float {
    let r = round(v);
    if r < 1.0 {
        return 1.0;
    }
    return r;
}

fn column_accuracy(Y, P, j: int) -> float {
    let nr = int(Y.shape[0]);
    let nc = int(Y.shape[1]);
    let ok = 0;
    let i = 0;
    while i < nr {
        if float(Y.data[i * nc + j]) == float(P.data[i * nc + j]) {
            ok += 1;
        }
        i += 1;
    }
    return u.safe_div(float(ok), float(nr));
}
