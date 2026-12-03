// examples/08_regression_zoo.mt — all 30 regressors in `ml/regression`,
// fitted on one dataset so the differences are the models, not the data.
//
//   spid3r run examples/08_regression_zoo.mt
//
// Three groups, because not every regressor accepts the same target:
//
//   26  continuous target   linear / penalised / robust / tree / kernel / MLP
//    3  positive target     Poisson, Gamma, Tweedie  (log-link GLMs)
//    1  single feature      IsotonicRegression (needs X with exactly one column)
//
// plus MultiOutputRegressor, which is shown separately because it needs a 2-D
// target.
//
// The generating process is deliberately *linear*: y = 4*x0 - 2*x1 + 0.5*x2 +
// noise, with x3 pure noise. Every model in the table can represent that
// function, so what separates them is variance and regularisation, not
// misspecification. (A target with a strong interaction term is a much harsher
// test, and it is the one where evidence-maximising fits like BayesianRidge
// start to oscillate — see documentation/limitations.md.)

import "landlord/lib" as ll;
import "src/utils" as u;
import { RandomState } from "src/utils";
import "src/regression" as reg;
import {
    LinearRegression, PolynomialRegression, Ridge, Lasso, ElasticNet,
    BayesianRidge, SGDRegressor, HuberRegressor, RANSACRegressor,
    TheilSenRegressor, QuantileRegressor,
    DecisionTreeRegressor, RandomForestRegressor, ExtraTreesRegressor,
    GradientBoostingRegressor, AdaBoostRegressor, HistGradientBoostingRegressor,
    KNeighborsRegressor, SVR, GaussianProcessRegressor,
    RidgeCV, LassoCV, ElasticNetCV, IsotonicRegression,
    PoissonRegressor, GammaRegressor, TweedieRegressor,
    StepwiseRegressor, MLPRegressor, MultiOutputRegressor
} from "src/regression";
import "src/model_selection" as ms;
import { train_test_split } from "src/model_selection";
import "src/metrics" as met;

fn main() {
    println("SPID3R ML " + u.ML_VERSION + " — regression zoo");
    println("");

    // -----------------------------------------------------------------------
    // data: 150 rows, 4 features, three real effects and one pure-noise
    // feature. Held-out 30% throughout.
    // -----------------------------------------------------------------------
    let rng = RandomState(1101);
    let rows = list();
    let ys = list();
    let i = 0;
    while i < 150 {
        let a = rng.normal();
        let b = rng.normal();
        let c = rng.normal();
        let d = rng.normal();
        rows.push(list(a, b, c, d));
        ys.push(4.0 * a - 2.0 * b + 0.5 * c + rng.normal() * 0.3);
        i += 1;
    }
    let X = u.from_rows(rows, 4);
    let y = u.from_list(ys);
    let split = train_test_split(X, y, 0.3, true, 42);
    let Xtr = split["X_train"];
    let Xte = split["X_test"];
    let ytr = split["y_train"];
    let yte = split["y_test"];
    println("train " + string(Xtr.shape) + "   test " + string(Xte.shape) +
            "   true model: y = 4*x0 - 2*x1 + 0.5*x2 (x3 is noise)");
    println("");

    // -----------------------------------------------------------------------
    // 1. the 26 regressors that take a continuous target
    // -----------------------------------------------------------------------
    println("1. continuous target (held-out R2 and RMSE)");
    println("   " + u.pad_right("model", 32) + u.pad_left("R2", 9) + u.pad_left("RMSE", 9) +
            "   note");

    let models = list();
    let notes = list();

    add(models, notes, LinearRegression(true), "the true model");
    add(models, notes, PolynomialRegression(2, true, false), "degree-2 expansion, 14 terms");
    add(models, notes, Ridge(1.0, true), "L2 shrink");
    add(models, notes, Lasso(0.01, true, 1000, 1.0e-4), "L1 shrink, sparse");
    add(models, notes, ElasticNet(0.01, 0.5, true, 1000, 1.0e-4), "L1 + L2");
    add(models, notes, BayesianRidge(1.0e-6, 1.0e-6, 1.0e-6, 1.0e-6, 300, 1.0e-3, true), "ARD-style priors");
    add(models, notes, SGDRegressor("squared_error", "l2", 1.0e-4, "invscaling", 0.01, 0.25, 1000, 1.0e-3, true, 3, true), "online gradient");
    add(models, notes, HuberRegressor(1.35, 1.0e-4, 100, 1.0e-5, true), "robust to outliers");
    add(models, notes, RANSACRegressor(null, 100, null, 5, true), "consensus subset");
    add(models, notes, TheilSenRegressor(2000, 6, true), "median of slopes");
    add(models, notes, QuantileRegressor(0.5, 0.0, 200, 1.0e-6, true), "median regression");
    add(models, notes, DecisionTreeRegressor(5, 2, 1, null, "squared_error", "best", 7, null), "piecewise constant");
    add(models, notes, RandomForestRegressor(50, null, 2, 1, "sqrt", true, "squared_error", false, 7), "bagged trees");
    add(models, notes, ExtraTreesRegressor(50, null, 2, 1, "sqrt", false, 7), "random splits");
    add(models, notes, GradientBoostingRegressor(80, 0.1, 3, 2, 1, 1.0, null, "squared_error", 7), "boosted residual fits");
    add(models, notes, AdaBoostRegressor(50, 1.0, 3, "linear", 7), "reweighted stumps");
    add(models, notes, HistGradientBoostingRegressor(80, 0.1, null, 31, 10, 0.0, 64, false, 0.1, 10, 7), "binned histograms");
    add(models, notes, KNeighborsRegressor(7, "distance", "euclidean", 2.0), "local average");
    add(models, notes, SVR("rbf", 10.0, 0.1, "scale", 3, 0.0, 1.0e-3, -1), "epsilon tube");
    add(models, notes, GaussianProcessRegressor("rbf", 1.0, 1.0e-6, true, true), "posterior mean");
    add(models, notes, RidgeCV(null, true, 5, 7), "alpha by inner CV");
    add(models, notes, LassoCV(null, true, 1000, 1.0e-4, 5, 7), "alpha by inner CV");
    add(models, notes, ElasticNetCV(null, 0.5, true, 1000, 1.0e-4, 5, 7), "alpha by inner CV");
    add(models, notes, StepwiseRegressor(true, true, "bic", null), "greedy subset");
    add(models, notes, MLPRegressor(list(32, 16), "relu", "adam", 0.01, 200, 32, 1.0e-4, 10, 7), "one hidden stack");

    let r = 0;
    while r < len(models) {
        let m = models[r];
        m.fit(Xtr, ytr);
        let pred = m.predict(Xte);
        println("   " + u.pad_right(m.kind(), 32) +
                u.pad_left(u.fmt_float(met.r2_score(yte, pred), 4), 9) +
                u.pad_left(u.fmt_float(met.root_mean_squared_error(yte, pred), 4), 9) +
                "   " + notes[r]);
        r += 1;
    }
    println("");

    // -----------------------------------------------------------------------
    // 2. IsotonicRegression — monotone fit of a single feature
    // -----------------------------------------------------------------------
    println("2. single feature: IsotonicRegression");
    let xs = list();
    let mono = list();
    i = 0;
    while i < 120 {
        let t = -3.0 + 6.0 * float(i) / 119.0;
        xs.push(list(t));
        // a monotone signal with noise — isotonic regression is the
        // non-parametric maximum-likelihood fit under "y is non-decreasing in x"
        mono.push(1.0 / (1.0 + exp(-2.0 * t)) + rng.normal() * 0.05);
        i += 1;
    }
    let Xm = u.from_rows(xs, 1);
    let ym = u.from_list(mono);
    let iso = IsotonicRegression(true, "clip", null, null);
    iso.fit(Xm, ym);
    println("   blocks = " + string(len(iso.X_thresholds_)) +
            "   R2 = " + u.fmt_float(iso.score(Xm, ym), 4));
    let probe = u.from_rows(list(list(-3.0), list(0.0), list(3.0)), 1);
    let pp = iso.predict(probe);
    println("   x=-3 -> " + u.fmt_float(pp.data[0], 4) +
            "   x=0 -> " + u.fmt_float(pp.data[1], 4) +
            "   x=3 -> " + u.fmt_float(pp.data[2], 4) + "   (monotone by construction)");
    println("");

    // -----------------------------------------------------------------------
    // 3. log-link GLMs — these need a strictly positive target
    // -----------------------------------------------------------------------
    println("3. positive target: Poisson / Gamma / Tweedie");
    let counts = list();
    i = 0;
    while i < 150 {
        let a = float(rows[i][0]);
        let b = float(rows[i][1]);
        // a count with a log link: E[y] = exp(1.2 + 0.4a - 0.3b)
        let mu = exp(1.2 + 0.4 * a - 0.3 * b);
        counts.push(round_pos(mu + rng.normal() * 0.5));
        i += 1;
    }
    let yc = u.from_list(counts);
    let csplit = train_test_split(X, yc, 0.3, true, 42);
    println("   " + u.pad_right("model", 24) + u.pad_left("deviance", 11) +
            u.pad_left("mean |err|", 12) + "   link");

    let glms = list();
    let links = list();
    glms.push(PoissonRegressor(1.0e-4, 100, 1.0e-4, true));
    links.push("log");
    glms.push(GammaRegressor(1.0e-4, 100, 1.0e-4, true));
    links.push("log");
    glms.push(TweedieRegressor(1.5, 1.0e-4, 100, 1.0e-4, true));
    links.push("log, power 1.5");

    let g = 0;
    while g < len(glms) {
        let m = glms[g];
        m.fit(csplit["X_train"], csplit["y_train"]);
        let pred = m.predict(csplit["X_test"]);
        let dev = 0.0;
        if m.kind() == "PoissonRegressor" {
            dev = met.mean_poisson_deviance(csplit["y_test"], pred);
        } else if m.kind() == "GammaRegressor" {
            dev = met.mean_gamma_deviance(csplit["y_test"], pred);
        } else {
            dev = met.mean_absolute_error(csplit["y_test"], pred);
        }
        println("   " + u.pad_right(m.kind(), 24) +
                u.pad_left(u.fmt_float(dev, 4), 11) +
                u.pad_left(u.fmt_float(met.mean_absolute_error(csplit["y_test"], pred), 4), 12) +
                "   " + links[g]);
        g += 1;
    }
    println("   (a linear model would happily predict a negative count here;" +
            " the log link cannot.)");
    println("");

    // -----------------------------------------------------------------------
    // 4. MultiOutputRegressor — one clone per output column
    // -----------------------------------------------------------------------
    println("4. two targets at once: MultiOutputRegressor(Ridge)");
    let out2 = list();
    i = 0;
    while i < 150 {
        let a = float(rows[i][0]);
        let b = float(rows[i][1]);
        out2.push(list(3.0 * a - b, -1.5 * a + 2.0 * b + rng.normal() * 0.1));
        i += 1;
    }
    let Y2 = u.from_rows(out2, 2);
    // train_test_split only takes a 1-D target, so the two-output case splits
    // row indices instead and slices both matrices with the same lists.
    let idx = u.split_indices(150, 0.3, true, u.random_state(42));
    let tr_idx = idx["train"];
    let te_idx = idx["test"];
    let mor = MultiOutputRegressor(Ridge(1.0, true));
    mor.fit(u.take_rows(X, tr_idx), u.take_rows(Y2, tr_idx));
    let pred2 = mor.predict(u.take_rows(X, te_idx));
    let y2te = u.take_rows(Y2, te_idx);
    println("   outputs = " + string(mor.n_outputs_) +
            "   estimators = " + string(len(mor.estimators_)) +
            "   prediction shape = " + string(pred2.shape));
    let o = 0;
    while o < mor.n_outputs_ {
        println("   output " + string(o) + " RMSE = " +
                u.fmt_float(column_rmse(y2te, pred2, o), 4));
        o += 1;
    }
    println("");
    println("done");
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// Push a model and its one-line note together, so the two lists cannot drift.
fn add(models: list, notes: list, m, note: string) {
    models.push(m);
    notes.push(note);
    return null;
}

/// A strictly positive count: the GLMs reject zero and negative targets.
fn round_pos(v: float) -> float {
    let r = round(v);
    if r < 1.0 {
        return 1.0;
    }
    return r;
}

fn column_rmse(Y, P, j: int) -> float {
    let nr = int(Y.shape[0]);
    let nc = int(Y.shape[1]);
    let s = 0.0;
    let i = 0;
    while i < nr {
        let d = float(Y.data[i * nc + j]) - float(P.data[i * nc + j]);
        s += d * d;
        i += 1;
    }
    return sqrt(u.safe_div(s, float(nr)));
}
