// examples/01_regression.mt — the Phase-1 regression workflow, end to end.
//
//   spid3r run examples/01_regression.mt
//
// Demonstrates: data construction, train/test splitting, scaling, fitting,
// scoring, coefficient inspection and a manual prediction.

import "landlord/lib" as ll;
import "src/utils" as u;
import { RandomState } from "src/utils";
import "src/preprocessing" as pp;
import { StandardScaler } from "src/preprocessing";
import "src/regression" as reg;
import { LinearRegression, Ridge, RandomForestRegressor } from "src/regression";
import "src/metrics" as met;
import "src/model_selection" as ms;
import { train_test_split } from "src/model_selection";

fn main() {
    // ---- 1. a synthetic dataset with a known generating process
    //     y = 4*x0 - 2*x1 + 0.5*x2 + noise, and x3 is pure noise
    let rng = RandomState(2024);
    let rows = list();
    let ys = list();
    let i = 0;
    while i < 400 {
        let a = rng.normal();
        let b = rng.normal();
        let c = rng.normal();
        let d = rng.normal();
        rows.push(list(a, b, c, d));
        ys.push(4.0 * a - 2.0 * b + 0.5 * c + rng.normal() * 0.2);
        i += 1;
    }
    let X = u.from_rows(rows, 4);
    let y = u.from_list(ys);
    println("dataset: " + string(X.shape));

    // ---- 2. hold out 25% for an honest estimate
    let split = train_test_split(X, y, 0.25, true, 7);
    let Xtr = split["X_train"];
    let Xte = split["X_test"];
    let ytr = split["y_train"];
    let yte = split["y_test"];
    println("train " + string(Xtr.shape) + "  test " + string(Xte.shape));

    // ---- 3. standardise (fit on the training split only — no leakage)
    let scaler = StandardScaler();
    let Xtr_s = scaler.fit_transform(Xtr);
    let Xte_s = scaler.transform(Xte);

    // ---- 4. ordinary least squares
    let ols = LinearRegression(true);
    ols.fit(Xtr_s, ytr);
    println("");
    println("LinearRegression");
    let c = 0;
    while c < len(ols.coef_) {
        println("  coef[" + string(c) + "] = " + u.fmt_float(ols.coef_[c], 4));
        c += 1;
    }
    println("  intercept = " + u.fmt_float(ols.intercept_, 4));
    println("  test r2   = " + u.fmt_float(ols.score(Xte_s, yte), 6));
    println("  test rmse = " + u.fmt_float(met.root_mean_squared_error(yte, ols.predict(Xte_s)), 6));

    // ---- 5. ridge shrinks the noise coefficient
    let ridge = Ridge(10.0, true);
    ridge.fit(Xtr_s, ytr);
    println("");
    println("Ridge(alpha=10)");
    println("  test r2   = " + u.fmt_float(ridge.score(Xte_s, yte), 6));
    println("  |coef[3]| = " + u.fmt_float(abs(ridge.coef_[3]), 6) + "  (noise feature)");

    // ---- 6. a non-parametric baseline
    let forest = RandomForestRegressor(40, null, 6, 2, null, "squared_error", "best", null, 11);
    forest.fit(Xtr_s, ytr);
    println("");
    println("RandomForestRegressor(40 trees, max_depth=6)");
    println("  test r2   = " + u.fmt_float(forest.score(Xte_s, yte), 6));
    let fi = forest.feature_importances_;
    let f = 0;
    while f < len(fi) {
        println("  importance[" + string(f) + "] = " + u.fmt_float(fi[f], 4));
        f += 1;
    }

    // ---- 7. predict one unseen sample
    let sample = u.take_rows(Xte, list(0));
    let scaled = scaler.transform(sample);
    println("");
    println("prediction for test row 0: " + u.fmt_float(forest.predict(scaled).data[0], 4) +
            "  (true " + u.fmt_float(yte.data[0], 4) + ")");
}
