// test_phase3.mt — the structural batch: feature names + string selectors,
// multi-metric cross_validate, and monotone tree constraints.
import "landlord/lib" as ll;
import "src/utils" as u;
import { RandomState } from "src/utils";
import "src/core" as core;
import { resolve_feature_names, resolve_selector } from "src/core";
import "src/preprocessing" as pp;
import { StandardScaler, OneHotEncoder } from "src/preprocessing";
import "src/pipeline" as pl;
import { ColumnTransformer, make_column_transformer } from "src/pipeline";
import { DecisionTreeRegressor, Ridge } from "src/regression";
import "src/model_selection" as ms;
import { cross_validate } from "src/model_selection";
import "src/persistence" as pers;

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

fn main() {
    // ------------------------------------------------------------------
    // 1. feature-name resolution helpers
    // ------------------------------------------------------------------
    let defaults = resolve_feature_names("test", null, 3);
    check(defaults[0] == "f0" and defaults[2] == "f2", "default names are f0..fd-1");
    let named = resolve_feature_names("test", list("a", "b"), 2);
    check(named[1] == "b", "explicit names pass through");
    let threw = false;
    try {
        resolve_feature_names("test", list("a"), 2);
    } catch (e) {
        threw = true;
    }
    check(threw, "wrong name count throws");
    let sel = resolve_selector("test", list("b", 0), list("a", "b", "c"), 3);
    check(sel[0] == 1 and sel[1] == 0, "mixed selectors resolve by name and index");
    threw = false;
    try {
        resolve_selector("test", list("zzz"), list("a", "b"), 2);
    } catch (e) {
        threw = true;
    }
    check(threw, "unknown selector name throws");

    // ------------------------------------------------------------------
    // 2. ColumnTransformer with string selectors
    // ------------------------------------------------------------------
    let rows = list();
    let rng = RandomState(7);
    let i = 0;
    while i < 50 {
        rows.push(list(20.0 + rng.normal() * 5.0, 1000.0 * rng.uniform(0.5, 2.0),
                       float(i % 3), float(i % 2)));
        i += 1;
    }
    let X = u.from_rows(rows, 4);
    let names = list("age", "income", "city", "plan");
    let ct = make_column_transformer(list(
        list("num", StandardScaler(), list("age", "income")),
        list("cat", OneHotEncoder(), list("city")),
        list("plan", OneHotEncoder(), list("plan"))
    ), "passthrough");
    ct.fit(X, null, names);
    check(ct.feature_names_in_[0] == "age" and len(ct.feature_names_in_) == 4,
          "ColumnTransformer stores feature_names_in_");
    check(len(ct.resolved_columns_) == 3 and ct.resolved_columns_[0][1] == 1,
          "selectors resolve to integer columns");
    let T = ct.transform(X);
    check(T.shape[1] == 7, "mixed string selectors produce the expected width");
    let out_names = ct.get_feature_names_out();
    check(out_names[0] == "num__age" and out_names[1] == "num__income",
          "the scaler's names come from the frame's columns, got " + string(out_names));
    check(out_names[2] == "cat__city_0",
          "an encoder names its columns after the feature it encoded, got " + string(out_names));
    check(out_names[6] == "plan__plan_1",
          "a second encoder follows the same rule, got " + string(out_names));
    // integer selectors still work without names
    let ct2 = make_column_transformer(list(list("a", StandardScaler(), list(0))), "drop");
    ct2.fit(X);
    check(ct2.transform(X).shape[1] == 1, "integer selectors work without names");
    // persistence round-trip keeps names and resolved columns
    pers.save_model(ct, "_scratch/_p3_ct.model");
    let back = pers.load_model("_scratch/_p3_ct.model");
    check(back.feature_names_in_[2] == "city", "names survive persistence");
    let T2 = back.transform(X);
    let same = true;
    i = 0;
    while i < len(T.data) {
        if T.data[i] != T2.data[i] {
            same = false;
        }
        i += 1;
    }
    check(same, "ColumnTransformer round-trip is identical");

    // ------------------------------------------------------------------
    // 3. multi-metric cross_validate
    // ------------------------------------------------------------------
    let rrows = list();
    let rys = list();
    let r2 = RandomState(9);
    i = 0;
    while i < 120 {
        let row = list();
        let c = 0;
        while c < 3 {
            row.push(r2.normal());
            c += 1;
        }
        rrows.push(row);
        rys.push(row[0] * 2.0 - row[1] + r2.normal() * 0.1);
        i += 1;
    }
    let RX = u.from_rows(rrows, 3);
    let RY = u.from_list(rys);
    let cv = cross_validate(Ridge(1.0, true), RX, RY, 3,
                            list("r2", "neg_mean_absolute_error"));
    check(cv["metrics"][0] == "r2" and cv["metrics"][1] == "neg_mean_absolute_error",
          "cross_validate reports the metric names");
    check(len(cv["per_metric"]["r2_scores"]) == 3, "per-metric scores are per fold");
    check_near(cv["mean"], cv["per_metric"]["r2_mean"], 1.0e-12,
               "top-level mean follows the first metric");
    check(cv["per_metric"]["neg_mean_absolute_error_mean"] < 0.0,
          "negated error metric is negative");
    let cv1 = cross_validate(Ridge(1.0, true), RX, RY, 3, "r2");
    check(not cv1.has("per_metric"), "single-metric cross_validate stays unchanged");
    threw = false;
    try {
        ms.cross_val_score(Ridge(1.0, true), RX, RY, 3, list("r2", "f1"));
    } catch (e) {
        threw = true;
    }
    check(threw, "cross_val_score refuses a metric list");

    // ------------------------------------------------------------------
    // 4. monotone tree constraints
    // ------------------------------------------------------------------
    let mrows = list();
    let mys = list();
    let r3 = RandomState(71);
    i = 0;
    while i < 300 {
        let x0 = r3.uniform(0.0, 1.0);
        let x1 = r3.uniform(0.0, 1.0);
        mrows.push(list(x0, x1));
        mys.push(2.0 * x0 - 1.5 * x1 + r3.normal() * 0.3);
        i += 1;
    }
    let MX = u.from_rows(mrows, 2);
    let MY = u.from_list(mys);
    let mono = DecisionTreeRegressor(6, 2, 1, null, "squared_error", "best", 7, list(1, -1));
    mono.fit(MX, MY);
    let grid = list();
    i = 0;
    while i < 50 {
        grid.push(list(float(i) / 49.0, 0.5));
        i += 1;
    }
    let pm = mono.predict(u.from_rows(grid, 2));
    let violations = 0;
    i = 1;
    while i < 50 {
        if pm.data[i] < pm.data[i - 1] - 1.0e-12 {
            violations += 1;
        }
        i += 1;
    }
    check(violations == 0, "increasing constraint holds across the sweep");
    let grid2 = list();
    i = 0;
    while i < 50 {
        grid2.push(list(0.5, float(i) / 49.0));
        i += 1;
    }
    let pm2 = mono.predict(u.from_rows(grid2, 2));
    violations = 0;
    i = 1;
    while i < 50 {
        if pm2.data[i] > pm2.data[i - 1] + 1.0e-12 {
            violations += 1;
        }
        i += 1;
    }
    check(violations == 0, "decreasing constraint holds across the sweep");
    check(mono.score(MX, MY) > 0.7, "constrained tree still fits the signal");
    // unconstrained tree is free to violate
    let free = DecisionTreeRegressor(6, 2, 1, null, "squared_error", "best", 7);
    free.fit(MX, MY);
    check(free.score(MX, MY) >= mono.score(MX, MY),
          "the constraint costs fit quality, never gains it");
    threw = false;
    try {
        DecisionTreeRegressor(3, 2, 1, null, "squared_error", "best", 1, list(1)).fit(MX, MY);
    } catch (e) {
        threw = true;
    }
    check(threw, "wrong monotonic_cst length throws");
    threw = false;
    try {
        DecisionTreeRegressor(3, 2, 1, null, "squared_error", "best", 1, list(2, 0)).fit(MX, MY);
    } catch (e) {
        threw = true;
    }
    check(threw, "invalid monotonic_cst value throws");

    print("done");
}
