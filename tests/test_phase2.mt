// test_phase2.mt — the Phase-2 additions: CV-tuned linear models, isotonic
// regression/calibration, GLMs, the neighbors module, halving random search,
// scoring callables, TargetEncoder internal CV, OHE infrequent grouping and
// LabelBinarizer.
import "landlord/lib" as ll;
import "src/utils" as u;
import { RandomState } from "src/utils";
import "src/core" as core;
import "src/metrics" as met;
import { LassoCV, ElasticNetCV, IsotonicRegression, PoissonRegressor,
         GammaRegressor, TweedieRegressor, Ridge } from "src/regression";
import "src/neighbors" as nb;
import { NearestNeighbors, RadiusNeighborsClassifier, RadiusNeighborsRegressor } from "src/neighbors";
import "src/preprocessing" as pp;
import { OneHotEncoder, LabelBinarizer, LabelEncoder, TargetEncoder } from "src/preprocessing";
import { LogisticRegression, CalibratedClassifierCV } from "src/classification";
import "src/model_selection" as ms;
import { HalvingRandomSearchCV, cross_val_score } from "src/model_selection";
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

fn reg_data(n: int, d: int, seed: int) -> map {
    let rng = RandomState(seed);
    let rows = list();
    let ys = list();
    let i = 0;
    while i < n {
        let row = list();
        let c = 0;
        while c < d {
            row.push(rng.normal());
            c += 1;
        }
        rows.push(row);
        ys.push(3.0 * row[0] - 2.0 * row[2] + rng.normal() * 0.05);
        i += 1;
    }
    return map("X", u.from_rows(rows, d), "y", u.from_list(ys));
}

fn rows_of1(xs: list) -> list {
    let out = list();
    let i = 0;
    while i < len(xs) {
        out.push(list(xs[i]));
        i += 1;
    }
    return out;
}

fn main() {
    // ------------------------------------------------------------------
    // 1. LassoCV / ElasticNetCV
    // ------------------------------------------------------------------
    let d = reg_data(200, 4, 11);
    let X = d["X"];
    let y = d["y"];
    let lcv = LassoCV(null, true, 1000, 1.0e-4, 5, 42);
    lcv.fit(X, y);
    check_near(lcv.coef_[0], 3.0, 0.15, "LassoCV recovers the true x0 coefficient");
    check_near(lcv.coef_[2], -2.0, 0.15, "LassoCV recovers the true x2 coefficient");
    check(abs(lcv.coef_[1]) < 0.1 and abs(lcv.coef_[3]) < 0.1,
          "LassoCV zeroes the irrelevant coefficients");
    check(lcv.alpha_ > 0.0, "LassoCV chose a positive alpha");
    check(len(lcv.cv_scores_) == 10, "LassoCV scores every default alpha");
    let ecv = ElasticNetCV(null, 0.5, true, 1000, 1.0e-4, 5, 42);
    ecv.fit(X, y);
    check_near(ecv.coef_[0], 3.0, 0.2, "ElasticNetCV recovers the true x0 coefficient");
    check(ecv.alpha_ > 0.0, "ElasticNetCV chose a positive alpha");

    // ------------------------------------------------------------------
    // 2. IsotonicRegression
    // ------------------------------------------------------------------
    let xs = list();
    let yy = list();
    let i = 0;
    while i < 60 {
        let v = float(i) / 59.0;
        xs.push(v);
        yy.push(v * v);
        i += 1;
    }
    let iso = IsotonicRegression(true, "clip", 0.0, 1.0);
    iso.fit(u.from_rows(rows_of1(xs), 1), u.from_list(yy));
    let pred = iso.predict(u.from_rows(rows_of1(xs), 1));
    // monotone by construction
    i = 1;
    while i < 60 {
        check(pred.data[i] >= pred.data[i - 1] - 1.0e-12,
              "isotonic predictions are non-decreasing");
        i += 1;
    }
    check_near(pred.data[0], 0.0, 1.0e-9, "isotonic clips the left edge");
    check_near(pred.data[59], 1.0, 1.0e-9, "isotonic clips the right edge");
    // decreasing variant
    let isod = IsotonicRegression(false, "clip", null, null);
    isod.fit(u.from_rows(rows_of1(xs), 1), u.from_list(yy));
    let pd2 = isod.predict(u.from_rows(rows_of1(xs), 1));
    i = 1;
    while i < 60 {
        check(pd2.data[i] <= pd2.data[i - 1] + 1.0e-12,
              "decreasing isotonic predictions are non-increasing");
        i += 1;
    }
    // nan mode outside the range
    let ison = IsotonicRegression(true, "nan", null, null);
    ison.fit(u.from_rows(rows_of1(list(0.2, 0.5, 0.8)), 1), u.from_list(list(1.0, 2.0, 3.0)));
    let out_nan = ison.predict(u.from_rows(rows_of1(list(-1.0, 0.65, 2.0)), 1));
    check(out_nan.data[0] != out_nan.data[0], "out_of_bounds='nan' yields NaN below the range");
    check_near(out_nan.data[1], 2.5, 1.0e-9, "isotonic interpolates linearly between blocks");

    // ------------------------------------------------------------------
    // 3. GLMs
    // ------------------------------------------------------------------
    let rng = RandomState(21);
    let grows = list();
    let cy = list();
    i = 0;
    while i < 400 {
        let x0 = rng.normal();
        let x1 = rng.normal();
        grows.push(list(x0, x1));
        let lam = exp(0.5 + 0.8 * x0 - 0.4 * x1);
        let L = exp(-lam);
        let k = 0;
        let p = 1.0;
        let go = true;
        while go {
            p = p * rng.uniform(0.0, 1.0);
            if p <= L {
                go = false;
            } else {
                k += 1;
            }
        }
        cy.push(float(k));
        i += 1;
    }
    let GX = u.from_rows(grows, 2);
    let GY = u.from_list(cy);
    let pr = PoissonRegressor(0.0, 100, 1.0e-6, true);
    pr.fit(GX, GY);
    check_near(pr.coef_[0], 0.8, 0.25, "Poisson recovers the log-link slope x0");
    check_near(pr.coef_[1], -0.4, 0.25, "Poisson recovers the log-link slope x1");
    check(pr.score(GX, GY) > 0.0, "Poisson D2 is positive on real signal");
    check(pr.converged_, "Poisson IRLS converges");
    let gy = list();
    i = 0;
    while i < 400 {
        let mu = exp(0.3 + 0.5 * GX.data[i * 2]);
        gy.push(mu * exp(rng.normal() * 0.2));
        i += 1;
    }
    let gr = GammaRegressor(0.0, 100, 1.0e-6, true);
    gr.fit(GX, u.from_list(gy));
    check_near(gr.coef_[0], 0.5, 0.15, "Gamma recovers the log-link slope");
    let tw = TweedieRegressor(1.5, 0.0, 100, 1.0e-6, true);
    tw.fit(GX, u.from_list(gy));
    check(tw.converged_, "Tweedie IRLS converges");
    let threw = false;
    try {
        PoissonRegressor().fit(GX, u.from_list(list(-1.0, 2.0)));
    } catch (e) {
        threw = true;
    }
    check(threw, "Poisson rejects negative responses");

    // ------------------------------------------------------------------
    // 4. NearestNeighbors
    // ------------------------------------------------------------------
    let nrows = list();
    let ny = list();
    let r2 = RandomState(31);
    i = 0;
    while i < 60 {
        nrows.push(list(r2.normal() * 0.4, r2.normal() * 0.4));
        ny.push(0.0);
        i += 1;
    }
    i = 0;
    while i < 60 {
        nrows.push(list(10.0 + r2.normal() * 0.4, r2.normal() * 0.4));
        ny.push(1.0);
        i += 1;
    }
    let NX = u.from_rows(nrows, 2);
    let NN = NearestNeighbors(3, "euclidean");
    NN.fit(NX);
    let kn = NN.kneighbors();
    check(kn["indices"].shape[0] == 120 and kn["indices"].shape[1] == 3,
          "kneighbors returns (n, k)");
    // row 0 lives in cluster 0: every neighbour must come from rows 0..59
    let c = 0;
    while c < 3 {
        check(kn["indices"].data[c] < 60.0,
              "kneighbors of a cluster-0 row stay in cluster 0");
        c += 1;
    }
    check(kn["distances"].data[0] <= kn["distances"].data[1]
          and kn["distances"].data[1] <= kn["distances"].data[2],
          "kneighbors distances are sorted");
    let G = NN.kneighbors_graph();
    check(G.shape[0] == 120 and G.shape[1] == 120, "kneighbors_graph is (n, n)");
    let rowsum = 0.0;
    c = 0;
    while c < 120 {
        rowsum += G.data[c];
        c += 1;
    }
    check_near(rowsum, 3.0, 1.0e-9, "connectivity graph has exactly k ones in row 0");
    let Gd = NN.kneighbors_graph(null, 3, "distance");
    check_near(Gd.data[int(kn["indices"].data[0])], kn["distances"].data[0], 1.0e-12,
               "distance graph carries the neighbour distance");

    // ------------------------------------------------------------------
    // 5. Radius neighbours
    // ------------------------------------------------------------------
    let rc = RadiusNeighborsClassifier(1.0, "uniform", "euclidean", null);
    rc.fit(NX, u.from_list(ny));
    let probe = u.from_rows(list(list(0.2, 0.1), list(9.8, -0.2)), 2);
    let pl = rc.predict(probe);
    check_near(pl.data[0], 0.0, 1.0e-12, "radius classifier labels the near cluster");
    check_near(pl.data[1], 1.0, 1.0e-12, "radius classifier labels the far cluster");
    let pp = rc.predict_proba(probe);
    check_near(pp.data[0] + pp.data[1], 1.0, 1.0e-9, "radius proba row sums to 1");
    let far = u.from_rows(list(list(100.0, 100.0)), 2);
    threw = false;
    try {
        rc.predict(far);
    } catch (e) {
        threw = true;
    }
    check(threw, "radius classifier throws on a row with no neighbours");
    let rc2 = RadiusNeighborsClassifier(1.0, "uniform", "euclidean", -1.0);
    rc2.fit(NX, u.from_list(ny));
    check_near(rc2.predict(far).data[0], -1.0, 1.0e-12,
               "outlier_label labels the empty-radius row");
    let ry = list();
    i = 0;
    while i < 120 {
        ry.push(NX.data[i * 2] * 0.5 + 1.0);
        i += 1;
    }
    let rr = RadiusNeighborsRegressor(1.0, "uniform", "euclidean");
    rr.fit(NX, u.from_list(ry));
    let rp = rr.predict(probe);
    check_near(rp.data[0], 1.0, 0.1, "radius regressor predicts the local mean");
    check_near(rp.data[1], 6.0, 0.1, "radius regressor predicts the far local mean");

    // ------------------------------------------------------------------
    // 6. HalvingRandomSearchCV + scoring callable
    // ------------------------------------------------------------------
    let hr = HalvingRandomSearchCV(Ridge(1.0, true),
                                   map("alpha", map("low", 0.01, "high", 10.0)),
                                   12, 3, null, 3, 0.3, 1.0, true, 42);
    hr.fit(X, y);
    check(hr.best_index_ >= 0 and hr.best_index_ < 12, "halving random best_index_ in range");
    check(hr.best_params_.has("alpha"), "halving random best_params_ names the winner");
    check(hr.predict(X).shape[0] == 200, "halving random search predicts");
    let neg_mae = fn(y_true, y_pred) {
        let a = y_true.data;
        let b = y_pred.data;
        let s = 0.0;
        let j = 0;
        while j < len(a) {
            s += abs(a[j] - b[j]);
            j += 1;
        }
        return -s / float(len(a));
    };
    let sc = cross_val_score(Ridge(1.0, true), X, y, 3, neg_mae);
    check(len(sc) == 3 and sc[0] < 0.0, "callable scoring produces per-fold values");
    let named = cross_val_score(Ridge(1.0, true), X, y, 3, "neg_mean_absolute_error");
    check_near(sc[0], named[0], 1.0e-9, "callable and named MAE agree");

    // ------------------------------------------------------------------
    // 7. TargetEncoder internal CV
    // ------------------------------------------------------------------
    let trows = list();
    let ty = list();
    let r3 = RandomState(51);
    i = 0;
    while i < 200 {
        let cat = float(i % 4);
        trows.push(list(cat));
        ty.push(cat * 2.0 + r3.normal() * 0.3);
        i += 1;
    }
    let TX = u.from_rows(trows, 1);
    let te0 = TargetEncoder(1.0, 0, 42);
    let F0 = te0.fit_transform(TX, u.from_list(ty));
    let te5 = TargetEncoder(1.0, 5, 42);
    let F5 = te5.fit_transform(TX, u.from_list(ty));
    // both approximate the conditional means 0/2/4/6
    check_near(F0.data[0], 0.0, 0.5, "TargetEncoder cv=0 encodes category 0 near its mean");
    check_near(F5.data[2], 4.0, 0.6, "TargetEncoder cv=5 encodes category 2 near its mean");
    // OOF encodings must differ from the full-data ones (row excluded)
    check(abs(F0.data[5] - F5.data[5]) > 1.0e-12,
          "TargetEncoder cv>1 produces out-of-fold values");

    // ------------------------------------------------------------------
    // 8. OneHotEncoder grouping
    // ------------------------------------------------------------------
    let orows = list();
    i = 0;
    while i < 100 {
        let v = 0.0;
        if i >= 70 {
            v = float(i - 70);
        }
        orows.push(list(v, 5.0));
        i += 1;
    }
    let OX = u.from_rows(orows, 2);
    let ohe = OneHotEncoder(false, "error", 5.0, null);
    ohe.fit(OX);
    check(len(ohe.categories_[0]) == 1, "min_frequency keeps only the common category");
    check(len(ohe.infrequent_categories_[0]) == 29, "min_frequency groups the rare values");
    check(ohe.n_output_features_ == 3, "infrequent column is appended per column");
    let OT = ohe.transform(OX);
    check_near(OT.data[99 * 3 + 1], 1.0, 1.0e-12, "rare value lands in the infrequent column");
    check_near(OT.data[0], 1.0, 1.0e-12, "common value lands in its own column");
    let names = ohe.get_feature_names_out();
    check(names[1].contains("infrequent"), "feature names mark the infrequent column");
    let ohe2 = OneHotEncoder(false, "error", null, 3);
    ohe2.fit(OX);
    check(len(ohe2.categories_[0]) == 2, "max_categories keeps cap-1 categories");

    // ------------------------------------------------------------------
    // 9. LabelBinarizer + LabelEncoder
    // ------------------------------------------------------------------
    let lb = LabelBinarizer(null);
    let B = lb.fit_transform(u.from_list(list(1.0, 3.0, 3.0, 1.0)));
    check(B.shape[0] == 4, "LabelBinarizer binary output is one column");
    check_near(B.data[1], 1.0, 1.0e-12, "binary column is 1 for the higher class");
    let back = lb.inverse_transform(B);
    check_near(back.data[2], 3.0, 1.0e-12, "LabelBinarizer inverse restores labels");
    let lb2 = LabelBinarizer(null);
    let M = lb2.fit_transform(u.from_list(list(2.0, 0.0, 1.0, 2.0)));
    check(M.shape[1] == 3, "LabelBinarizer multiclass output is one-hot");
    let le = LabelEncoder();
    le.fit(u.from_list(list(1.0, 2.0, 3.0)));
    threw = false;
    try {
        le.transform(u.from_list(list(4.0)));
    } catch (e) {
        threw = true;
    }
    check(threw, "LabelEncoder.transform rejects unseen labels");

    // ------------------------------------------------------------------
    // 10. isotonic calibration
    // ------------------------------------------------------------------
    let crows = list();
    let cys = list();
    let r4 = RandomState(61);
    i = 0;
    while i < 300 {
        let a = r4.normal();
        let b = r4.normal();
        crows.push(list(a, b));
        if a + b > 0.0 {
            cys.push(1.0);
        } else {
            cys.push(0.0);
        }
        i += 1;
    }
    let CX = u.from_rows(crows, 2);
    let CY = u.from_list(cys);
    let cal = CalibratedClassifierCV(LogisticRegression(), "isotonic", 3, 42);
    cal.fit(CX, CY);
    let CP = cal.predict_proba(CX);
    check_near(CP.data[0] + CP.data[1], 1.0, 1.0e-9, "isotonic-calibrated proba sums to 1");
    check(cal.score(CX, CY) > 0.9, "isotonic calibration keeps accuracy");
    threw = false;
    try {
        CalibratedClassifierCV(LogisticRegression(), "bogus", 3, 42).fit(CX, CY);
    } catch (e) {
        threw = true;
    }
    check(threw, "CalibratedClassifierCV rejects an unknown method");

    print("done");
}
