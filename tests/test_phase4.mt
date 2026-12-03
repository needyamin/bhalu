// test_phase4.mt — the Phase-4 additions: ZScoreDetector, SMOTE,
// StepwiseRegressor, MLPClassifier/MLPRegressor, and the forecast module.
import "landlord/lib" as ll;
import "src/utils" as u;
import { RandomState } from "src/utils";
import "src/core" as core;
import { ZScoreDetector } from "src/anomaly";
import { SMOTE } from "src/preprocessing";
import { StepwiseRegressor, MLPRegressor } from "src/regression";
import { MLPClassifier } from "src/classification";
import { ExponentialSmoothing, ARIMA, select_order } from "src/forecast";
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
    // 1. ZScoreDetector
    // ------------------------------------------------------------------
    let rng = RandomState(3);
    let rows = list();
    let i = 0;
    while i < 90 {
        rows.push(list(rng.normal() * 2.0, rng.normal() * 0.5));
        i += 1;
    }
    while i < 100 {
        rows.push(list(30.0 + rng.normal(), -20.0 + rng.normal()));
        i += 1;
    }
    let X = u.from_rows(rows, 2);
    let det = ZScoreDetector(0.1);
    det.fit(X);
    let flagged = 0;
    i = 0;
    while i < 100 {
        if det.labels_[i] < 0.0 {
            flagged += 1;
            check(i >= 90, "ZScore flags only the planted outlier rows");
        }
        i += 1;
    }
    check(flagged == 10, "ZScoreDetector flags exactly the contamination fraction");
    pers.save_model(det, "_scratch/_p4_z.model");
    let zback = pers.load_model("_scratch/_p4_z.model");
    check(zback.decision_function(X).data[95] == det.decision_function(X).data[95],
          "ZScore persistence round-trip is identical");

    // ------------------------------------------------------------------
    // 2. SMOTE
    // ------------------------------------------------------------------
    let srows = list();
    let ssys = list();
    i = 0;
    while i < 60 {
        srows.push(list(rng.normal() * 0.5 + 2.0, rng.normal() * 0.5));
        ssys.push(1.0);
        i += 1;
    }
    i = 0;
    while i < 20 {
        srows.push(list(rng.normal() * 0.5, rng.normal() * 0.5));
        ssys.push(0.0);
        i += 1;
    }
    let SX = u.from_rows(srows, 2);
    let SY = u.from_list(ssys);
    let res = SMOTE(5, 42).fit_resample(SX, SY);
    let c1 = 0;
    let c0 = 0;
    i = 0;
    while i < len(res["y"].data) {
        if res["y"].data[i] == 1.0 {
            c1 += 1;
        } else {
            c0 += 1;
        }
        i += 1;
    }
    check(c0 == 60 and c1 == 60, "SMOTE balances both classes to the majority count");
    // synthetic rows are never duplicates of originals
    let dup = 0;
    i = 80;
    while i < 120 {
        let r = 0;
        while r < 80 {
            if res["X"].data[i * 2] == res["X"].data[r * 2]
               and res["X"].data[i * 2 + 1] == res["X"].data[r * 2 + 1] {
                dup += 1;
            }
            r += 1;
        }
        i += 1;
    }
    check(dup == 0, "SMOTE synthesises new points, no duplicates");
    let res2 = SMOTE(5, 42).fit_resample(SX, SY);
    let same = true;
    i = 0;
    while i < len(res["X"].data) {
        if res["X"].data[i] != res2["X"].data[i] {
            same = false;
        }
        i += 1;
    }
    check(same, "SMOTE is reproducible under a fixed seed");

    // ------------------------------------------------------------------
    // 3. StepwiseRegressor
    // ------------------------------------------------------------------
    let wrows = list();
    let wys = list();
    let r2 = RandomState(13);
    i = 0;
    while i < 150 {
        let row = list();
        let c = 0;
        while c < 5 {
            row.push(r2.normal());
            c += 1;
        }
        wrows.push(row);
        wys.push(2.5 * row[1] - 1.5 * row[3] + r2.normal() * 0.05);
        i += 1;
    }
    let WX = u.from_rows(wrows, 5);
    let WY = u.from_list(wys);
    let sw = StepwiseRegressor(true, true, "bic", null);
    sw.fit(WX, WY);
    check(len(sw.selected_features_) == 2 and sw.selected_features_[0] == 1
          and sw.selected_features_[1] == 3,
          "stepwise (BIC + backward) recovers the true 2-feature subset");
    check_near(sw.coef_[0], 2.5, 0.15, "stepwise recovers the first true slope");
    check_near(sw.coef_[1], -1.5, 0.15, "stepwise recovers the second true slope");
    check_near(sw.score(WX, WY), 1.0, 0.01, "stepwise r2 ~ 1 on the true model");
    check(sw.bic_ >= sw.aic_, "stepwise records both criteria (BIC penalty >= AIC)");
    pers.save_model(sw, "_scratch/_p4_sw.model");
    let swback = pers.load_model("_scratch/_p4_sw.model");
    check(swback.predict(WX).data[0] == sw.predict(WX).data[0],
          "Stepwise persistence round-trip is identical");

    // ------------------------------------------------------------------
    // 4. MLPClassifier + MLPRegressor
    // ------------------------------------------------------------------
    let brows = list();
    let bys = list();
    let g = 0;
    while g < 3 {
        let bg = RandomState(100 + g);
        i = 0;
        while i < 50 {
            brows.push(list(float(g) * 6.0 + bg.normal() * 0.8, bg.normal() * 0.8));
            bys.push(float(g));
            i += 1;
        }
        g += 1;
    }
    let BX = u.from_rows(brows, 2);
    let BY = u.from_list(bys);
    let mlp = MLPClassifier(list(16), "relu", "adam", 0.01, 120, 32, 1.0e-4, 10, 42);
    mlp.fit(BX, BY);
    check(mlp.score(BX, BY) >= 0.95, "MLPClassifier separates the three blobs");
    check(mlp.n_iter_ > 0 and mlp.train_loss_ >= 0.0, "MLPClassifier reports training state");
    check(len(mlp.history_) == mlp.n_iter_, "MLPClassifier history has one entry per epoch");
    pers.save_model(mlp, "_scratch/_p4_mlp.model");
    let mlpback = pers.load_model("_scratch/_p4_mlp.model");
    let P1 = mlp.predict_proba(BX);
    let P2 = mlpback.predict_proba(BX);
    let identical = true;
    i = 0;
    while i < len(P1.data) {
        if P1.data[i] != P2.data[i] {
            identical = false;
        }
        i += 1;
    }
    check(identical, "MLPClassifier persistence round-trip is identical");

    let prrows = list();
    let prys = list();
    let r3 = RandomState(17);
    i = 0;
    while i < 120 {
        let row = list();
        let c = 0;
        while c < 2 {
            row.push(r3.normal());
            c += 1;
        }
        prrows.push(row);
        prys.push(row[0] * 2.0 - row[1] + r3.normal() * 0.05);
        i += 1;
    }
    let PRX = u.from_rows(prrows, 2);
    let PRY = u.from_list(prys);
    let mlpr = MLPRegressor(list(16), "relu", "adam", 0.01, 150, 32, 1.0e-5, 10, 42);
    mlpr.fit(PRX, PRY);
    check_near(mlpr.score(PRX, PRY), 1.0, 0.01, "MLPRegressor fits the plane");
    pers.save_model(mlpr, "_scratch/_p4_mlpr.model");
    let mlprback = pers.load_model("_scratch/_p4_mlpr.model");
    check(mlprback.predict(PRX).data[0] == mlpr.predict(PRX).data[0],
          "MLPRegressor persistence round-trip is identical");

    // ------------------------------------------------------------------
    // 5. ARIMA
    // ------------------------------------------------------------------
    let ar = list();
    let prev = 0.0;
    let r4 = RandomState(5);
    i = 0;
    while i < 300 {
        prev = 0.7 * prev + r4.normal() * 0.5;
        ar.push(prev);
        i += 1;
    }
    let m = ARIMA(1, 0, 0);
    m.fit(u.from_list(ar));
    check_near(m.ar_[0], 0.7, 0.1, "ARIMA recovers the true AR(1) coefficient");
    let f = m.forecast(5);
    check(abs(f.data[0]) > abs(f.data[4]),
          "AR(1) forecasts decay toward the mean");
    check(m.sigma2_ > 0.0 and m.aic_ != 0.0, "ARIMA reports sigma2 and AIC");
    let so = select_order(u.from_list(ar), 2, 1, 1);
    check(so["p"] == 1 and so["d"] == 0 and so["q"] == 0,
          "select_order picks ARIMA(1,0,0) for an AR(1) series");
    pers.save_model(m, "_scratch/_p4_ar.model");
    let arback = pers.load_model("_scratch/_p4_ar.model");
    check(arback.forecast(3).data[0] == m.forecast(3).data[0],
          "ARIMA persistence round-trip is identical");
    // ARIMA with differencing on a trending series
    let tr = list();
    i = 0;
    while i < 200 {
        tr.push(5.0 + 0.1 * float(i) + r4.normal() * 0.3);
        i += 1;
    }
    let m2 = ARIMA(1, 1, 0);
    m2.fit(u.from_list(tr));
    let f2 = m2.forecast(10);
    // forecasts of a trending series keep rising
    check(f2.data[9] > f2.data[0], "ARIMA(1,1,0) continues the trend");

    // ------------------------------------------------------------------
    // 6. ExponentialSmoothing (Holt-Winters)
    // ------------------------------------------------------------------
    let ts = list();
    let r5 = RandomState(6);
    i = 0;
    while i < 96 {
        ts.push(10.0 + 0.15 * float(i)
                + 4.0 * sin(6.283185307179586 * float(i % 12) / 12.0)
                + r5.normal() * 0.2);
        i += 1;
    }
    let hw = ExponentialSmoothing("add", "add", 12);
    hw.fit(u.from_list(ts));
    let naive = ts[95];
    let truth = list();
    i = 96;
    while i < 108 {
        truth.push(10.0 + 0.15 * float(i)
                   + 4.0 * sin(6.283185307179586 * float(i % 12) / 12.0)
                   + r5.normal() * 0.2);
        i += 1;
    }
    let fc = hw.forecast(12);
    let err_hw = 0.0;
    let err_naive = 0.0;
    i = 0;
    while i < 12 {
        err_hw += abs(fc.data[i] - truth[i]);
        err_naive += abs(naive - truth[i]);
        i += 1;
    }
    check(err_hw < err_naive,
          "Holt-Winters forecast beats the naive last-value baseline");
    check(hw.alpha_ > 0.0 and hw.alpha_ < 1.0, "alpha lands inside the grid");
    check(hw.beta_ > 0.0 and hw.beta_ < 1.0, "beta lands inside the grid");
    check(hw.gamma_ > 0.0 and hw.gamma_ < 1.0, "gamma lands inside the grid");
    check(len(hw.seasonal_) == 12, "seasonal_ holds one factor per period");
    check(len(hw.resid_) == 95, "resid_ has one entry per fitted step");
    // SES path: no trend, no season — alpha only
    let ses = ExponentialSmoothing("none", "none", null);
    ses.fit(u.from_list(ts));
    check(ses.beta_ == 0.0 and ses.gamma_ == 0.0,
          "SES leaves beta/gamma unused");
    check(ses.forecast(4).data[0] == ses.forecast(4).data[3],
          "SES forecasts are flat");
    pers.save_model(hw, "_scratch/_p4_hw.model");
    let hwback = pers.load_model("_scratch/_p4_hw.model");
    check(hwback.forecast(3).data[0] == hw.forecast(3).data[0],
          "Holt-Winters persistence round-trip is identical");

    print("done");
}
