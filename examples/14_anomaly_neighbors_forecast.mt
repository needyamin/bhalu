// examples/14_anomaly_neighbors_forecast.mt — three modules that each answer a
// different question about a dataset.
//
//   spid3r run examples/14_anomaly_neighbors_forecast.mt
//
//   1. anomaly   — which rows are not like the others?  (10 detectors)
//   2. neighbors — who is close to whom, and what do the close ones say?
//                  (NearestNeighbors, RadiusNeighborsClassifier/Regressor)
//   3. forecast  — what comes next in a series?  (ExponentialSmoothing, ARIMA)
//
// The anomaly section is the interesting one: the ten detectors disagree
// substantially, and the disagreement is the point. Each has a different
// definition of "unusual", and none of them is right in general.

import "landlord/lib" as ll;
import "src/utils" as u;
import { RandomState } from "src/utils";
import "src/anomaly" as anom;
import {
    IsolationForest, LocalOutlierFactor, OneClassSVM, EllipticEnvelope,
    HBOS, COPOD, ECOD, MahalanobisDetector, KNNOutlierDetector, ZScoreDetector
} from "src/anomaly";
import "src/neighbors" as nb;
import { NearestNeighbors, RadiusNeighborsClassifier, RadiusNeighborsRegressor } from "src/neighbors";
import "src/forecast" as fc;
import { ExponentialSmoothing, ARIMA, select_order } from "src/forecast";
import "src/metrics" as met;

fn main() {
    println("SPID3R ML " + u.ML_VERSION + " — anomaly, neighbours, forecasting");
    println("");

    // -----------------------------------------------------------------------
    // 1. anomaly detection
    // -----------------------------------------------------------------------
    // 200 points from a bivariate Gaussian, plus 10 planted outliers: 5 far
    // away in the tail, 5 inside the bulk but off the correlation structure.
    let rng = RandomState(1401);
    let rows = list();
    let planted = list();
    let i = 0;
    while i < 200 {
        rows.push(list(rng.normal(), 0.7 * rng.normal() + 0.0));
        planted.push(0);
        i += 1;
    }
    // 5 far-away points
    i = 0;
    while i < 5 {
        let ang = 6.283185307179586 * float(i) / 5.0;
        rows.push(list(4.5 * cos(ang), 4.5 * sin(ang)));
        planted.push(1);
        i += 1;
    }
    // 5 points inside the bulk but off the correlation ridge: x = 1.8 is
    // ordinary on its own and y = -2.0 is ordinary on its own, but the pair is
    // not — on this data y should be about 0.7*x. Neither coordinate is
    // extreme, so a per-column score cannot see them; the joint density can.
    i = 0;
    while i < 5 {
        rows.push(list(1.8 + rng.normal() * 0.1, -2.0 + rng.normal() * 0.1));
        planted.push(1);
        i += 1;
    }
    let X = u.from_rows(rows, 2);
    let n_total = 210;
    println("1. anomaly detection: " + string(n_total) + " rows, 10 planted outliers" +
            " (5 extreme, 5 off-structure)");
    println("   " + u.pad_right("detector", 26) + u.pad_left("flagged", 9) +
            u.pad_left("planted found", 15) + u.pad_left("false pos", 11) + "   note");

    let dets = list();
    let dnotes = list();
    dets.push(IsolationForest(100, 128, 0.05, 7));
    dnotes.push("random splits, depth = isolation");
    dets.push(LocalOutlierFactor(15, 0.05, "euclidean"));
    dnotes.push("local density ratio");
    dets.push(OneClassSVM(0.1, "rbf", null, 3, 0.0, 1.0e-3, 500, 0.05, 7));
    dnotes.push("boundary around the bulk");
    dets.push(EllipticEnvelope(0.05, null, 7));
    dnotes.push("robust Gaussian ellipsoid");
    dets.push(HBOS(12, 0.1, 0.05));
    dnotes.push("per-feature histogram surprise");
    dets.push(COPOD(0.05));
    dnotes.push("copula tail probability");
    dets.push(ECOD(0.05));
    dnotes.push("empirical CDF, parameter-free");
    dets.push(MahalanobisDetector(true, 0.05));
    dnotes.push("robust distance to the centre");
    dets.push(KNNOutlierDetector(5, "euclidean", 0.05));
    dnotes.push("distance to the 5th neighbour");
    dets.push(ZScoreDetector(0.05));
    dnotes.push("univariate z, per column");

    let all_flags = list();
    let d = 0;
    while d < len(dets) {
        let m = dets[d];
        m.fit(X);
        // `labels_` is the in-sample verdict every detector provides.
        // `predict(X)` is the inductive path, and not every detector has one:
        // LocalOutlierFactor defines its factor on the training neighbourhoods
        // and refuses out-of-sample calls, so the loop below reads labels_.
        let flags = m.labels_;
        let flagged = 0;
        let found = 0;
        let false_pos = 0;
        let r = 0;
        while r < len(flags) {
            if float(flags[r]) < 0.0 {
                flagged += 1;
                if planted[r] == 1 {
                    found += 1;
                } else {
                    false_pos += 1;
                }
            }
            r += 1;
        }
        all_flags.push(flags);
        println("   " + u.pad_right(m.kind(), 26) + u.pad_left(string(flagged), 9) +
                u.pad_left(string(found) + " / 10", 15) +
                u.pad_left(string(false_pos), 11) + "   " + dnotes[d]);
        d += 1;
    }
    println("   every detector is set to contamination = 0.05, i.e. it flags about" +
            " 10 of 210 rows. The differences are which 10.");
    println("");

    // the two kinds of outlier, and why no single score finds both
    // How much do they actually agree? Count, per row, how many detectors
    // called it an outlier.
    let votes = list();
    let r2 = 0;
    while r2 < n_total {
        votes.push(0);
        r2 += 1;
    }
    let a = 0;
    while a < len(all_flags) {
        let fl = all_flags[a];
        let r3 = 0;
        while r3 < len(fl) {
            if float(fl[r3]) < 0.0 {
                votes[r3] = votes[r3] + 1;
            }
            r3 += 1;
        }
        a += 1;
    }
    let unanimous = 0;
    let majority = 0;
    let unanimous_planted = 0;
    let majority_planted = 0;
    r2 = 0;
    while r2 < n_total {
        if votes[r2] == len(all_flags) {
            unanimous += 1;
            if planted[r2] == 1 {
                unanimous_planted += 1;
            }
        }
        if votes[r2] >= 6 {
            majority += 1;
            if planted[r2] == 1 {
                majority_planted += 1;
            }
        }
        r2 += 1;
    }
    println("   agreement: " + string(unanimous) + " rows flagged by all 10" +
            " detectors (" + string(unanimous_planted) + " of them planted)," +
            " " + string(majority) + " rows flagged by at least 6" +
            " (" + string(majority_planted) + " planted).");
    println("   there is no ground truth for \"anomalous\", only agreement:" +
            " with a fixed budget of 11 flags, the ten detectors agree on the" +
            " extreme points and disagree about everything else. Check a" +
            " labelled sample before trusting any one of them.");
    println("");

    // -----------------------------------------------------------------------
    // 2. nearest neighbours
    // -----------------------------------------------------------------------
    println("2. nearest neighbours");
    let kx = list();
    let ky = list();
    i = 0;
    while i < 60 {
        let a = rng.normal();
        let b = rng.normal();
        kx.push(list(a, b));
        ky.push(3.0 * a - 2.0 * b + rng.normal() * 0.3);
        i += 1;
    }
    let Xk = u.from_rows(kx, 2);
    let yk = u.from_list(ky);

    // the unsupervised query object
    let nn = NearestNeighbors(4, "euclidean");
    nn.fit(Xk);
    let q = u.from_rows(list(list(0.0, 0.0)), 2);
    let res = nn.kneighbors(q, 4);
    println("   NearestNeighbors  4 neighbours of (0,0):");
    println("     indices   " + string(floats_to_ints(res["indices"].data)));
    println("     distances " + row_string(res["distances"].data, 4));

    // the same query as a sparse adjacency matrix
    let G = nn.kneighbors_graph(Xk, 3);
    println("   kneighbors_graph   " + string(G.shape) + " adjacency, one row per sample");

    // radius-based estimators: a fixed neighbourhood size instead of a fixed k
    let rc = RadiusNeighborsClassifier(1.2, "distance", "euclidean", null);
    let ycls = list();
    i = 0;
    while i < 60 {
        // a class boundary along x0 = 0
        if float(kx[i][0]) > 0.0 {
            ycls.push(1.0);
        } else {
            ycls.push(0.0);
        }
        i += 1;
    }
    rc.fit(Xk, u.from_list(ycls));
    let probes = u.from_rows(list(list(-0.5, 0.0), list(0.5, 0.0)), 2);
    println("   RadiusNeighborsClassifier(r=1.2) on two probes: " +
            string(floats_to_ints(rc.predict(probes).data)) +
            "   (truth: 0, 1)");

    let rr = RadiusNeighborsRegressor(1.2, "uniform", "euclidean");
    rr.fit(Xk, yk);
    let pred = rr.predict(probes);
    println("   RadiusNeighborsRegressor(r=1.2): " +
            row_string(pred.data, 3) + "   (the fixed radius smooths more than k-NN)");
    println("");

    // -----------------------------------------------------------------------
    // 3. forecasting
    // -----------------------------------------------------------------------
    // a series with trend and a weekly season: 8 weeks of daily data
    println("3. forecasting a 56-point series with trend and a 7-day season");
    let series = list();
    i = 0;
    while i < 56 {
        let t = float(i);
        let trend = 0.25 * t;
        let season = 2.0 * sin(6.283185307179586 * t / 7.0);
        series.push(10.0 + trend + season + rng.normal() * 0.4);
        i += 1;
    }
    let y = u.from_list(series);

    // Holt: level + trend, no season
    let holt = ExponentialSmoothing("add", "none", null);
    holt.fit(y, null);
    let hf = holt.forecast(7);
    println("   ExponentialSmoothing(add trend)  alpha=" + u.fmt_float(holt.alpha_, 3) +
            "  beta=" + u.fmt_float(holt.beta_, 3));
    println("     next 7: " + row_string(hf.data, 2));

    // Holt-Winters: level + trend + additive season
    let hw = ExponentialSmoothing("add", "add", 7);
    hw.fit(y, null);
    let hwf = hw.forecast(7);
    println("   ExponentialSmoothing(add+add, 7) alpha=" + u.fmt_float(hw.alpha_, 3) +
            "  beta=" + u.fmt_float(hw.beta_, 3) +
            "  gamma=" + u.fmt_float(hw.gamma_, 3));
    println("     next 7: " + row_string(hwf.data, 2));
    println("     the seasonal model tracks the weekly shape; the trend-only one" +
            " rides through it.");

    // ARIMA: pick (p, d, q) by AIC, then forecast
    let order = select_order(y, 2, 1, 1);
    println("   select_order -> p=" + string(order["p"]) + " d=" + string(order["d"]) +
            " q=" + string(order["q"]) + "  aic=" + u.fmt_float(order["aic"], 2));
    let arima = ARIMA(int(order["p"]), int(order["d"]), int(order["q"]));
    arima.fit(y, null);
    let af = arima.forecast(7);
    println("   ARIMA(" + string(order["p"]) + "," + string(order["d"]) + "," +
            string(order["q"]) + ")  next 7: " + row_string(af.data, 2));

    // how good is the one-step-ahead fit?
    let fitted = u.from_list(holt.fitted_);
    println("");
    println("   in-sample one-step-ahead RMSE, trend model  = " +
            u.fmt_float(met.root_mean_squared_error(y, fitted), 3));
    println("   the seasonal model's residuals are what is left after removing" +
            " the 7-day shape:");
    let resid = hw.resid_;
    let ss = 0.0;
    i = 0;
    while i < len(resid) {
        ss += float(resid[i]) * float(resid[i]);
        i += 1;
    }
    println("   seasonal residual SD = " + u.fmt_float(sqrt(u.safe_div(ss, float(len(resid)))), 3) +
            "   (the noise we injected was 0.4)");
    println("");
    println("done");
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn row_string(vals: list, nd: int) -> string {
    let out = "[";
    let i = 0;
    while i < len(vals) {
        if i > 0 {
            out += ", ";
        }
        out += u.fmt_float(float(vals[i]), nd);
        i += 1;
    }
    return out + "]";
}

fn floats_to_ints(xs: list) -> list {
    let out = list();
    let i = 0;
    while i < len(xs) {
        out.push(int(xs[i]));
        i += 1;
    }
    return out;
}
