// test_phase1.mt — the Phase-1 parity additions: calibration curve, extra
// losses, pairwise surface, splitter classes, cross_val_predict proba,
// permutation_test_score, search hygiene, RidgeCV, MultiOutputRegressor and
// streaming MiniBatchKMeans.
import "landlord/lib" as ll;
import "src/utils" as u;
import { RandomState } from "src/utils";
import "src/core" as core;
import "src/metrics" as met;
import { calibration_curve, hamming_loss, jaccard_score, hinge_loss,
         mean_gamma_deviance, cosine_similarity, paired_distances } from "src/metrics";
import { RidgeCV, MultiOutputRegressor, Ridge, LinearRegression } from "src/regression";
import { MiniBatchKMeans } from "src/cluster";
import { LogisticRegression } from "src/classification";
import "src/model_selection" as ms;
import { TimeSeriesSplit, GroupShuffleSplit, StratifiedGroupKFold, GridSearchCV,
         cross_val_score, cross_val_predict, permutation_test_score,
         stratified_group_rows } from "src/model_selection";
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
        ys.push(row[0] * 2.0 - row[1] + 0.5 + rng.normal() * 0.02);
        i += 1;
    }
    return map("X", u.from_rows(rows, d), "y", u.from_list(ys));
}

fn clf_data(n: int, seed: int) -> map {
    let rng = RandomState(seed);
    let rows = list();
    let ys = list();
    let i = 0;
    while i < n {
        let row = list();
        let c = 0;
        while c < 2 {
            row.push(rng.normal());
            c += 1;
        }
        rows.push(row);
        if row[0] + row[1] > 0.0 {
            ys.push(1.0);
        } else {
            ys.push(0.0);
        }
        i += 1;
    }
    return map("X", u.from_rows(rows, 2), "y", u.from_list(ys));
}

fn main() {
    // ------------------------------------------------------------------
    // 1. calibration_curve
    // ------------------------------------------------------------------
    // perfectly calibrated probabilities: y is drawn from p itself
    let rng = RandomState(3);
    let yt = list();
    let yp = list();
    let i = 0;
    while i < 400 {
        let p = float(i % 20) / 19.0;
        let r = rng.uniform(0.0, 1.0);
        if r < p {
            yt.push(1.0);
        } else {
            yt.push(0.0);
        }
        yp.push(p);
        i += 1;
    }
    let cc = calibration_curve(yt, yp, 5, "uniform");
    check(len(cc["prob_true"]) == 5 and len(cc["prob_pred"]) == 5,
          "calibration_curve returns one point per non-empty bin");
    let b = 0;
    while b < 5 {
        check(cc["prob_true"][b] >= 0.0 and cc["prob_true"][b] <= 1.0,
              "calibration_curve prob_true within [0, 1]");
        check(cc["prob_pred"][b] >= 0.0 and cc["prob_pred"][b] <= 1.0,
              "calibration_curve prob_pred within [0, 1]");
        b += 1;
    }
    check(len(calibration_curve(yt, yp, 4, "quantile")["prob_true"]) == 4,
          "calibration_curve quantile strategy runs");
    // degenerate input throws
    let threw = false;
    try {
        calibration_curve(yt, yp, 1, "uniform");
    } catch (e) {
        threw = true;
    }
    check(threw, "calibration_curve rejects n_bins < 2");

    // ------------------------------------------------------------------
    // 2. losses: hamming, jaccard, hinge, gamma deviance
    // ------------------------------------------------------------------
    check_near(hamming_loss(list(1.0, 0.0, 1.0), list(1.0, 1.0, 1.0)),
               1.0 / 3.0, 1.0e-12, "hamming_loss exact");
    check_near(jaccard_score(list(1.0, 0.0, 1.0, 1.0), list(1.0, 1.0, 1.0, 0.0)),
               0.5, 1.0e-12, "jaccard binary = TP/(TP+FP+FN)");
    check_near(jaccard_score(list(1.0, 0.0, 1.0, 1.0), list(1.0, 1.0, 1.0, 0.0), "macro"),
               0.25, 1.0e-12, "jaccard macro averages per class");
    check_near(hinge_loss(list(0.0, 1.0, 1.0, 0.0), list(-0.5, 0.8, 0.9, -0.2)),
               0.4, 1.0e-12, "hinge_loss = mean max(0, 1 - y*m)");
    check_near(mean_gamma_deviance(list(2.0, 2.0, 2.0), list(2.0, 2.0, 2.0)),
               0.0, 1.0e-12, "gamma deviance is zero on perfect prediction");
    check(mean_gamma_deviance(list(1.0, 2.0, 4.0), list(1.1, 1.9, 3.8)) > 0.0,
          "gamma deviance is positive off-perfect");

    // ------------------------------------------------------------------
    // 3. pairwise surface
    // ------------------------------------------------------------------
    let A = u.from_rows(list(list(1.0, 0.0), list(0.0, 1.0), list(2.0, 0.0)), 2);
    let B = u.from_rows(list(list(1.0, 0.0), list(0.0, 2.0), list(1.0, 1.0)), 2);
    let S = cosine_similarity(A, B);
    check_near(S.data[0], 1.0, 1.0e-12, "cosine_similarity of identical rows is 1");
    check_near(S.data[1], 0.0, 1.0e-12, "cosine_similarity of orthogonal rows is 0");
    let pd = paired_distances(A, B);
    check_near(pd[0], 0.0, 1.0e-12, "paired euclidean distance of identical rows is 0");
    check_near(pd[2], 1.4142135623730951, 1.0e-12, "paired euclidean distance exact");
    let pdm = paired_distances(A, B, "manhattan");
    check_near(pdm[2], 2.0, 1.0e-12, "paired manhattan distance exact");

    // ------------------------------------------------------------------
    // 4. splitter classes
    // ------------------------------------------------------------------
    let d = reg_data(120, 3, 7);
    let X = d["X"];
    let y = d["y"];
    let tsf = TimeSeriesSplit(4);
    let folds = tsf.split(120);
    check(len(folds) == 4, "TimeSeriesSplit yields n_splits folds");
    let f = 0;
    while f < len(folds) {
        let tr = folds[f]["train_index"];
        let te = folds[f]["test_index"];
        check(len(te) > 0, "TimeSeriesSplit fold has test rows");
        check(tr[len(tr) - 1] < te[0],
              "TimeSeriesSplit trains strictly on the past (no leakage)");
        f += 1;
    }
    let tsc = cross_val_score(LinearRegression(), X, y, TimeSeriesSplit(3));
    check(len(tsc) == 3, "cross_val_score accepts a TimeSeriesSplit class");

    let groups = list();
    i = 0;
    while i < 120 {
        groups.push(float(int(float(i) / 12.0)));
        i += 1;
    }
    let gss = GroupShuffleSplit(2, 0.3, 42);
    let gfolds = gss.split(groups);
    check(len(gfolds) == 2, "GroupShuffleSplit yields n_splits folds");
    f = 0;
    while f < len(gfolds) {
        let te = gfolds[f]["test_index"];
        let tr = gfolds[f]["train_index"];
        // no group on both sides
        let seen = map();
        let q = 0;
        while q < len(te) {
            seen[string(groups[te[q]])] = true;
            q += 1;
        }
        let leaked = false;
        q = 0;
        while q < len(tr) {
            if seen.has(string(groups[tr[q]])) {
                leaked = true;
            }
            q += 1;
        }
        check(not leaked, "GroupShuffleSplit keeps whole groups on one side");
        f += 1;
    }

    let c = clf_data(90, 11);
    let cgroups = list();
    i = 0;
    while i < 90 {
        cgroups.push(float(int(float(i) / 9.0)));
        i += 1;
    }
    let sgf = StratifiedGroupKFold(3);
    let sfolds = sgf.split(stratified_group_rows(c["y"], cgroups));
    check(len(sfolds) == 3, "StratifiedGroupKFold yields n_splits folds");
    f = 0;
    while f < len(sfolds) {
        check(len(sfolds[f]["test_index"]) > 0,
              "StratifiedGroupKFold has no empty fold");
        f += 1;
    }

    // ------------------------------------------------------------------
    // 5. cross_val_predict with method=
    // ------------------------------------------------------------------
    let P = cross_val_predict(LogisticRegression(), c["X"], c["y"], 3, "predict_proba");
    check(P.shape[0] == 90 and P.shape[1] == 2,
          "OOF proba has shape (n, n_classes)");
    i = 0;
    while i < 90 {
        check_near(P.data[i * 2] + P.data[i * 2 + 1], 1.0, 1.0e-9,
                   "OOF proba rows sum to 1");
        i += 1;
    }
    let pred1 = cross_val_predict(LinearRegression(), X, y, 3);
    check(pred1.shape[0] == 120, "cross_val_predict default method still 1-D");

    // ------------------------------------------------------------------
    // 6. permutation_test_score
    // ------------------------------------------------------------------
    let pt = permutation_test_score(LogisticRegression(), c["X"], c["y"], 3,
                                    null, null, 20, 42);
    check(pt["pvalue"] > 0.0 and pt["pvalue"] <= 1.0, "permutation p-value in (0, 1]");
    check(pt["score"] > pt["null_mean"],
          "real signal beats the label-shuffled null");
    check(len(pt["permutation_scores"]) == 20, "permutation_scores has n_permutations entries");

    // ------------------------------------------------------------------
    // 7. search hygiene: best_index_ and refit_time_
    // ------------------------------------------------------------------
    let grid = ms.grid_combinations(map("alpha", list(0.1, 1.0, 10.0)));
    check(len(grid) == 3, "grid_combinations sanity (3 candidates)");
    let srch = GridSearchCV(Ridge(1.0, true), map("alpha", list(0.1, 1.0, 10.0)), 3);
    srch.fit(X, y);
    check(srch.best_index_ >= 0 and srch.best_index_ < 3,
          "best_index_ points at a real candidate");
    let winner = ms.grid_combinations(map("alpha", list(0.1, 1.0, 10.0)))[srch.best_index_];
    check(float(winner["alpha"]) == float(srch.best_params_["alpha"]),
          "best_index_ matches best_params_");
    check(srch.refit_time_ >= 0.0, "refit_time_ recorded");

    // ------------------------------------------------------------------
    // 8. RidgeCV
    // ------------------------------------------------------------------
    let rcv = RidgeCV(null, true, 5, 42);
    rcv.fit(X, y);
    check_near(rcv.coef_[0], 2.0, 0.05, "RidgeCV recovers the plane coef x0");
    check_near(rcv.coef_[1], -1.0, 0.05, "RidgeCV recovers the plane coef x1");
    check_near(rcv.score(X, y), 1.0, 0.01, "RidgeCV r2 ~ 1 on the near-noiseless plane");
    check(rcv.alpha_ > 0.0, "RidgeCV chose a positive alpha");
    check(len(rcv.cv_scores_) == 10, "RidgeCV scores every default alpha");

    // ------------------------------------------------------------------
    // 9. MultiOutputRegressor
    // ------------------------------------------------------------------
    let yrows = list();
    i = 0;
    while i < 120 {
        yrows.push(list(y.data[i], -y.data[i]));
        i += 1;
    }
    let Y = u.from_rows(yrows, 2);
    let mor = MultiOutputRegressor(Ridge(1.0, true));
    mor.fit(X, Y);
    check(mor.n_outputs_ == 2, "MultiOutputRegressor records n_outputs_");
    check(len(mor.estimators_) == 2, "MultiOutputRegressor fits one clone per output");
    check_near(mor.score(X, Y), 1.0, 0.01, "MultiOutputRegressor r2 ~ 1 per output");
    let MP = mor.predict(X);
    check(MP.shape[0] == 120 and MP.shape[1] == 2, "MultiOutput predict is (n, k)");

    // persistence round-trips are bit-identical
    pers.save_model(rcv, "_scratch/_p1_rcv.model");
    let back1 = pers.load_model("_scratch/_p1_rcv.model");
    check(back1.predict(X).data[0] == rcv.predict(X).data[0],
          "RidgeCV persistence round-trip is identical");
    pers.save_model(mor, "_scratch/_p1_mor.model");
    let back2 = pers.load_model("_scratch/_p1_mor.model");
    check(back2.predict(X).data[0] == mor.predict(X).data[0],
          "MultiOutputRegressor persistence round-trip is identical");

    // ------------------------------------------------------------------
    // 10. MiniBatchKMeans.partial_fit
    // ------------------------------------------------------------------
    let rows = list();
    let g = 0;
    while g < 3 {
        let rg = RandomState(100 + g);
        i = 0;
        while i < 60 {
            rows.push(list(float(g) * 8.0 + rg.normal() * 0.6, rg.normal() * 0.6));
            i += 1;
        }
        g += 1;
    }
    let BX = u.from_rows(rows, 2);
    let order = list();
    i = 0;
    while i < 180 {
        order.push(i);
        i += 1;
    }
    let shuf = RandomState(9).shuffle(order);
    let km = MiniBatchKMeans(3, 100, 30, 1.0e-4, 3, "k-means++", 42);
    let s = 0;
    while s < 6 {
        let idx = list();
        let q = 0;
        while q < 30 {
            idx.push(shuf[s * 30 + q]);
            q += 1;
        }
        km.partial_fit(u.take_rows(BX, idx));
        s += 1;
    }
    check(km.n_iter_ == 6, "partial_fit counts its calls");
    let lab = km.predict(BX);
    let counts = list(0, 0, 0);
    i = 0;
    while i < 180 {
        counts[int(lab.data[i])] += 1;
        i += 1;
    }
    check(counts[0] == 60 and counts[1] == 60 and counts[2] == 60,
          "streamed mini-batch k-means recovers the three blobs");
    // second stream continues from the current centres
    let km2b = MiniBatchKMeans(3, 100, 30, 1.0e-4, 3, "k-means++", 42);
    km2b.partial_fit(u.take_rows(BX, list(0, 1, 2, 3, 4, 60, 61, 62, 63, 64, 120, 121, 122, 123, 124)));
    check(km2b.is_fitted(), "one partial_fit call already fits");
    check(km2b.predict(BX).shape[0] == 180, "predict works after partial_fit");

    print("done");
}
