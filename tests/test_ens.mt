// t_ens.mt — smoke test for the ensemble combiners.
import "landlord/lib" as ll;
import "src/utils" as u;
import { RandomState } from "src/utils";
import "src/core" as core;
import { BaseEstimator, BaseClassifier, BaseRegressor } from "src/core";
import "src/regression" as R;
import { LinearRegression, Ridge, DecisionTreeRegressor, KNeighborsRegressor,
         RandomForestRegressor, ExtraTreesRegressor,
         GradientBoostingRegressor } from "src/regression";
import "src/classification" as C;
import { LogisticRegression, DecisionTreeClassifier, KNeighborsClassifier,
         RandomForestClassifier, GradientBoostingClassifier } from "src/classification";
import "src/ensemble" as E;
import { BaggingClassifier, BaggingRegressor, VotingClassifier, VotingRegressor,
         StackingClassifier, StackingRegressor, BlendingClassifier, BlendingRegressor,
         RandomSubspaceClassifier, RandomSubspaceRegressor } from "src/ensemble";
import "src/metrics" as met;

fn pad(name: string, w: int) -> string {
    let s = name;
    while len(s) < w {
        s = s + " ";
    }
    return s;
}

fn round(v: float, nd: int) -> float {
    let f = u.pow_scalar(10.0, float(nd));
    return float(int(v * f + 0.5)) / f;
}

fn need(cond: bool, msg: string) {
    if not cond {
        throw "FAIL: " + msg;
    }
}

fn main() {
    let rng = RandomState(11);
    // ---- classification data: 3 blobs
    let rows = list();
    let y = list();
    let centres = list(list(0.0, 0.0), list(5.0, 0.0), list(2.5, 5.0));
    let c = 0;
    while c < 3 {
        let i = 0;
        while i < 40 {
            rows.push(list(centres[c][0] + rng.normal(), centres[c][1] + rng.normal()));
            y.push(float(c));
            i += 1;
        }
        c += 1;
    }
    let X = u.from_rows(rows, 2);
    let Y = u.from_list(y);
    let sp = u.stratified_split_indices(y, 0.3, RandomState(5));
    let Xtr = u.take_rows(X, sp["train"]);
    let Xte = u.take_rows(X, sp["test"]);
    let ytr = take_labels(Y, sp["train"]);
    let yte = take_labels(Y, sp["test"]);
    print("clf data: train=" + string(Xtr.shape[0]) + " test=" + string(Xte.shape[0]));

    let base_clfs = list(
        list("lr", LogisticRegression(1.0, "l2", true, 300, 1.0e-6, null, "auto")),
        list("tree", DecisionTreeClassifier(8, 2, 1, null, "gini", "best", null, 3)),
        list("knn", KNeighborsClassifier(5, "uniform", "euclidean", 2.0))
    );

    let models = list();
    models.push(BaggingClassifier(DecisionTreeClassifier(8, 2, 1, null, "gini", "best", null, null), 12, 1.0, 1.0, true, false, 7));
    models.push(VotingClassifier(base_clfs, "hard", null));
    models.push(VotingClassifier(base_clfs, "soft", list(1.0, 2.0, 1.0)));
    models.push(StackingClassifier(base_clfs, null, 3, false, 7));
    models.push(StackingClassifier(base_clfs, null, 3, true, 7));
    models.push(BlendingClassifier(base_clfs, null, 0.35, 7));
    models.push(RandomSubspaceClassifier(DecisionTreeClassifier(8, 2, 1, "sqrt", "gini", "best", null, null), 12, 0.5, 7));

    let i = 0;
    while i < len(models) {
        let m = models[i];
        let t0 = now_ms();
        m.fit(Xtr, ytr);
        let dt = now_ms() - t0;
        let p = m.predict(Xte);
        let acc = met.accuracy_score(yte, p);
        print(pad(m.kind(), 30) + " acc=" + string(round(acc, 4)) + " " + string(dt) + "ms");
        i += 1;
    }

    // ---- regression data: a plane plus noise
    let rrows = list();
    let ry = list();
    let r2 = RandomState(21);
    let j = 0;
    while j < 120 {
        let a = r2.uniform(-3.0, 3.0);
        let b = r2.uniform(-3.0, 3.0);
        let cc = r2.uniform(-3.0, 3.0);
        rrows.push(list(a, b, cc));
        ry.push(2.0 * a - 1.5 * b + 0.5 * cc + 1.0 + 0.2 * r2.normal());
        j += 1;
    }
    let XR = u.from_rows(rrows, 3);
    let YR = u.from_list(ry);
    let rsp = u.split_indices(120, 0.3, true, RandomState(6));
    let RXtr = u.take_rows(XR, rsp["train"]);
    let RXte = u.take_rows(XR, rsp["test"]);
    let RYtr = take_labels(YR, rsp["train"]);
    let RYte = take_labels(YR, rsp["test"]);

    let base_regs = list(
        list("lin", LinearRegression(true)),
        list("ridge", Ridge(0.5, true)),
        list("tree", DecisionTreeRegressor(8, 2, 1, null, "squared_error", "best", 3)),
        list("knn", KNeighborsRegressor(5, "uniform", "euclidean", 2.0))
    );

    let rmodels = list();
    rmodels.push(BaggingRegressor(DecisionTreeRegressor(8, 2, 1, null, "squared_error", "best", null), 12, 1.0, 1.0, true, false, 7));
    rmodels.push(VotingRegressor(base_regs, null));
    rmodels.push(VotingRegressor(base_regs, list(2.0, 1.0, 1.0, 1.0)));
    rmodels.push(StackingRegressor(base_regs, null, 3, false, 7));
    rmodels.push(StackingRegressor(base_regs, null, 3, true, 7));
    rmodels.push(BlendingRegressor(base_regs, null, 0.35, 7));
    rmodels.push(RandomSubspaceRegressor(DecisionTreeRegressor(8, 2, 1, "sqrt", "squared_error", "best", null), 12, 0.7, 7));

    print("");
    let k = 0;
    while k < len(rmodels) {
        let m = rmodels[k];
        let t0 = now_ms();
        m.fit(RXtr, RYtr);
        let dt = now_ms() - t0;
        let p = m.predict(RXte);
        let r2v = met.r2_score(RYte, p);
        let mae = met.mean_absolute_error(RYte, p);
        print(pad(m.kind(), 30) + " r2=" + string(round(r2v, 4)) + " mae=" + string(round(mae, 3)) + " " + string(dt) + "ms");
        k += 1;
    }

    print("");
    print("--- clone / params ---");
    let bag = BaggingRegressor(DecisionTreeRegressor(6, 2, 1, null, "squared_error", "best", null), 5, 0.8, 1.0, true, false, 3);
    let cl = bag.clone();
    print("clone kind=" + cl.kind() + " n_estimators=" + string(cl.get_params()["n_estimators"]) + " fitted=" + string(cl.is_fitted()));
    cl.set_params(map("n_estimators", 7));
    print("after set_params=" + string(cl.get_params()["n_estimators"]));

    print("");
    print("--- warm_start ---");
    // shrinking n_estimators distinguishes reuse from a full rebuild
    let wrf = RandomForestRegressor(10, 4, 2, 1, "sqrt", true, "squared_error", false, 3, true);
    wrf.fit(RXtr, RYtr);
    need(len(wrf.estimators_) == 10, "warm forest built 10 trees");
    wrf.set_params(map("n_estimators", 4));
    wrf.fit(RXtr, RYtr);
    need(len(wrf.estimators_) == 10, "warm forest keeps all 10 trees on refit");
    wrf.set_params(map("warm_start", false));
    wrf.fit(RXtr, RYtr);
    need(len(wrf.estimators_) == 4, "warm_start=false rebuilds the forest");
    print("RandomForestRegressor warm_start  ok");

    let wcf = RandomForestClassifier(8, null, 2, 1, "sqrt", true, "gini", null, 3, true);
    wcf.fit(Xtr, ytr);
    need(len(wcf.estimators_) == 8, "warm classifier forest built 8 trees");
    wcf.set_params(map("n_estimators", 3));
    wcf.fit(Xtr, ytr);
    need(len(wcf.estimators_) == 8, "warm classifier forest keeps trees");
    print("RandomForestClassifier warm_start  ok");

    // growing n_estimators appends trees to the kept list
    let wet = ExtraTreesRegressor(4, null, 2, 1, "sqrt", false, 4, true);
    wet.fit(RXtr, RYtr);
    let first_nodes = len(wet.estimators_[0]["feat"]);
    wet.set_params(map("n_estimators", 7));
    wet.fit(RXtr, RYtr);
    need(len(wet.estimators_) == 7, "warm ExtraTrees grows from 4 to 7");
    need(len(wet.estimators_[0]["feat"]) == first_nodes, "warm ExtraTrees retains the first tree");
    print("ExtraTreesRegressor warm_start growth  ok");

    let wgb = GradientBoostingRegressor(8, 0.1, 3, 2, 1, 1.0, null, "squared_error", 9, true);
    wgb.fit(RXtr, RYtr);
    need(len(wgb.estimators_) == 8 and len(wgb.train_loss_) == 8, "warm GB built 8 stages");
    wgb.set_params(map("n_estimators", 5));
    wgb.fit(RXtr, RYtr);
    need(len(wgb.estimators_) == 8 and len(wgb.train_loss_) == 8, "warm GB keeps stages and losses");
    wgb.set_params(map("warm_start", false));
    wgb.fit(RXtr, RYtr);
    need(len(wgb.estimators_) == 5 and len(wgb.train_loss_) == 5, "warm_start=false resets GB");
    print("GradientBoostingRegressor warm_start  ok");

    let wgc = GradientBoostingClassifier(8, 0.1, 3, 2, 1, 1.0, null, 9, true);
    wgc.fit(Xtr, ytr);
    wgc.set_params(map("n_estimators", 4));
    wgc.fit(Xtr, ytr);
    need(len(wgc.estimators_) == 8, "warm GB classifier keeps rounds");
    need(len(wgc.init_scores_) == len(wgc.classes_), "warm GB classifier keeps init scores");
    print("GradientBoostingClassifier warm_start  ok");

    let wbag = BaggingRegressor(DecisionTreeRegressor(6, 2, 1, null, "squared_error", "best", null), 8, 1.0, 1.0, true, false, 5, true);
    wbag.fit(RXtr, RYtr);
    need(len(wbag.estimators_) == 8, "warm bagging built 8 learners");
    wbag.set_params(map("n_estimators", 3));
    wbag.fit(RXtr, RYtr);
    need(len(wbag.estimators_) == 8 and len(wbag.estimator_names_) == 8 and len(wbag.estimators_features_) == 8, "warm bagging keeps learners and parallel lists");
    wbag.set_params(map("warm_start", false));
    wbag.fit(RXtr, RYtr);
    need(len(wbag.estimators_) == 3, "warm_start=false resets bagging");
    print("BaggingRegressor warm_start  ok");

    let wbc = BaggingClassifier(DecisionTreeClassifier(6, 2, 1, null, "gini", "best", null, null), 8, 1.0, 1.0, true, false, 5, true);
    wbc.fit(Xtr, ytr);
    wbc.set_params(map("n_estimators", 3));
    wbc.fit(Xtr, ytr);
    need(len(wbc.estimators_) == 8, "warm bagging classifier keeps learners");
    print("BaggingClassifier warm_start  ok");

    print("done");
}

fn take_labels(Y, idx: list) -> list {
    let out = list();
    let i = 0;
    while i < len(idx) {
        out.push(Y.data[idx[i]]);
        i += 1;
    }
    return u.from_list(out);
}
