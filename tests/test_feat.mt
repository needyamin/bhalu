// t_feat.mt — smoke test for feature construction and selection.
import "landlord/lib" as ll;
import "src/utils" as u;
import { RandomState } from "src/utils";
import "src/core" as core;
import { BaseTransformer } from "src/core";
import "src/metrics" as met;
import "src/regression" as R;
import { LinearRegression, Ridge } from "src/regression";
import "src/classification" as C;
import { LogisticRegression, DecisionTreeClassifier } from "src/classification";
import "src/model_selection" as ms;
import "src/feature" as F;
import { InteractionFeatures, FeatureCrosses, FeatureExtractor,
         CategoricalTransformer, VarianceThreshold, SelectKBest,
         SelectPercentile, SelectFromModel, RFE, RFECV,
         SequentialFeatureSelector } from "src/feature";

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

fn main() {
    let rng = RandomState(31);
    // 3 informative features + 4 pure noise features
    let rows = list();
    let y = list();
    let i = 0;
    while i < 150 {
        let a = rng.normal();
        let b = rng.normal();
        let c = rng.normal();
        let n1 = rng.normal();
        let n2 = rng.normal();
        let n3 = rng.normal();
        let n4 = rng.normal();
        rows.push(list(a, b, c, n1, n2, n3, n4));
        y.push(2.0 * a - 1.5 * b + 1.0 * c + 0.2 * rng.normal());
        i += 1;
    }
    let X = u.from_rows(rows, 7);
    let Y = u.from_list(y);
    print("data: " + string(X.shape));

    // ---- constructors
    let inter = InteractionFeatures(null);
    let Xi = inter.fit_transform(X);
    print(pad("InteractionFeatures", 30) + " shape=" + string(Xi.shape)
        + " first=" + string(inter.get_feature_names_out()[0]));

    let fe = FeatureExtractor(list(0, 2, 4));
    let Xe = fe.fit_transform(X);
    print(pad("FeatureExtractor", 30) + " shape=" + string(Xe.shape));

    // ---- categorical handling
    let crows = list();
    let j = 0;
    while j < 12 {
        let cat = j % 3;
        let other = j % 2;
        crows.push(list(float(cat), float(other), float(j)));
        j += 1;
    }
    let Xc = u.from_rows(crows, 3);
    let ct = CategoricalTransformer(list(0, 1), "onehot");
    let Xch = ct.fit_transform(Xc);
    print(pad("CategoricalTransformer", 30) + " shape=" + string(Xch.shape));
    let ct2 = CategoricalTransformer(list(0), "ordinal");
    let Xco = ct2.fit_transform(Xc);
    print(pad("CategoricalTransformer ordinal", 30) + " shape=" + string(Xco.shape));

    let fx = FeatureCrosses(list(0, 1));
    let Xf = fx.fit_transform(Xc);
    print(pad("FeatureCrosses", 30) + " shape=" + string(Xf.shape));

    // ---- scores
    print("");
    let fsc = F.f_regression(X, Y);
    print(pad("f_regression", 30) + " " + string(round(fsc[0], 1))
        + "," + string(round(fsc[1], 1)) + "," + string(round(fsc[2], 1))
        + "," + string(round(fsc[3], 2)));
    let mi = F.mutual_info_regression(X, Y);
    print(pad("mutual_info_regression", 30) + " " + string(round(mi[0], 3))
        + "," + string(round(mi[1], 3)) + "," + string(round(mi[2], 3))
        + "," + string(round(mi[3], 3)));
    let vs = F.variance_scores(X);
    print(pad("variance_scores", 30) + " " + string(round(vs[0], 3)));

    // ---- selection
    print("");
    let vt = VarianceThreshold(0.5);
    let Xv = vt.fit_transform(X);
    print(pad("VarianceThreshold", 30) + " keep=" + string(Xv.shape[1]));

    let sk = SelectKBest("f_regression", 3);
    let Xk = sk.fit_transform(X, Y);
    print(pad("SelectKBest(3)", 30) + " keep=" + string(Xk.shape[1])
        + " support=" + string(sk.support_));

    let sp = SelectPercentile("f_regression", 50.0);
    let Xp = sp.fit_transform(X, Y);
    print(pad("SelectPercentile(50)", 30) + " keep=" + string(Xp.shape[1])
        + " support=" + string(sp.support_));

    let sfm = SelectFromModel(LinearRegression(true), null);
    let Xs = sfm.fit_transform(X, Y);
    print(pad("SelectFromModel", 30) + " keep=" + string(Xs.shape[1])
        + " thr=" + string(round(sfm.threshold_, 4)));

    let rfe = RFE(LinearRegression(true), 3, 1);
    let Xr = rfe.fit_transform(X, Y);
    print(pad("RFE(3)", 30) + " keep=" + string(Xr.shape[1])
        + " support=" + string(rfe.support_)
        + " ranking=" + string(rfe.ranking_));

    let rfecv = RFECV(Ridge(0.1, true), 1, 1, 3, "r2");
    let Xrc = rfecv.fit_transform(X, Y);
    print(pad("RFECV", 30) + " keep=" + string(Xrc.shape[1])
        + " support=" + string(rfecv.support_));

    let sfs = SequentialFeatureSelector(Ridge(0.1, true), 3, "forward", 3, "r2");
    let Xsf = sfs.fit_transform(X, Y);
    print(pad("SequentialFeatureSelector", 30) + " keep=" + string(Xsf.shape[1])
        + " support=" + string(sfs.support_)
        + " score=" + string(round(sfs.best_score_, 4)));

    // ---- importance
    print("");
    let model = LinearRegression(true);
    model.fit(X, Y);
    let pi = F.permutation_importance(model, X, Y, "r2", 4, 9);
    print(pad("permutation_importance", 30) + " " + string(round(pi["mean"][0], 3))
        + "," + string(round(pi["mean"][1], 3)) + "," + string(round(pi["mean"][2], 3))
        + "," + string(round(pi["mean"][3], 3))
        + " baseline=" + string(round(pi["baseline"], 3)));
    let fi = F.FeatureImportance(model, 7);
    print(pad("FeatureImportance", 30) + " top=" + string(fi[0]["feature"])
        + " (" + string(round(fi[0]["importance"], 3)) + ")"
        + " last=" + string(fi[len(fi) - 1]["feature"])
        + " (" + string(round(fi[len(fi) - 1]["importance"], 4)) + ")");

    // ---- selection actually helps a downstream model
    print("");
    let tr = ms.train_test_split(X, Y, 0.3, true, 7);
    let full = Ridge(0.1, true);
    full.fit(tr["X_train"], tr["y_train"]);
    let r_full = met.r2_score(tr["y_test"], full.predict(tr["X_test"]));
    let sel = SelectKBest("f_regression", 3);
    let Xtr_s = sel.fit_transform(tr["X_train"], tr["y_train"]);
    let Xte_s = sel.transform(tr["X_test"]);
    let red = Ridge(0.1, true);
    red.fit(Xtr_s, tr["y_train"]);
    let r_red = met.r2_score(tr["y_test"], red.predict(Xte_s));
    print(pad("r2 all 7 features", 30) + " " + string(round(r_full, 4)));
    print(pad("r2 selected 3", 30) + " " + string(round(r_red, 4)));

    print("");
    print("--- clone ---");
    let c1 = sk.clone();
    print("clone=" + c1.kind() + " k=" + string(c1.get_params()["k"]) + " fitted=" + string(c1.is_fitted()));
    print("done");
}
