// t_expl.mt — smoke test for src/explain.mt
import "landlord/lib" as ll;
import { NDArray } from "landlord/core";
import "src/utils" as u;
import { RandomState } from "src/utils";
import "src/core" as core;
import "src/preprocessing" as pp;
import { StandardScaler } from "src/preprocessing";
import "src/regression" as reg;
import { LinearRegression, Ridge, DecisionTreeRegressor, RandomForestRegressor } from "src/regression";
import "src/classification" as clf;
import { LogisticRegression, RandomForestClassifier } from "src/classification";
import "src/explain" as ex;
import { feature_importance, permutation_importance, shap_values, shap_explanation,
         lime_explain, partial_dependence, ice_curves, partial_dependence_2d,
         decision_boundary_2d, feature_contribution, explain_prediction,
         model_inspection, compare_local_methods, model_values } from "src/explain";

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

fn round(v: float, nd: int) -> float {
    let f = u.pow_scalar(10.0, float(nd));
    return float(int(v * f + 0.5)) / f;
}

fn fmt(v: float) -> string {
    return string(round(v, 4));
}

fn main() {
    let rng = RandomState(23);
    // y depends on f0 and f2 only; f1 and f3 are noise
    let rows = list();
    let ys = list();
    let i = 0;
    while i < 200 {
        let a = rng.normal();
        let b = rng.normal();
        let c = rng.normal();
        let e = rng.normal();
        rows.push(list(a, b, c, e));
        ys.push(3.0 * a + 1.5 * c + rng.normal() * 0.05);
        i += 1;
    }
    let X = u.from_rows(rows, 4);
    let y = u.from_list(ys);

    // ------------------------------------------------------- linear model
    let lr = LinearRegression(true);
    lr.fit(X, y);
    print("linear coef: " + fmt(lr.coef_[0]) + " " + fmt(lr.coef_[1]) + " " +
          fmt(lr.coef_[2]) + " " + fmt(lr.coef_[3]));

    let fi = feature_importance(lr);
    print("feature_importance source=" + fi[0]["source"]);
    let k = 0;
    while k < len(fi) {
        print("  " + fi[k]["feature"] + " imp=" + fmt(fi[k]["importance"]) +
              " share=" + fmt(fi[k]["share"]));
        k += 1;
    }

    // -------------------------------------------------- permutation importance
    let pi = permutation_importance(lr, X, y, "r2", 7, 3);
    print("permutation baseline=" + fmt(pi["baseline"]));
    k = 0;
    while k < len(pi["ranked"]) {
        print("  " + pi["ranked"][k]["feature"] + " mean=" + fmt(pi["ranked"][k]["importance"]) +
              " std=" + fmt(pi["ranked"][k]["std"]));
        k += 1;
    }

    // ------------------------------------------------------------- SHAP exact
    let sv = shap_values(lr, X, null, 10, 100, 5);
    print("shap exact=" + string(sv["exact"]) + " base=" + fmt(sv["base_value"]));
    let row0 = sv["values"][0];
    print("shap row0: " + fmt(row0[0]) + " " + fmt(row0[1]) + " " + fmt(row0[2]) + " " + fmt(row0[3]));
    // efficiency check: base + sum(phi) must equal the prediction
    let pred0 = lr.predict(u.take_rows(X, list(0))).data[0];
    let ssum = sv["base_value"] + row0[0] + row0[1] + row0[2] + row0[3];
    print("efficiency: pred=" + fmt(pred0) + " base+sum=" + fmt(ssum) +
          " diff=" + fmt(abs(pred0 - ssum)));
    // SHAP's efficiency axiom, asserted rather than merely printed: the base
    // value plus every feature contribution must reproduce the prediction.
    check_near(ssum, pred0, 1.0e-9, "SHAP additivity (base + sum(phi) == prediction)");

    let sx = shap_explanation(lr, u.take_rows(X, list(0)), X, 10, 5);
    print("shap_explanation base=" + fmt(sx["base_value"]) + " pred=" + fmt(sx["prediction"]));
    k = 0;
    while k < len(sx["ranked"]) {
        print("  " + sx["ranked"][k]["feature"] + " phi=" + fmt(sx["ranked"][k]["contribution"]));
        k += 1;
    }

    // ------------------------------------------------------------------- LIME
    let lm = lime_explain(lr, u.take_rows(X, list(0)), X, 400, 0.75, 1.0, 7);
    print("lime intercept=" + fmt(lm["intercept"]) + " pred=" + fmt(lm["prediction"]) +
          " n=" + string(lm["n_samples"]));
    k = 0;
    while k < len(lm["ranked"]) {
        print("  " + lm["ranked"][k]["feature"] + " w=" + fmt(lm["ranked"][k]["contribution"]));
        k += 1;
    }

    // ---------------------------------------------------- partial dependence
    let pd = partial_dependence(lr, X, 0, 9, true, 40);
    print("pdp f0 grid: " + fmt(pd["grid"][0]) + " .. " + fmt(pd["grid"][8]));
    print("pdp f0 avg: " + fmt(pd["average"][0]) + " " + fmt(pd["average"][4]) + " " + fmt(pd["average"][8]));
    print("pdp ice shape: " + string(pd["ice"].shape));
    let slope = (pd["average"][8] - pd["average"][0]) / (pd["grid"][8] - pd["grid"][0]);
    print("pdp f0 slope ~ " + fmt(slope) + " (coef is " + fmt(lr.coef_[0]) + ")");
    let pd3 = partial_dependence(lr, X, 3, 7, false);
    let flat = pd3["average"][6] - pd3["average"][0];
    print("pdp f3 (noise) range: " + fmt(flat));

    let ice = ice_curves(lr, X, 2, 6, 20);
    print("ice shape: " + string(ice.shape));
    let pd2 = partial_dependence_2d(lr, X, 0, 2, 6);
    print("pdp2d shape: " + string(pd2["shape"]) + " cells=" + string(len(pd2["surface"])));

    // -------------------------------------------------- decision boundary
    let cres = list();
    let cys = list();
    let j = 0;
    while j < 200 {
        let lab = j % 2;
        cres.push(list(rng.normal() + 3.0 * float(lab), rng.normal()));
        cys.push(float(lab));
        j += 1;
    }
    let CX = u.from_rows(cres, 2);
    let cy = u.from_list(cys);
    let cclf = LogisticRegression(1.0, "l2", true, 400, 1.0e-6, null, "auto");
    cclf.fit(CX, cy);
    let db = decision_boundary_2d(cclf, CX, null, 12);
    print("boundary shape: " + string(db["shape"]) + " cells=" + string(len(db["labels"])));
    let ones = 0;
    let z = 0;
    while z < len(db["labels"]) {
        if db["labels"][z] > 0.5 {
            ones += 1;
        }
        z += 1;
    }
    print("boundary cells labelled 1: " + string(ones) + "/" + string(len(db["labels"])));

    // ------------------------------------------------- linear contribution
    let fc = feature_contribution(lr, u.take_rows(X, list(0)));
    print("feature_contribution intercept=" + fmt(fc["intercept"]));
    k = 0;
    while k < len(fc["ranked"]) {
        print("  " + fc["ranked"][k]["feature"] + " coef*x=" + fmt(fc["ranked"][k]["contribution"]));
        k += 1;
    }
    let fc2 = feature_contribution(cclf, u.take_rows(CX, list(0)));
    print("classifier contribution cls=" + string(fc2["class_index"]) +
          " top=" + fc2["ranked"][0]["feature"] + " " + fmt(fc2["ranked"][0]["contribution"]));

    // ------------------------------------------------- unified entry point
    let ep = explain_prediction(lr, u.take_rows(X, list(0)));
    print("explain_prediction method=" + ep["method"]);
    let ep2 = explain_prediction(cclf, u.take_rows(CX, list(0)));
    print("explain_prediction(clf) method=" + ep2["method"]);

    // --------------------------------------------------- tree model + SHAP
    let dt = DecisionTreeRegressor(4, 5, 2, null, "squared_error", "best", 5);
    dt.fit(X, y);
    let tfi = feature_importance(dt);
    print("tree importance source=" + tfi[0]["source"]);
    k = 0;
    while k < len(tfi) {
        print("  " + tfi[k]["feature"] + " imp=" + fmt(tfi[k]["importance"]) +
              " share=" + fmt(tfi[k]["share"]));
        k += 1;
    }
    let dtsv = shap_values(dt, u.take_rows(X, list(3)), X, 10, 100, 9);
    let dpred = dt.predict(u.take_rows(X, list(3))).data[0];
    let dsum = dtsv["base_value"] + dtsv["values"][0][0] + dtsv["values"][0][1] +
               dtsv["values"][0][2] + dtsv["values"][0][3];
    print("tree shap efficiency: pred=" + fmt(dpred) + " base+sum=" + fmt(dsum) +
          " diff=" + fmt(abs(dpred - dsum)));
    check_near(dsum, dpred, 1.0e-9, "tree SHAP additivity");
    let tfc = feature_contribution(dt, u.take_rows(X, list(0)));
    print("tree has no coef_ -> " + string(tfc == null));

    // ---------------------------------------------------- forest + perm
    let rf = RandomForestRegressor(20, null, 2, 1, null, "squared_error", "best", null, 5);
    rf.fit(X, y);
    let rfi = feature_importance(rf);
    print("forest importance: " + rfi[0]["feature"] + "=" + fmt(rfi[0]["importance"]) +
          " " + rfi[1]["feature"] + "=" + fmt(rfi[1]["importance"]) +
          " " + rfi[2]["feature"] + "=" + fmt(rfi[2]["importance"]) +
          " " + rfi[3]["feature"] + "=" + fmt(rfi[3]["importance"]));

    // --------------------------------------------------------- inspection
    let mi = model_inspection(rf);
    print("inspection: kind=" + mi["kind"] + " fitted=" + string(mi["fitted"]) +
          " nfeat=" + string(mi["n_features_in_"]) +
          " has_fi=" + string(mi["has_feature_importances"]) +
          " has_coef=" + string(mi["has_coef"]));
    let mi2 = model_inspection(cclf);
    print("inspection clf: classes=" + string(mi2["classes"]) +
          " has_coef=" + string(mi2["has_coef"]));

    // ------------------------------------------- approximate SHAP path
    // a 12-feature problem forces permutation sampling
    let wide_rows = list();
    let wide_y = list();
    let w = 0;
    while w < 120 {
        let vals = list();
        let c = 0;
        while c < 12 {
            vals.push(rng.normal());
            c += 1;
        }
        wide_rows.push(vals);
        wide_y.push(vals[0] * 2.0 + vals[5]);
        w += 1;
    }
    let WX = u.from_rows(wide_rows, 12);
    let Wy = u.from_list(wide_y);
    let wr = Ridge(0.5, true);
    wr.fit(WX, Wy);
    let wsv = shap_values(wr, u.take_rows(WX, list(0)), WX, 10, 30, 11);
    print("approx shap exact=" + string(wsv["exact"]) + " n_phi=" + string(len(wsv["values"][0])));
    let wsum = wsv["base_value"];
    let q = 0;
    while q < 12 {
        wsum += wsv["values"][0][q];
        q += 1;
    }
    let wpred = wr.predict(u.take_rows(WX, list(0))).data[0];
    print("approx shap efficiency: pred=" + fmt(wpred) + " base+sum=" + fmt(wsum) +
          " diff=" + fmt(abs(wpred - wsum)));

    // ------------------------------------------ compare SHAP vs LIME
    let cmp = compare_local_methods(lr, u.take_rows(X, list(0)), X, 13);
    print("compare rows=" + string(len(cmp["rows"])));
    k = 0;
    while k < len(cmp["rows"]) {
        print("  " + cmp["rows"][k]["feature"] + " shap=" + fmt(cmp["rows"][k]["shap"]) +
              " lime=" + fmt(cmp["rows"][k]["lime"]));
        k += 1;
    }

    // ------------------------------------------------------ multiclass SHAP
    let mrows = list();
    let mys = list();
    let m = 0;
    while m < 180 {
        let lab = m % 3;
        mrows.push(list(float(lab) * 4.0 + rng.normal() * 0.7, rng.normal() * 0.7));
        mys.push(float(lab));
        m += 1;
    }
    let MX = u.from_rows(mrows, 2);
    let My = u.from_list(mys);
    let mrf = RandomForestClassifier(15, null, 2, 1, null, "gini", "best", null, 4);
    mrf.fit(MX, My);
    let msv = shap_values(mrf, u.take_rows(MX, list(0)), MX, 10, 60, 17);
    print("multiclass shap exact=" + string(msv["exact"]) + " phi=" +
          fmt(msv["values"][0][0]) + " " + fmt(msv["values"][0][1]));
    let mfi = feature_importance(mrf);
    print("multiclass importance: " + mfi[0]["feature"] + "=" + fmt(mfi[0]["importance"]) +
          " " + mfi[1]["feature"] + "=" + fmt(mfi[1]["importance"]));

    print("done");
}
