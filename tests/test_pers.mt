// t_pers.mt — smoke test for src/persistence.mt
import "landlord/lib" as ll;
import { NDArray } from "landlord/core";
import "src/utils" as u;
import { RandomState } from "src/utils";
import "src/core" as core;
import "src/preprocessing" as pp;
import { StandardScaler, OneHotEncoder, SimpleImputer, PolynomialFeatures,
         FunctionTransformer } from "src/preprocessing";
import "src/regression" as reg;
import { Ridge, DecisionTreeRegressor, RandomForestRegressor, LinearRegression } from "src/regression";
import "src/classification" as clf;
import { LogisticRegression, RandomForestClassifier, GaussianNB } from "src/classification";
import "src/cluster" as clu;
import { KMeans } from "src/cluster";
import "src/decomposition" as dc;
import { PCA } from "src/decomposition";
import "src/anomaly" as anom;
import { IsolationForest } from "src/anomaly";
import "src/pipeline" as pl;
import { Pipeline } from "src/pipeline";
import "src/persistence" as pers;
import { save_model, load_model, model_to_text, model_from_text, model_metadata,
         check_compatibility, inspect_model_file, verify_roundtrip, default_registry,
         hash_lines, MODEL_MAGIC, FORMAT_VERSION } from "src/persistence";

fn round(v: float, nd: int) -> float {
    let f = u.pow_scalar(10.0, float(nd));
    return float(int(v * f + 0.5)) / f;
}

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
    let rng = RandomState(31);
    let rows = list();
    let ys = list();
    let i = 0;
    while i < 150 {
        let a = rng.normal();
        let b = rng.normal();
        let c = rng.normal();
        rows.push(list(a, b, c));
        ys.push(2.0 * a - b + 0.5 * c + rng.normal() * 0.05);
        i += 1;
    }
    let X = u.from_rows(rows, 3);
    let y = u.from_list(ys);

    print("registry size: " + string(len(default_registry().keys())));

    // ------------------------------------------------------- simple estimator
    let sc = StandardScaler();
    sc.fit(X);
    let text = model_to_text(sc, map("note", "standardised\nwith a newline"));
    print("text bytes: " + string(len(text)));
    let lines = text.split("\n");
    print("header: " + lines[0] + " | " + lines[1] + " | " + lines[5]);
    let back = model_from_text(text);
    print("restored kind: " + back.kind() + " fitted=" + string(back.is_fitted()));
    print("restored meta: " + string(back.get_metadata()["note"]));
    let d1 = sc.transform(X).data[0];
    let d2 = back.transform(X).data[0];
    print("transform identical: " + string(d1 == d2) + " (" + string(round(d1, 6)) + ")");

    // ------------------------------------------------------------ on disk
    let info = save_model(sc, "m_scaler.model", map("note", "saved to disk", "rows", 150));
    print("saved: bytes=" + string(info["bytes"]) + " checksum=" + string(info["checksum"]) +
          " kind=" + info["kind"]);
    let loaded = load_model("m_scaler.model");
    print("loaded transform eq: " + string(loaded.transform(X).data[5] == sc.transform(X).data[5]));
    let md = model_metadata("m_scaler.model");
    print("metadata: format=" + md["format_version"] + " ml=" + md["ml_version"] +
          " kind=" + md["kind"]);
    let cc = check_compatibility("m_scaler.model");
    print("compat: ok=" + string(cc["ok"]) + " reason=" + cc["reason"]);
    let ins = inspect_model_file("m_scaler.model");
    print("inspect kind: " + ins["kind"] + " fitted=" + string(ins["fitted"]));
    print("inspect note: " + string(ins["meta"]["note"]) + " rows=" + string(ins["meta"]["rows"]));
    print("inspect params: " + string(len(ins["params"].keys())));

    // ------------------------------------------------------- regressors
    let models = list();
    let ridge = Ridge(0.5, true);
    ridge.fit(X, y);
    models.push(ridge);
    let dt = DecisionTreeRegressor(5, 4, 2, null, "squared_error", "best", 3);
    dt.fit(X, y);
    models.push(dt);
    let rf = RandomForestRegressor(12, null, 3, 1, null, "squared_error", "best", null, 5);
    rf.fit(X, y);
    models.push(rf);
    let pca = PCA(2);
    pca.fit(X);
    models.push(pca);
    let km = KMeans(3, 40, 1.0e-4, 3, "k-means++", 2);
    km.fit(X);
    models.push(km);

    let k = 0;
    while k < len(models) {
        let m = models[k];
        let vr = verify_roundtrip(m, X, "m_rt.model");
        print("roundtrip " + m.kind() + ": n=" + string(vr["n"]) +
              " maxdiff=" + string(vr["max_abs_diff"]) + " identical=" + string(vr["identical"]));
        k += 1;
    }

    // ------------------------------------------------------- classifier
    let crows = list();
    let cys = list();
    let j = 0;
    while j < 180 {
        let lab = j % 3;
        crows.push(list(float(lab) * 3.0 + rng.normal() * 0.5, rng.normal() * 0.5));
        cys.push(float(lab));
        j += 1;
    }
    let CX = u.from_rows(crows, 2);
    let cy = u.from_list(cys);
    let lr = LogisticRegression(1.0, "l2", true, 400, 1.0e-6, null, "auto");
    lr.fit(CX, cy);
    let lrtext = model_to_text(lr);
    let lr2 = model_from_text(lrtext);
    let pa = lr.predict_proba(CX);
    let pb = lr2.predict_proba(CX);
    print("clf proba eq: " + string(pa.data[0] == pb.data[0]) +
          " classes=" + string(lr2.classes_));

    let nb = GaussianNB();
    nb.fit(CX, cy);
    let nb2 = model_from_text(model_to_text(nb));
    print("gaussianNB pred eq: " + string(nb.predict(CX).data[10] == nb2.predict(CX).data[10]));

    // -------------------------------------------------------- pipeline
    let steps = list();
    steps.push(map("name", "poly", "est", PolynomialFeatures(2, true)));
    steps.push(map("name", "scale", "est", StandardScaler()));
    steps.push(map("name", "model", "est", Ridge(1.0, true)));
    let pipe = Pipeline(steps);
    pipe.fit(X, y);
    let ptext = model_to_text(pipe, map("project", "persistence test"));
    save_model(pipe, "m_pipe.model");
    let pipe2 = load_model("m_pipe.model");
    print("pipeline restored: " + pipe2.describe());
    print("pipeline pred eq: " + string(pipe.predict(X).data[3] == pipe2.predict(X).data[3]));
    print("pipeline steps fitted: " + string(pipe2.step("scale").is_fitted()) +
          " " + string(pipe2.step("model").is_fitted()));
    print("pipeline r2 eq: " + string(round(pipe.score(X, y), 8) == round(pipe2.score(X, y), 8)));

    // a transformer-only pipeline
    let tsteps = list();
    tsteps.push(map("name", "scale", "est", StandardScaler()));
    tsteps.push(map("name", "pca", "est", PCA(2)));
    let tpipe = Pipeline(tsteps);
    tpipe.fit(X);
    save_model(tpipe, "m_tpipe.model");
    let tpipe2 = load_model("m_tpipe.model");
    print("transformer pipeline out eq: " +
          string(tpipe.transform(X).data[1] == tpipe2.transform(X).data[1]));

    // ------------------------------------------------------------- anomaly
    let iso = IsolationForest(60, 64, 0.1, 7);
    iso.fit(X);
    save_model(iso, "m_iso.model");
    let iso2 = load_model("m_iso.model");
    print("isolation forest score eq: " +
          string(iso.decision_function(X).data[0] == iso2.decision_function(X).data[0]));

    // ------------------------------------------------------- failure modes
    let unfitted = Ridge(1.0, true);
    try {
        model_to_text(unfitted);
        print("ERROR: unfitted saved");
    } catch (e) {
        print("unfitted rejected");
    }
    // corrupted checksum
    let good = model_to_text(sc);
    let broken = good.replace("F ", "F 9");
    try {
        model_from_text(broken);
        print("ERROR: corruption accepted");
    } catch (e) {
        print("corruption rejected");
    }
    // wrong magic
    try {
        model_from_text("hello\nworld\nx\ny\nz\nw\nM 0");
        print("ERROR: bad magic accepted");
    } catch (e) {
        print("bad magic rejected");
    }
    // unknown class needs a registry entry
    let full = default_registry();
    let tiny = map();
    tiny["StandardScaler"] = fn() { return StandardScaler(); };
    let sc2 = model_from_text(model_to_text(sc), tiny);
    print("tiny registry works: " + string(sc2.is_fitted()));
    let rtext = model_to_text(dt);
    try {
        model_from_text(rtext, tiny);
        print("ERROR: missing class accepted");
    } catch (e) {
        print("missing class rejected");
    }

    // format version guard
    let bumped = model_to_text(sc).replace("format_version 1", "format_version 99");
    try {
        model_from_text(bumped);
        print("ERROR: future format accepted");
    } catch (e) {
        print("future format rejected");
    }

    // --------------------------------------------------------- determinism
    let t1 = model_to_text(sc);
    let t2 = model_to_text(sc);
    let l1 = t1.split("\n");
    let l2 = t2.split("\n");
    // created_ms differs, so compare from the payload onwards
    let same = true;
    let q = 6;
    while q < len(l1) - 1 {
        if l1[q] != l2[q] {
            same = false;
        }
        q += 1;
    }
    print("payload deterministic: " + string(same));

    // ---- regression guards ------------------------------------------------
    // save_model must refuse a class the built-in registry cannot rebuild,
    // and must say what to do instead. Previously the file was written and
    // only failed at load time with "unknown class 'search'".
    let refused = false;
    let reason = "";
    try {
        save_model(FunctionTransformer(fn(X) { return X; }), "t_guard.model");
    } catch (e) {
        refused = true;
        reason = string(e);
    }
    check(refused, "save_model refuses a class the built-in registry cannot rebuild");
    check(reason.contains("not a persistable class"),
          "the refusal explains itself instead of writing an unloadable file");

    print("done");
}
