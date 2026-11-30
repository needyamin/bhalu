// t_pipe.mt — smoke test for src/pipeline.mt
import "landlord/lib" as ll;
import { NDArray } from "landlord/core";
import "src/utils" as u;
import { RandomState } from "src/utils";
import "src/core" as core;
import "src/preprocessing" as pp;
import { StandardScaler, MinMaxScaler, OneHotEncoder, SimpleImputer,
         PolynomialFeatures } from "src/preprocessing";
import "src/regression" as reg;
import { LinearRegression, Ridge } from "src/regression";
import "src/classification" as clf;
import { LogisticRegression } from "src/classification";
import "src/decomposition" as dc;
import { PCA } from "src/decomposition";
import "src/model_selection" as ms;
import { train_test_split, cross_val_score, GridSearchCV } from "src/model_selection";
import "src/metrics" as met;
import "src/pipeline" as pl;
import { Pipeline, FeatureUnion, ColumnTransformer, LambdaTransformer,
         CachedTransformer, make_pipeline, make_union, make_column_transformer,
         pipeline_from_params, fit_and_evaluate, pipeline_summary,
         param_signature, value_str } from "src/pipeline";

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
    let rng = RandomState(11);
    // --- regression data: 3 informative features, one on a wildly different scale
    let rows = list();
    let ys = list();
    let i = 0;
    while i < 180 {
        let a = rng.normal();
        let b = rng.normal();
        let c = rng.normal();
        let noise = rng.normal() * 0.05;
        rows.push(list(a, b * 100.0, c, rng.normal()));
        ys.push(2.0 * a - 0.03 * b + 0.5 * c + noise);
        i += 1;
    }
    let X = u.from_rows(rows, 4);
    let y = u.from_list(ys);
    print("X=" + string(X.shape));

    // ---------------------------------------------------------------- Pipeline
    let steps = list();
    steps.push(map("name", "scale", "est", StandardScaler()));
    steps.push(map("name", "model", "est", Ridge(1.0, true)));
    let pipe = Pipeline(steps);
    print("describe: " + pipe.describe());
    print("params keys: " + string(len(pipe.get_params().keys())));
    let sp = pipe.get_params();
    print("has scale__with_mean: " + string(sp.has("scale__with_mean")));
    print("has model__alpha: " + string(sp.has("model__alpha")));

    let split = train_test_split(X, y, 0.25, true, 5);
    let Xtr = split["X_train"];
    let Xte = split["X_test"];
    let ytr = split["y_train"];
    let yte = split["y_test"];
    let rep = fit_and_evaluate(pipe, Xtr, ytr, Xte, yte);
    print("fit_and_evaluate: train=" + string(round(rep["train_score"], 4)) +
          " test=" + string(round(rep["test_score"], 4)) +
          " fit=" + string(rep["fit_ms"]) + "ms");
    print(pipeline_summary(pipe));
    print("predict[0..2]: " + string(round(pipe.predict(Xte).data[0], 4)) + " " +
          string(round(pipe.predict(Xte).data[1], 4)) + " " +
          string(round(pipe.predict(Xte).data[2], 4)));

    // nested set_params
    let upd = map("model__alpha", 100.0);
    pipe.set_params(upd);
    print("alpha after set_params: " + string(pipe.step("model").param("alpha")));
    pipe.fit(Xtr, ytr);
    print("test r2 with alpha=100: " + string(round(pipe.score(Xte, yte), 4)));

    // unknown step must throw
    let bad = map("nope__alpha", 1.0);
    try {
        pipe.set_params(bad);
        print("ERROR: unknown step accepted");
    } catch (e) {
        print("unknown step rejected: " + string(e));
    }
    // unknown param must throw
    let bad2 = map("model__nope", 1.0);
    try {
        pipe.set_params(bad2);
        print("ERROR: unknown param accepted");
    } catch (e) {
        print("unknown param rejected");
    }

    // clone independence
    let c2 = pipe.clone();
    print("clone describe: " + c2.describe());
    print("clone is_fitted: " + string(c2.is_fitted()));

    // ---------------------------------------------------------- classification
    let crows = list();
    let cys = list();
    let k = 0;
    while k < 200 {
        let lab = k % 3;
        let cx = float(lab) * 3.0;
        crows.push(list(cx + rng.normal() * 0.6, rng.normal() * 0.6 + float(lab)));
        cys.push(float(lab));
        k += 1;
    }
    let CX = u.from_rows(crows, 2);
    let cy = u.from_list(cys);
    let csteps = list();
    csteps.push(map("name", "poly", "est", PolynomialFeatures(2, true)));
    csteps.push(map("name", "scale", "est", StandardScaler()));
    csteps.push(map("name", "clf", "est", LogisticRegression(1.0, "l2", true, 500, 1.0e-6, null, "auto")));
    let cpipe = Pipeline(csteps);
    let csplit = train_test_split(CX, cy, 0.3, true, 3);
    cpipe.fit(csplit["X_train"], csplit["y_train"]);
    print("clf pipeline acc: " + string(round(cpipe.score(csplit["X_test"], csplit["y_test"]), 4)));
    let proba = cpipe.predict_proba(csplit["X_test"]);
    print("predict_proba shape: " + string(proba.shape));
    let rowsum = proba.data[0] + proba.data[1] + proba.data[2];
    print("proba row sums to " + string(round(rowsum, 6)));
    let lp = cpipe.predict_log_proba(csplit["X_test"]);
    print("log proba[0]=" + string(round(lp.data[0], 4)));

    // ------------------------------------------------------------- transformer-only
    // a well-conditioned block so that the inverse-transform error is meaningful
    let brows = list();
    let bi = 0;
    while bi < 180 {
        brows.push(list(rng.normal(), rng.normal(), rng.normal(), rng.normal()));
        bi += 1;
    }
    let BX = u.from_rows(brows, 4);
    let tsteps = list();
    tsteps.push(map("name", "scale", "est", StandardScaler()));
    tsteps.push(map("name", "pca", "est", PCA(2)));
    let tpipe = Pipeline(tsteps);
    let Z = tpipe.fit_transform(BX);
    print("transformer pipeline out: " + string(Z.shape));
    let back = tpipe.inverse_transform(Z);
    print("inverse shape: " + string(back.shape));
    let rmse = 0.0;
    let q = 0;
    while q < len(back.data) {
        let dv = back.data[q] - BX.data[q];
        rmse += dv * dv;
        q += 1;
    }
    print("inverse rmse: " + string(round(u.pow_scalar(rmse / float(len(back.data)), 0.5), 4)));
    try {
        tpipe.predict(X);
        print("ERROR: predict on transformer pipeline");
    } catch (e) {
        print("predict on transformer pipeline rejected");
    }

    // --------------------------------------------------------------- caching
    let store = map();
    let s1 = list();
    s1.push(map("name", "scale", "est", StandardScaler()));
    s1.push(map("name", "poly", "est", PolynomialFeatures(3, false)));
    s1.push(map("name", "model", "est", Ridge(1.0, true)));
    let cp = Pipeline(s1, store, false);
    cp.fit(Xtr, ytr);
    let ci1 = cp.cache_info();
    print("cache after 1st fit: hits=" + string(ci1["hits"]) + " misses=" + string(ci1["misses"]) +
          " size=" + string(ci1["size"]));
    // a clone shares the store, so a second fit re-uses both cached blocks
    let cp2 = cp.clone();
    cp2.set_params(map("model__alpha", 5.0));
    cp2.fit(Xtr, ytr);
    let ci2 = cp2.cache_info();
    print("cache after clone fit: hits=" + string(ci2["hits"]) + " misses=" + string(ci2["misses"]) +
          " size=" + string(ci2["size"]));
    print("cache score: " + string(round(cp2.score(Xte, yte), 4)));
    cp2.clear_cache();
    print("cache size after clear: " + string(cp2.cache_info()["size"]));

    // ------------------------------------------------------------ validation
    let vrep = cp.validate(X);
    print("validate ok=" + string(vrep["ok"]) + " n_steps=" + string(vrep["n_steps"]));
    let empty = Pipeline(list());
    let vrep2 = empty.validate();
    print("empty pipeline ok=" + string(vrep2["ok"]) + " errors=" + string(len(vrep2["errors"])));

    // ------------------------------------------------------- FeatureUnion
    let fus = list();
    fus.push(map("name", "pca2", "est", PCA(2)));
    fus.push(map("name", "poly", "est", PolynomialFeatures(2, false)));
    let fu = FeatureUnion(fus);
    let U = fu.fit_transform(X);
    print("FeatureUnion out: " + string(U.shape) + " names=" + string(len(fu.get_feature_names_out())));
    print("FeatureUnion names[0..2]: " + fu.get_feature_names_out()[0] + " " +
          fu.get_feature_names_out()[1] + " " + fu.get_feature_names_out()[2]);
    let wts = map("pca2", 2.0);
    let fu2 = FeatureUnion(fus, wts);
    let U2 = fu2.fit_transform(X);
    print("weighted FeatureUnion out: " + string(U2.shape));
    let mu = make_union(list(StandardScaler(), MinMaxScaler()));
    print("make_union: " + mu.describe());

    // ----------------------------------------------------- ColumnTransformer
    let cspecs = list();
    cspecs.push(list("scale", StandardScaler(), list(0, 1, 2)));
    // inside a ColumnTransformer each transformer only sees its own columns
    cspecs.push(list("pass", LambdaTransformer(fn(x) { return x; }, null, "keep4"), list(3)));
    let ct = make_column_transformer(cspecs, "drop");
    let CT = ct.fit_transform(X);
    print("ColumnTransformer out: " + string(CT.shape));
    print("CT names: " + string(len(ct.get_feature_names_out())));
    let ct2 = make_column_transformer(cspecs, "passthrough");
    let CT2 = ct2.fit_transform(X);
    print("CT passthrough out: " + string(CT2.shape));

    // ------------------------------------------------- LambdaTransformer
    let lt = LambdaTransformer(fn(x) { return u.take_cols(x, list(0, 2)); }, null, "pick02");
    let L = lt.fit_transform(X);
    print("LambdaTransformer out: " + string(L.shape) + " describe=" + lt.describe());

    // -------------------------------------------------- CachedTransformer
    let cache_store = map();
    let cached = CachedTransformer(PolynomialFeatures(2, false), cache_store);
    let P1 = cached.fit_transform(X);
    let P2 = cached.transform(X);
    print("CachedTransformer out: " + string(P1.shape) + " hits=" + string(cached.hits_) +
          " misses=" + string(cached.misses_));

    // ------------------------------------------------------- make_pipeline
    let mp = make_pipeline(list(StandardScaler(), LinearRegression(true)));
    mp.fit(X, y);
    print("make_pipeline: " + mp.describe());
    print("make_pipeline score: " + string(round(mp.score(X, y), 4)));
    let mp2 = make_pipeline(list(StandardScaler(), StandardScaler(), Ridge(1.0, true)));
    print("duplicate class names: " + mp2.describe());

    // ------------------------------------------------- pipeline in a search
    let grid = map("model__alpha", list(0.01, 0.1, 1.0, 10.0));
    let search_steps = list();
    search_steps.push(map("name", "scale", "est", StandardScaler()));
    search_steps.push(map("name", "model", "est", Ridge(1.0, true)));
    let gs = GridSearchCV(Pipeline(search_steps), grid, 5, "r2", true);
    gs.fit(Xtr, ytr);
    print("GridSearchCV over pipeline: best alpha=" + string(gs.best_params_["model__alpha"]) +
          " score=" + string(round(gs.best_score_, 4)));
    let best = gs.best_estimator_;
    print("best estimator: " + best.describe());
    print("best estimator test r2: " + string(round(best.score(Xte, yte), 4)));

    // ------------------------------------------------------- serialization
    let desc = pipe.to_params();
    print("to_params steps: " + string(len(desc["steps"])) + " class=" + desc["class"]);
    print("step0 class=" + desc["steps"][0]["class"] + " step1 class=" + desc["steps"][1]["class"]);
    let reg2 = map();
    reg2["StandardScaler"] = fn() { return StandardScaler(); };
    reg2["Ridge"] = fn() { return Ridge(1.0, true); };
    let rebuilt = pipeline_from_params(desc, reg2);
    print("rebuilt: " + rebuilt.describe());
    rebuilt.fit(Xtr, ytr);
    print("rebuilt test r2: " + string(round(rebuilt.score(Xte, yte), 4)));
    try {
        pipeline_from_params(desc, map());
        print("ERROR: unknown class accepted");
    } catch (e) {
        print("unknown class rejected");
    }

    // ------------------------------------------------------- value_str / signature
    print("value_str: " + value_str(map("b", 2.0, "a", list(1, "x"))));
    print("signature: " + param_signature(Ridge(0.5, false)));

    // ------------------------------------------------------- imputer pipeline
    let irows = list();
    let i2 = 0;
    while i2 < 40 {
        let a = rng.normal();
        let b = rng.normal();
        if i2 % 7 == 0 {
            a = nan();
        }
        if i2 % 11 == 0 {
            b = nan();
        }
        irows.push(list(a, b, rng.normal()));
        i2 += 1;
    }
    let IX = u.from_rows(irows, 3);
    let isteps = list();
    isteps.push(map("name", "imp", "est", SimpleImputer("mean")));
    isteps.push(map("name", "scale", "est", StandardScaler()));
    let ipipe = Pipeline(isteps);
    let IZ = ipipe.fit_transform(IX);
    let nanleft = 0;
    let q2 = 0;
    while q2 < len(IZ.data) {
        if not u.is_finite(IZ.data[q2]) {
            nanleft += 1;
        }
        q2 += 1;
    }
    print("imputer pipeline out: " + string(IZ.shape) + " non-finite left=" + string(nanleft));

    print("done");
}
