// t_frame.mt — a landlord DataFrame flows into bhalu with its names attached.
//
// Before this, every estimator took an NDArray only, and ColumnTransformer
// needed `feature_names=` passed by hand. Now a frame goes in directly: the
// matrix comes from the frame, the names come from the frame, and string
// selectors resolve against them.
import "landlord/lib" as ll;
import { StandardScaler, OneHotEncoder } from "src/preprocessing";
import { ColumnTransformer, Pipeline, check_steps } from "src/pipeline";
import { LinearRegression, RandomForestRegressor } from "src/regression";
import { feature_importance, permutation_importance } from "src/explain";
import "src/core" as core;

fn need(cond: bool, msg: string) {
    if not cond {
        throw "FAIL: " + msg;
    }
}

fn main() {
    // three named numeric columns, six rows
    let df = ll.dataframe(map(
        "age",    list(21.0, 34.0, 45.0, 52.0, 23.0, 61.0),
        "income", list(1800.0, 3200.0, 4100.0, 5200.0, 1900.0, 6100.0),
        "score",  list(0.2, 0.4, 0.6, 0.8, 0.25, 0.95)
    ));

    // ---- every estimator accepts a frame where it expected an NDArray -------
    let sc = StandardScaler();
    sc.fit(df);
    let Z = sc.transform(df);
    need(Z.shape[0] == 6 and Z.shape[1] == 3, "frame -> StandardScaler shape");
    // a standardized column has mean ~0
    let mean0 = 0.0;
    let r = 0;
    while r < 6 {
        mean0 += Z.data[r * 3];
        r += 1;
    }
    mean0 /= 6.0;
    need(mean0 < 1.0e-9 and mean0 > -1.0e-9, "frame -> StandardScaler standardises");
    print("frame -> StandardScaler  ok  shape=" + ll.shape_str(Z.shape));

    // ---- string selectors resolve against the frame's own column names -----
    // no feature_names argument is passed: the names come from the frame
    let ct = ColumnTransformer(list(
        map("name", "scale", "est", StandardScaler(), "columns", list("age", "income"))
    ), "drop");
    ct.fit(df);
    need(len(ct.feature_names_in_) == 3, "feature_names_in_ has one entry per column");
    need(ct.feature_names_in_[0] == "age" and ct.feature_names_in_[1] == "income"
         and ct.feature_names_in_[2] == "score", "feature_names_in_ comes from the frame");
    let T = ct.transform(df);
    need(T.shape[0] == 6 and T.shape[1] == 2, "name selectors picked 2 of 3 columns");
    print("frame -> ColumnTransformer  ok  names=" + string(ct.feature_names_in_));

    // transform on a second frame with the same columns keeps the mapping
    let df2 = ll.dataframe(map(
        "age",    list(30.0),
        "income", list(2000.0),
        "score",  list(0.5)
    ));
    let T2 = ct.transform(df2);
    need(T2.shape[1] == 2, "second frame reuses the fitted column mapping");
    print("second frame -> fitted ColumnTransformer  ok");

    // ---- a non-numeric column is rejected with the column named -------------
    let bad = ll.dataframe(map(
        "a",    list(1.0, 2.0, 3.0),
        "city", list("x", "y", "z")
    ));
    let threw = false;
    let msg = "";
    try {
        StandardScaler().fit(bad);
    } catch (e) {
        threw = true;
        msg = string(e);
    }
    need(threw, "non-numeric column is rejected");
    let parts = msg.split("'");
    need(len(parts) >= 2 and parts[1] == "city",
         "the error names the offending column, got: " + msg);
    print("non-numeric column rejected  ok  '" + msg + "'");

    // ---- end to end: frame -> Pipeline -> prediction ------------------------
    let ys = list(1.0, 2.0, 3.0, 4.0, 5.0, 6.0);
    let steps = list();
    steps.push(map("name", "scale", "est", StandardScaler()));
    steps.push(map("name", "model", "est", LinearRegression()));
    let pipe = Pipeline(steps);
    pipe.fit(df, ys);
    let pred = pipe.predict(df);
    need(pred.shape[0] == 6, "frame -> Pipeline -> predict shape");
    print("frame -> Pipeline -> predict  ok  shape=" + ll.shape_str(pred.shape));

    // a frame without its target column predicts on new rows
    let Xnew = ll.dataframe(map(
        "age",    list(40.0),
        "income", list(3000.0),
        "score",  list(0.5)
    ));
    let p1 = pipe.predict(Xnew);
    need(p1.shape[0] == 1, "frame -> fitted Pipeline -> predict on new rows");
    print("new frame -> fitted Pipeline  ok  pred=" + string(p1.data[0]));

    // ---- fitted models remember the frame's column names -------------------
    let rf = RandomForestRegressor(8, null, 2, 1, "sqrt", true, "squared_error", false, 42);
    rf.fit(df, ys);
    need(rf.feature_names_in_ != null and len(rf.feature_names_in_) == 3,
         "forest fitted from a frame stores feature_names_in_");
    need(rf.feature_names_in_[0] == "age" and rf.feature_names_in_[1] == "income"
         and rf.feature_names_in_[2] == "score", "stored names follow col_names order");
    print("frame -> RandomForestRegressor.names  ok  " + string(rf.feature_names_in_));

    let fi = feature_importance(rf);
    need(len(fi) == 3, "feature_importance returns one row per column");
    let used_stored = true;
    let i = 0;
    while i < len(fi) {
        let nm = fi[i]["feature"];
        if nm == "f0" or nm == "f1" or nm == "f2" {
            used_stored = false;
        }
        i += 1;
    }
    need(used_stored, "feature_importance falls back to the model's stored names");
    print("feature_importance fallback  ok  top=" + fi[0]["feature"]);

    let fi2 = feature_importance(rf, list("u", "v", "w"));
    need(len(fi2) == 3 and fi2[0]["feature"] != fi[0]["feature"],
         "explicit feature_names overrides stored names");
    print("feature_importance explicit override  ok  top=" + fi2[0]["feature"]);

    let pi = permutation_importance(rf, df, ys, null, 2, 42);
    need(pi["feature_names"][0] == "age" and pi["feature_names"][2] == "score",
         "permutation_importance uses stored names when none are given");
    let pi2 = permutation_importance(rf, df, ys, null, 2, 42, list("x", "y", "z"));
    need(pi2["feature_names"][0] == "x",
         "explicit feature_names wins for permutation_importance");
    print("permutation_importance fallback/override  ok");

    // an anonymous array keeps null names and the f0..f2 defaults
    let rf2 = RandomForestRegressor(4, null, 2, 1, "sqrt", true, "squared_error", false, 7);
    rf2.fit(list(list(1.0, 2.0), list(2.0, 3.0), list(3.0, 4.0), list(4.0, 5.0)),
            list(1.0, 2.0, 3.0, 4.0));
    need(rf2.feature_names_in_ == null, "NDArray fit leaves feature_names_in_ null");
    let fi3 = feature_importance(rf2);
    need(fi3[0]["feature"] == "f0" or fi3[0]["feature"] == "f1" or fi3[0]["feature"] == "f2",
         "anonymous fit keeps default importance names");
    print("NDArray fit -> null names  ok");

    // ---- string selectors survive a Pipeline around them -------------------
    // The first step needs the column names to resolve `list("age", "income")`,
    // so the pipeline has to hand it the caller's frame, not the normalised
    // matrix it builds for the later steps.
    let df3 = ll.dataframe(map(
        "age",    list(21.0, 34.0, 45.0, 52.0, 23.0, 61.0),
        "income", list(1800.0, 3200.0, 4100.0, 5200.0, 1900.0, 6100.0),
        "bucket", list(0.0, 1.0, 2.0, 0.0, 1.0, 2.0)
    ));
    let ct3 = ColumnTransformer(list(
        map("name", "scale",  "est", StandardScaler(),  "columns", list("age", "income")),
        map("name", "onehot", "est", OneHotEncoder(),   "columns", list("bucket"))
    ), "passthrough");
    let pipe3 = Pipeline(list(
        map("name", "cols",  "est", ct3),
        map("name", "model", "est", LinearRegression())
    ));
    pipe3.fit(df3, ys);
    let pred3 = pipe3.predict(df3);
    need(pred3.shape[0] == 6, "string selectors inside a Pipeline resolve against the frame");
    print("frame -> Pipeline(ColumnTransformer, string selectors)  ok");

    // ---- the pipeline derives its output names from the frame --------------
    let names3 = pipe3.get_feature_names_out();
    need(len(names3) == 5, "one output name per column, got " + string(names3));
    need(names3[0] == "scale__age" and names3[1] == "scale__income",
         "a scaler's names are the frame's columns, got " + string(names3));
    need(names3[2] == "onehot__bucket_0",
         "an encoder's names are its input feature plus the category, got " + string(names3));
    print("Pipeline.get_feature_names_out  ok  " + string(names3));

    // a pipeline with no transformer step reports the names it was fitted with
    let pipe4 = Pipeline(list(map("name", "model", "est", LinearRegression())));
    pipe4.fit(df, ys);
    need(pipe4.get_feature_names_out()[0] == "age",
         "an estimator-only pipeline reports the frame's names");
    print("estimator-only Pipeline names  ok");

    // ---- a text column names its real remedy -------------------------------
    // The message must not point at OrdinalEncoder/OneHotEncoder: those take
    // floats, so a reader who follows that advice loops straight back here.
    let text_err = "";
    try {
        pipe3.fit(ll.dataframe(map(
            "age",  list(1.0, 2.0, 3.0),
            "city", list("a", "b", "c")
        )), list(1.0, 2.0, 3.0));
    } catch (e) {
        text_err = string(e);
    }
    need(text_err.contains("float codes"),
         "the text-column error says how to fix it, got: " + text_err);
    need(not text_err.contains("OneHotEncoder"),
         "the text-column error does not recommend a float-only encoder, got: " + text_err);
    print("text-column error is actionable  ok");

    // ---- a pair-style step list fails with a usable message ----------------
    // sklearn users write [["scale", StandardScaler()], ...]; that must not
    // surface as "unknown method 'has' on list" from inside check_steps.
    let pair_err = "";
    try {
        check_steps(list(list("scale", StandardScaler())), "Pipeline");
    } catch (e) {
        pair_err = string(e);
    }
    need(pair_err.contains("must be a map"),
         "a pair-style step list explains the expected shape, got: " + pair_err);
    need(not pair_err.contains("unknown method"),
         "a pair-style step list does not leak an internal error, got: " + pair_err);
    print("pair-style step list rejected  ok  '" + pair_err + "'");

    print("done");
}
