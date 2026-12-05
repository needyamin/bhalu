// t_frame.mt — a landlord DataFrame flows into bhalu with its names attached.
//
// Before this, every estimator took an NDArray only, and ColumnTransformer
// needed `feature_names=` passed by hand. Now a frame goes in directly: the
// matrix comes from the frame, the names come from the frame, and string
// selectors resolve against them.
import "landlord/lib" as ll;
import { StandardScaler } from "src/preprocessing";
import { ColumnTransformer, Pipeline } from "src/pipeline";
import { LinearRegression } from "src/regression";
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

    print("done");
}
