// examples/19_frame_pipeline.mt — landlord DataFrames as first-class input.
//
//   spid3r run examples/19_frame_pipeline.mt
//
// Before B1, every bhalu estimator consumed a bare NDArray and column names
// had to be passed by hand wherever they mattered. Now a landlord DataFrame
// can go straight into a Pipeline: the matrix is built from `col_names`
// order, the names travel with it, and string selectors resolve without the
// caller naming anything.
//
// This example shows the whole path:
//   Frame -> ColumnTransformer (string selectors) -> Pipeline -> predict
//   pipeline.get_feature_names_out() derived from the frame, not synthesised
//   those names labelling feature_importance on the fitted forest
//   a new Frame with the same columns going through the fitted pipeline

import "landlord/lib" as ll;
import { ColumnTransformer, Pipeline } from "src/pipeline";
import { StandardScaler } from "src/preprocessing";
import { RandomForestRegressor } from "src/regression";
import { feature_importance } from "src/explain";

fn main() {
    println("=== Frame -> Pipeline ===");

    // A named table. `dataframe` takes a map of column name -> list of values.
    let df = ll.dataframe(map(
        "age",    list(21.0, 34.0, 45.0, 52.0, 23.0, 61.0),
        "income", list(1800.0, 3200.0, 4100.0, 5200.0, 1900.0, 6100.0),
        "score",  list(0.2, 0.4, 0.6, 0.8, 0.25, 0.95)
    ));
    let y = ll.array(list(0.1, 0.3, 0.55, 0.75, 0.2, 0.9), null);
    println("columns: " + string(df.col_names));

    // String selectors resolve against the frame; no feature_names= is needed
    // and no positional index has to be kept in sync with the table.
    let ct = ColumnTransformer(list(
        map("name", "scale", "est", StandardScaler(),
            "columns", list("age", "income"))
    ), "passthrough");   // the remaining column ("score") passes through

    let pipe = Pipeline(list(
        map("name", "cols", "est", ct),
        map("name", "model", "est", RandomForestRegressor(8, 3, 2, 1,
            "sqrt", true, "squared_error", false, 42, false))
    ));

    // The frame reaches the first step intact, which is what lets the
    // ColumnTransformer read its column names. Every later step sees arrays.
    pipe.fit(df, y);
    let pred = pipe.predict(df);
    println("predicted " + string(pred.shape[0]) + " rows from a " +
            string(df.row_count()) + "-row training frame");
    println("train R2: " + string(pipe.score(df, y)));

    // Output names come from the frame: the selector's names are prefixed by
    // the step, the passthrough column keeps its own name.
    let names = pipe.get_feature_names_out();
    println("pipeline output names: " + string(names));

    // The forest was fitted on the transformer's output, so it knows no names
    // of its own — the pipeline supplies them. This is the intended pairing:
    // derive once from the frame, label everything downstream with it.
    let fi = feature_importance(pipe.final_estimator(), names);
    let k = 0;
    while k < len(fi) {
        println("  importance " + fi[k]["feature"] + " = " +
                string(fi[k]["importance"]));
        k += 1;
    }

    // A second frame with the same names flows through the fitted mapping.
    let fresh = ll.dataframe(map(
        "age",    list(30.0, 55.0),
        "income", list(2500.0, 5800.0),
        "score",  list(0.45, 0.85)
    ));
    println("new frame predictions: " + string(pipe.predict(fresh).to_list()));

    println("done");
}
