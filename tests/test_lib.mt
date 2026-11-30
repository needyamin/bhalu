import "src/lib" as ml;
import { NDArray } from "landlord/core";
import { StandardScaler } from "src/preprocessing";
import { Ridge } from "src/regression";

fn round(v: float, nd: int) -> float {
    let f = ml.pow_scalar(10.0, float(nd));
    return float(int(v * f + 0.5)) / f;
}

fn main() {
    print("ML_VERSION=" + ml.ML_VERSION + " MODEL_MAGIC=" + ml.MODEL_MAGIC + " FORMAT=" + string(ml.FORMAT_VERSION));
    let rows = list();
    let ys = list();
    let rng = ml.random_state(5);
    let i = 0;
    while i < 40 {
        let a = rng.normal();
        let b = rng.normal();
        rows.push(list(a, b));
        ys.push(3.0 * a + b);
        i += 1;
    }
    let X = ml.from_rows(rows, 2);
    let y = ml.from_list(ys);
    let sc = StandardScaler();
    let Xs = sc.fit_transform(X);
    let m = Ridge(1.0, true);
    m.fit(Xs, y);
    print("r2=" + string(round(ml.r2_score(y, m.predict(Xs)), 6)));
    print("mse=" + string(round(ml.mean_squared_error(y, m.predict(Xs)), 8)));
    print("euclidean=" + string(ml.euclidean(list(0.0, 0.0), list(3.0, 4.0))));
    print("kfold folds=" + string(len(ml.kfold_indices(40, 5, true, rng))));
    let sp = ml.train_test_split(X, y, 0.25, true, 3);
    print("split sizes=" + string(sp["X_train"].shape) + " " + string(sp["X_test"].shape));
}
