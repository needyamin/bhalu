// t_anom.mt — smoke test for the 9 outlier detectors.
import "landlord/lib" as ll;
import "src/utils" as u;
import { RandomState } from "src/utils";
import "src/core" as core;
import { BaseOutlierDetector } from "src/core";
import "src/anomaly" as A;
import { IsolationForest, LocalOutlierFactor, OneClassSVM, EllipticEnvelope,
         HBOS, COPOD, ECOD, MahalanobisDetector, KNNOutlierDetector } from "src/anomaly";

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
    let rng = RandomState(41);
    // 200 normal points around the origin, 10 injected outliers far away
    let rows = list();
    let truth = list();
    let i = 0;
    while i < 200 {
        rows.push(list(rng.normal(), rng.normal()));
        truth.push(1.0);
        i += 1;
    }
    while i < 210 {
        // outliers sit on a ring of radius 6..8.7 so that *every* marginal is
        // contaminated symmetrically (a one-sided fixture would break the
        // skewness-corrected tail selection in COPOD/ECOD)
        let ang = 6.283185307179586 * float(i - 200) / 10.0;
        let rad = 6.0 + 0.3 * float(i - 200);
        rows.push(list(rad * cos(ang), rad * sin(ang)));
        truth.push(-1.0);
        i += 1;
    }
    let X = u.from_rows(rows, 2);
    let T = u.from_list(truth);
    print("data: " + string(X.shape) + " outliers=10");

    let models = list();
    models.push(IsolationForest(100, 128, 0.05, 7));
    models.push(LocalOutlierFactor(20, 0.05, "euclidean"));
    models.push(OneClassSVM(0.1, "rbf", null, 3, 0.0, 1.0e-3, 300, 0.05, 7));
    models.push(EllipticEnvelope(0.05, null, 7));
    models.push(HBOS(10, 0.1, 0.05));
    models.push(COPOD(0.05));
    models.push(ECOD(0.05));
    models.push(MahalanobisDetector(true, 0.05));
    models.push(KNNOutlierDetector(5, "euclidean", 0.05));

    let k = 0;
    while k < len(models) {
        let m = models[k];
        let t0 = now_ms();
        m.fit(X);
        let dt = now_ms() - t0;
        let caught = 0;
        let total_out = 0;
        let false_pos = 0;
        let j = 0;
        while j < 210 {
            if m.labels_[j] < 0.0 {
                if T.data[j] < 0.0 {
                    caught += 1;
                } else {
                    false_pos += 1;
                }
            }
            if T.data[j] < 0.0 {
                total_out += 1;
            }
            j += 1;
        }
        let line = pad(m.kind(), 26) + " caught=" + string(caught) + "/" + string(total_out);
        line = line + " false_pos=" + string(false_pos);
        line = line + " rate=" + string(round(m.contamination_rate(), 3));
        line = line + " " + string(dt) + "ms";
        print(line);
        k += 1;
    }

    // inductive models: score new points
    print("");
    print("--- decision_function on new points ---");
    let newrows = list();
    newrows.push(list(0.0, 0.0));
    newrows.push(list(12.0, 12.0));
    let Xn = u.from_rows(newrows, 2);
    let q = 0;
    while q < len(models) {
        let m = models[q];
        try {
            let s = m.decision_function(Xn);
            print(pad(m.kind(), 26) + " normal=" + string(round(s.data[0], 3))
                + " outlier=" + string(round(s.data[1], 3)));
        } catch (e) {
            print(pad(m.kind(), 26) + " not inductive (expected)");
        }
        q += 1;
    }

    print("");
    print("--- predict labels ---");
    let p = models[0].predict(Xn);
    print("IsolationForest predict: " + string(p.data));
    let p2 = models[3].predict(Xn);
    print("EllipticEnvelope predict: " + string(p2.data));

    print("");
    print("--- comparison helper ---");
    let cmp = A.compare_detectors(list(HBOS(10, 0.1, 0.05), COPOD(0.05), ECOD(0.05)), X);
    let c = 0;
    while c < len(cmp) {
        print(pad(string(cmp[c]["name"]), 26) + " n=" + string(cmp[c]["n_outliers"])
            + " rate=" + string(round(cmp[c]["rate"], 3)));
        c += 1;
    }
    print("done");
}
