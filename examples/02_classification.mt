// examples/02_classification.mt — multiclass classification with evaluation.
//
//   spid3r run examples/02_classification.mt
//
// Demonstrates: a 3-class dataset, stratified splitting, four classifiers,
// a confusion matrix, per-class metrics and ROC-AUC on a binary sub-problem.

import "landlord/lib" as ll;
import "src/utils" as u;
import { RandomState } from "src/utils";
import "src/preprocessing" as pp;
import { StandardScaler } from "src/preprocessing";
import "src/classification" as clf;
import { LogisticRegression, KNeighborsClassifier, DecisionTreeClassifier,
         GaussianNB, SVC } from "src/classification";
import "src/metrics" as met;
import "src/model_selection" as ms;
import { stratified_split } from "src/model_selection";

fn main() {
    // ---- 1. three overlapping Gaussian blobs on a circle
    let rng = RandomState(99);
    let rows = list();
    let ys = list();
    let c = 0;
    while c < 3 {
        let ang = 6.283185307179586 * float(c) / 3.0;
        let i = 0;
        while i < 200 {
            rows.push(list(3.0 * cos(ang) + rng.normal() * 0.9,
                           3.0 * sin(ang) + rng.normal() * 0.9));
            ys.push(float(c));
            i += 1;
        }
        c += 1;
    }
    let X = u.from_rows(rows, 2);
    let y = u.from_list(ys);
    println("dataset: " + string(X.shape) + "  classes = 3");

    // ---- 2. stratified split keeps the class balance
    let split = stratified_split(X, y, 0.3, 5);
    let Xtr = split["X_train"];
    let Xte = split["X_test"];
    let ytr = split["y_train"];
    let yte = split["y_test"];

    let scaler = StandardScaler();
    let Xtr_s = scaler.fit_transform(Xtr);
    let Xte_s = scaler.transform(Xte);

    // ---- 3. compare four classifiers
    let models = list();
    models.push(LogisticRegression(1.0, "l2", true, 500, 1.0e-7, null, "auto"));
    models.push(KNeighborsClassifier(7, "distance", "euclidean", 2.0));
    models.push(DecisionTreeClassifier(5, 5, 2, null, "gini", "best", null, 3));
    models.push(GaussianNB());

    println("");
    println(u.pad_right("model", 26) + u.pad_left("accuracy", 10) +
            u.pad_left("f1_macro", 10) + u.pad_left("log_loss", 10));
    let i = 0;
    while i < len(models) {
        let m = models[i];
        m.fit(Xtr_s, ytr);
        let pred = m.predict(Xte_s);
        let acc = met.accuracy_score(yte, pred);
        let f1 = met.f1_score(yte, pred, "macro");
        let llv = 0.0;
        try {
            llv = met.log_loss(yte, m.predict_proba(Xte_s));
        } catch (e) {
            llv = 0.0;
        }
        println(u.pad_right(m.kind(), 26) + u.pad_left(u.fmt_float(acc, 4), 10) +
                u.pad_left(u.fmt_float(f1, 4), 10) + u.pad_left(u.fmt_float(llv, 4), 10));
        i += 1;
    }

    // ---- 4. detailed report for the best model
    let best = KNeighborsClassifier(7, "distance", "euclidean", 2.0);
    best.fit(Xtr_s, ytr);
    let pred = best.predict(Xte_s);
    println("");
    println("KNeighborsClassifier — confusion matrix (rows = truth, cols = prediction)");
    let cm = met.confusion_matrix(yte, pred);
    let r = 0;
    while r < cm.shape[0] {
        let line = "  ";
        let k = 0;
        while k < cm.shape[1] {
            line += u.pad_left(string(int(cm.data[r * cm.shape[1] + k])), 6);
            k += 1;
        }
        println(line);
        r += 1;
    }
    println("");
    println("  balanced accuracy = " + u.fmt_float(met.balanced_accuracy_score(yte, pred), 4));
    println("  matthews corrcoef = " + u.fmt_float(met.matthews_corrcoef(yte, pred), 4));
    println("  cohen kappa       = " + u.fmt_float(met.cohen_kappa_score(yte, pred), 4));

    // ---- 5. one-vs-rest ROC-AUC for class 0
    let bin_true = list();
    let bin_score = list();
    let proba = best.predict_proba(Xte_s);
    let k3 = proba.shape[1];
    let j = 0;
    while j < len(yte.data) {
        if yte.data[j] == 0.0 {
            bin_true.push(1.0);
        } else {
            bin_true.push(0.0);
        }
        bin_score.push(proba.data[j * k3 + 0]);
        j += 1;
    }
    println("  roc_auc (class 0 vs rest) = " +
            u.fmt_float(met.roc_auc_score(bin_true, bin_score), 4));

    // ---- 6. margin-based classifier for comparison
    let svc = SVC(1.0, "rbf", 3, "scale", 0.0, 1.0e-3, 200, true, null, 5);
    svc.fit(Xtr_s, ytr);
    println("");
    println("SVC(rbf) accuracy = " + u.fmt_float(svc.score(Xte_s, yte), 4));
}
