import "src/metrics" as M;

fn near(got: float, want: float, msg: string) {
    if abs(got - want) > 1.0e-12 {
        throw "FAIL: " + msg + " (got " + string(got) + ", want " + string(want) + ")";
    }
}

fn main() {
    let yt = list(0.0, 1.0, 1.0, 0.0, 1.0, 0.0);
    let yp = list(0.0, 1.0, 0.0, 0.0, 1.0, 1.0);
    println("acc=" + string(M.accuracy_score(yt, yp)));
    println("prec=" + string(M.precision_score(yt, yp)));
    println("rec=" + string(M.recall_score(yt, yp)));
    println("f1=" + string(M.f1_score(yt, yp)));
    println("spec=" + string(M.specificity_score(yt, yp)));
    println("bal=" + string(M.balanced_accuracy_score(yt, yp)));
    println("mcc=" + string(M.matthews_corrcoef(yt, yp)));
    println("kappa=" + string(M.cohen_kappa_score(yt, yp)));
    println(M.confusion_matrix(yt, yp).str());
    let sc = list(0.1, 0.9, 0.4, 0.2, 0.8, 0.6);
    println("auc=" + string(M.roc_auc_score(yt, sc)));
    println("ap=" + string(M.average_precision_score(yt, sc)));
    println("logloss=" + string(M.log_loss(yt, sc)));
    let r = M.classification_metrics(yt, yp);
    println(string(r["macro_f1"]));
    println(M.classification_report(yt, yp));
    let a = list(1.0,2.0,3.0,4.0);
    let b = list(1.1,1.9,3.2,3.8);
    println("mae=" + string(M.mae(a,b)));
    println("mse=" + string(M.mse(a,b)));
    println("rmse=" + string(M.rmse(a,b)));
    println("r2=" + string(M.r2_score(a,b)));
    println("adjr2=" + string(M.adjusted_r2_score(a,b,1)));
    println("mape=" + string(M.mape(a,b)));
    println("medae=" + string(M.medae(a,b)));
    println("maxerr=" + string(M.max_error(a,b)));
    println("ev=" + string(M.explained_variance_score(a,b)));
    let X = list(list(0.0,0.0), list(0.1,0.1), list(0.2,0.0), list(10.0,10.0), list(10.1,9.9), list(9.9,10.1));
    let lab = list(0.0,0.0,0.0,1.0,1.0,1.0);
    println("sil=" + string(M.silhouette_score(X, lab)));
    println("db=" + string(M.davies_bouldin_score(X, lab)));
    println("ch=" + string(M.calinski_harabasz_score(X, lab)));
    println("ari=" + string(M.adjusted_rand_score(lab, list(0.0,0.0,1.0,1.0,1.0,1.0))));
    println("nmi=" + string(M.normalized_mutual_info_score(lab, list(0.0,0.0,1.0,1.0,1.0,1.0))));
    println("hom=" + string(M.homogeneity_score(lab, list(0.0,0.0,1.0,1.0,1.0,1.0))));
    println("com=" + string(M.completeness_score(lab, list(0.0,0.0,1.0,1.0,1.0,1.0))));
    println("vm=" + string(M.v_measure_score(lab, list(0.0,0.0,1.0,1.0,1.0,1.0))));
    let S = list(list(0.7,0.3), list(0.2,0.8), list(0.6,0.4), list(0.9,0.1));
    println("topk=" + string(M.top_k_accuracy_score(list(0.0,1.0,0.0,0.0), S, 1)));

    // --- multi-label (2-D binary indicator) averaging ---------------------
    // Expectations computed with NumPy from the raw confusion counts:
    // micro pools every cell, macro averages columns, samples averages rows.
    let Yt = list(list(1.0,0.0,1.0), list(0.0,1.0,0.0),
                  list(1.0,1.0,0.0), list(0.0,0.0,1.0));
    let Yp = list(list(1.0,0.0,0.0), list(0.0,1.0,0.0),
                  list(1.0,0.0,0.0), list(0.0,0.0,1.0));
    near(M.precision_score(Yt, Yp, "micro"), 1.0, "micro precision");
    near(M.recall_score(Yt, Yp, "micro"), 2.0 / 3.0, "micro recall");
    near(M.f1_score(Yt, Yp, "micro"), 0.8, "micro f1");
    near(M.precision_score(Yt, Yp, "macro"), 1.0, "macro precision");
    near(M.recall_score(Yt, Yp, "macro"), 2.0 / 3.0, "macro recall");
    near(M.f1_score(Yt, Yp, "macro"), 7.0 / 9.0, "macro f1");
    near(M.precision_score(Yt, Yp, "samples"), 1.0, "samples precision");
    near(M.recall_score(Yt, Yp, "samples"), 0.75, "samples recall");
    near(M.f1_score(Yt, Yp, "samples"), 5.0 / 6.0, "samples f1");
    near(M.hamming_loss(Yt, Yp), 1.0 / 6.0, "multilabel hamming");
    near(M.multioutput_accuracy_score(Yt, Yp), 5.0 / 6.0, "multioutput accuracy");

    // single-label precision and recall must differ when TP/FP/FN differ
    near(M.precision_score(list(1.0,1.0,0.0,0.0), list(1.0,1.0,1.0,1.0)), 0.5, "1d precision");
    near(M.recall_score(list(1.0,1.0,0.0,0.0), list(1.0,1.0,1.0,1.0)), 1.0, "1d recall");
    near(M.f1_score(list(1.0,1.0,0.0,0.0), list(1.0,1.0,1.0,1.0)), 2.0 / 3.0, "1d f1");

    // explicit, informative errors
    let threw_bad_avg = false;
    try { M.f1_score(Yt, Yp, "bogus"); } catch (e) { threw_bad_avg = true; }
    if not threw_bad_avg { throw "FAIL: unknown average should throw"; }
    let threw_ragged = false;
    try {
        M.f1_score(list(list(1.0,0.0), list(0.0)), list(list(1.0,0.0), list(0.0,1.0)), "macro");
    } catch (e) { threw_ragged = true; }
    if not threw_ragged { throw "FAIL: ragged indicator should throw"; }
    let threw_binary = false;
    try { M.f1_score(Yt, Yp, "binary"); } catch (e) { threw_binary = true; }
    if not threw_binary { throw "FAIL: binary average on 2-D should throw"; }
    println("multilabel metrics OK");
}
