// examples/15_metrics.mt — every scoring function in `ml/metrics`, on fixed
// predictions so the numbers are reproducible and comparable.
//
//   spid3r run examples/15_metrics.mt
//
//   classification  accuracy and its balanced form, precision / recall / F-beta,
//                   the confusion matrix and the report, agreement coefficients,
//                   probability scores, threshold-free ranking scores, curves
//   regression      error scales, relative errors, deviances, R2 variants
//   clustering      internal indices, external agreement indices
//
// The point of a file like this is the *comparison*: the same predictions
// scored every way, so you can see which metric is telling you what. A model
// that looks fine on accuracy and terrible on balanced accuracy is a model that
// has learned the majority class.

import "landlord/lib" as ll;
import "src/utils" as u;
import { RandomState } from "src/utils";
import "src/metrics" as met;

fn main() {
    println("SPID3R ML " + u.ML_VERSION + " — metrics");
    println("");

    // -----------------------------------------------------------------------
    // a deliberately imbalanced binary problem: 80 negatives, 20 positives,
    // and a model that gets most of it right but misses a third of the
    // positives
    // -----------------------------------------------------------------------
    let rng = RandomState(1501);
    let truth = list();
    let pred = list();
    let score = list();
    let i = 0;
    while i < 100 {
        let is_pos = 0.0;
        if i >= 80 {
            is_pos = 1.0;
        }
        truth.push(is_pos);
        // positives: 2 in 3 detected; negatives: 1 in 12 falsely flagged
        let p_hit = rng.uniform(0.0, 1.0);
        let guess = 0.0;
        if is_pos == 1.0 {
            if p_hit < 0.66 {
                guess = 1.0;
            }
        } else if p_hit < 0.08 {
            guess = 1.0;
        }
        pred.push(guess);
        // a score that is informative but not perfectly calibrated
        let s = rng.normal();
        if is_pos == 1.0 {
            s += 1.1;
        }
        score.push(s);
        i += 1;
    }
    let T = u.from_list(truth);
    let P = u.from_list(pred);
    let S = u.from_list(score);
    println("binary problem, about 1:4 positive-to-negative, with a model that" +
            " trades false alarms against missed positives");
    println("");

    // -----------------------------------------------------------------------
    // 1. threshold-dependent classification metrics
    // -----------------------------------------------------------------------
    println("1. classification, hard labels");
    println("   " + u.pad_right("metric", 30) + u.pad_left("value", 10) + "   what it punishes");
    row("accuracy_score", met.accuracy_score(T, P), "nothing in particular");
    row("balanced_accuracy_score", met.balanced_accuracy_score(T, P), "class imbalance");
    row("sensitivity_score (recall)", met.sensitivity_score(T, P, 1.0), "missed positives");
    row("specificity_score", met.specificity_score(T, P, 1.0), "false alarms");
    row("precision_score", met.precision_score(T, P, "binary", 1.0), "false alarms");
    row("recall_score", met.recall_score(T, P, "binary", 1.0), "missed positives");
    row("f1_score", met.f1_score(T, P, "binary", 1.0), "the harmonic mean of the two");
    row("fbeta_score (beta=2)", met.fbeta_score(T, P, 2.0, "binary", 1.0), "missed positives, 4x");
    row("matthews_corrcoef", met.matthews_corrcoef(T, P), "everything, on a -1..1 scale");
    row("cohen_kappa_score", met.cohen_kappa_score(T, P, "none"), "agreement beyond chance");
    row("zero_one_loss", met.zero_one_loss(T, P), "every error equally");
    row("hamming_loss", met.hamming_loss(T, P), "every label independently");
    row("jaccard_score", met.jaccard_score(T, P, "binary", 1.0, null), "overlap of the positive sets");
    println("");
    let gap = met.accuracy_score(T, P) - met.balanced_accuracy_score(T, P);
    println("   accuracy " + u.fmt_float(met.accuracy_score(T, P), 3) +
            " vs balanced accuracy " + u.fmt_float(met.balanced_accuracy_score(T, P), 3) +
            ": the gap of " + u.fmt_float(gap, 3) + " is the majority class doing" +
            " the work. Neither number is wrong — they answer different questions.");
    println("");

    // -----------------------------------------------------------------------
    // 2. probability and ranking metrics
    // -----------------------------------------------------------------------
    println("2. classification, scores instead of labels");
    let proba = list();
    i = 0;
    while i < len(score) {
        // squash the score into a probability, badly — which is the point:
        // ranking metrics do not care about calibration
        let z = float(score[i]);
        proba.push(1.0 / (1.0 + exp(-0.4 * z)));
        i += 1;
    }
    let PR = u.from_list(proba);
    row("log_loss", met.log_loss(T, PR), "confident mistakes");
    row("brier_score_loss", met.brier_score_loss(T, PR, 1.0), "squared probability error");
    row("roc_auc_score", met.roc_auc_score(T, S), "bad ranking, not bad calibration");
    row("pr_auc", met.pr_auc(T, S), "bad ranking of the rare class");
    row("hinge_loss", met.hinge_loss(T, S, null), "margin violations");
    // top-k needs a score per class, so build the two-column matrix
    let scores2 = list();
    i = 0;
    while i < len(score) {
        let p1 = float(proba[i]);
        scores2.push(list(1.0 - p1, p1));
        i += 1;
    }
    row("top_k_accuracy (k=1)", met.top_k_accuracy_score(T, u.from_rows(scores2, 2), 1, null),
        "the answer being outside the top k");

    let roc = met.roc_curve(T, S, 1.0);
    println("");
    println("   roc_curve -> " + string(len(roc["fpr"])) + " (fpr, tpr) points;" +
            " the area under it is roc_auc_score = " +
            u.fmt_float(met.roc_auc_score(T, S), 4));
    let prc = met.precision_recall_curve(T, S, 1.0);
    println("   precision_recall_curve -> " + string(len(prc["precision"])) +
            " points, area = " + u.fmt_float(met.pr_auc(T, S), 4));
    let cal = met.calibration_curve(T, PR, 5, "uniform");
    println("   calibration_curve (5 uniform bins, empty bins dropped)");
    let b = 0;
    while b < len(cal["prob_pred"]) {
        println("     predicted " + u.fmt_float(float(cal["prob_pred"][b]), 3) +
                "  observed " + u.fmt_float(float(cal["prob_true"][b]), 3) +
                "  (bin edge " + u.fmt_float(float(cal["bin_edges"][b]), 2) + ")");
        b += 1;
    }
    println("   the scores rank only moderately well (AUC " +
            u.fmt_float(met.roc_auc_score(T, S), 3) + ") and are compressed" +
            " toward 0.5: the top bin is predicted at " +
            u.fmt_float(float(cal["prob_pred"][len(cal["prob_pred"]) - 1]), 2) +
            " but observed at " +
            u.fmt_float(float(cal["prob_true"][len(cal["prob_true"]) - 1]), 2) +
            ". That gap is what calibration fixes; AUC does not see it at all.");
    println("");

    // -----------------------------------------------------------------------
    // 3. the confusion matrix and the report
    // -----------------------------------------------------------------------
    println("3. confusion_matrix and classification_report");
    let cm = met.confusion_matrix(T, P);
    println("   rows = truth, columns = prediction");
    let r = 0;
    while r < int(cm.shape[0]) {
        let line = "     ";
        let c = 0;
        while c < int(cm.shape[1]) {
            line += u.pad_left(string(int(cm.data[r * int(cm.shape[1]) + c])), 7);
            c += 1;
        }
        println(line);
        r += 1;
    }
    println("");
    println(met.classification_report(T, P, null));
    println("");

    // -----------------------------------------------------------------------
    // 4. regression metrics
    // -----------------------------------------------------------------------
    let rt = list();
    let rp = list();
    i = 0;
    while i < 120 {
        let y = 3.0 * rng.normal() + 10.0;
        // a model with a small bias and multiplicative noise
        rt.push(y);
        rp.push(y * 0.95 + 0.4 + rng.normal() * 0.5);
        i += 1;
    }
    let RT = u.from_list(rt);
    let RP = u.from_list(rp);
    println("4. regression (same predictions, different error scales)");
    println("   " + u.pad_right("metric", 30) + u.pad_left("value", 12) + "   units");
    row2("mean_squared_error", met.mean_squared_error(RT, RP), 4, "y^2");
    row2("root_mean_squared_error", met.root_mean_squared_error(RT, RP), 4, "y");
    row2("mean_absolute_error", met.mean_absolute_error(RT, RP), 4, "y");
    row2("median_absolute_error", met.median_absolute_error(RT, RP), 4, "y");
    row2("mean_absolute_percentage_error", met.mean_absolute_percentage_error(RT, RP), 4, "% of y");
    row2("mean_squared_log_error", met.mean_squared_log_error(RT, RP), 6, "log space");
    row2("r2_score", met.r2_score(RT, RP), 4, "unitless");
    row2("adjusted_r2_score (1 feature)", met.adjusted_r2_score(RT, RP, 1), 4, "unitless");
    row2("explained_variance_score", met.explained_variance_score(RT, RP), 4, "unitless");
    row2("max_error", met.max_error(RT, RP), 4, "y");
    println("   RMSE is in the units of y, MSE is in y^2 — never compare an MSE" +
            " to an MAE. MAPE explodes near zero, which is why the value above" +
            " is small only because y is centred at 10.");
    println("");

    // deviances need a positive target
    let counts = list();
    let fitted = list();
    i = 0;
    while i < 120 {
        let mu = 2.0 + 0.5 * float(i % 7);
        counts.push(mu + rng.normal() * 0.3);
        fitted.push(mu);
        i += 1;
    }
    let CT = u.from_list(counts);
    let CF = u.from_list(fitted);
    println("   Poisson deviance  = " + u.fmt_float(met.mean_poisson_deviance(CT, CF), 5));
    println("   Gamma deviance    = " + u.fmt_float(met.mean_gamma_deviance(CT, CF), 5));
    println("   (deviances are the right loss for count and positive-continuous" +
            " targets; MSE is not.)");
    println("");

    // -----------------------------------------------------------------------
    // 5. clustering metrics
    // -----------------------------------------------------------------------
    println("5. clustering: internal indices and external agreement");
    let crows = list();
    let tlab = list();
    let plab = list();
    let c = 0;
    while c < 3 {
        let ang = 6.283185307179586 * float(c) / 3.0;
        i = 0;
        while i < 40 {
            crows.push(list(3.0 * cos(ang) + rng.normal() * 0.8,
                            3.0 * sin(ang) + rng.normal() * 0.8));
            tlab.push(float(c));
            // the clustering is right for 2 of the 3 blobs and merges the third
            // into the second — a realistic near-miss
            let got = float(c);
            if c == 2 {
                got = 1.0;
            }
            plab.push(got);
            i += 1;
        }
        c += 1;
    }
    let X = u.from_rows(crows, 2);
    println("   " + u.pad_right("metric", 34) + u.pad_left("value", 10) + "   needs");
    println("   " + u.pad_right("silhouette_score", 34) +
            u.pad_left(u.fmt_float(met.silhouette_score(X, plab), 4), 10) + "   X and labels");
    println("   " + u.pad_right("davies_bouldin_score", 34) +
            u.pad_left(u.fmt_float(met.davies_bouldin_score(X, plab), 4), 10) + "   X and labels");
    println("   " + u.pad_right("calinski_harabasz_score", 34) +
            u.pad_left(u.fmt_float(met.calinski_harabasz_score(X, plab), 1), 10) + "   X and labels");
    println("   " + u.pad_right("rand_score", 34) +
            u.pad_left(u.fmt_float(met.rand_score(tlab, plab), 4), 10) + "   two labellings");
    println("   " + u.pad_right("adjusted_rand_score", 34) +
            u.pad_left(u.fmt_float(met.adjusted_rand_score(tlab, plab), 4), 10) + "   two labellings");
    println("   " + u.pad_right("normalized_mutual_info_score", 34) +
            u.pad_left(u.fmt_float(met.normalized_mutual_info_score(tlab, plab, "arithmetic"), 4), 10) + "   two labellings");
    println("   " + u.pad_right("homogeneity_score", 34) +
            u.pad_left(u.fmt_float(met.homogeneity_score(tlab, plab), 4), 10) + "   two labellings");
    println("   " + u.pad_right("completeness_score", 34) +
            u.pad_left(u.fmt_float(met.completeness_score(tlab, plab), 4), 10) + "   two labellings");
    println("   " + u.pad_right("v_measure_score", 34) +
            u.pad_left(u.fmt_float(met.v_measure_score(tlab, plab, 1.0), 4), 10) + "   two labellings");
    println("   " + u.pad_right("fowlkes_mallows_score", 34) +
            u.pad_left(u.fmt_float(met.fowlkes_mallows_score(tlab, plab), 4), 10) + "   two labellings");
    println("");
    println("   homogeneity is 1.0 and completeness is not: every predicted" +
            " cluster contains one true class, but one true class is split" +
            " across two predicted clusters. Those two numbers say *which*" +
            " mistake was made; ARI alone would not.");
    println("");
    println("done");
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn row(name: string, value: float, note: string) {
    println("   " + u.pad_right(name, 30) + u.pad_left(u.fmt_float(value, 4), 10) +
            "   " + note);
    return null;
}

fn row2(name: string, value: float, nd: int, unit: string) {
    println("   " + u.pad_right(name, 30) + u.pad_left(u.fmt_float(value, nd), 12) +
            "   " + unit);
    return null;
}
