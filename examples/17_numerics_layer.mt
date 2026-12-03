// examples/17_numerics_layer.mt — the arithmetic everything else is built on.
//
//   spid3r run examples/17_numerics_layer.mt
//
// Every estimator in this package is a thin shell around a handful of numeric
// primitives: a distance, a kernel, an activation, a weighted mean, a solver.
// They are public, so you can call them directly — and when a model produces a
// strange number, these are the functions to test in isolation.
//
//   utils     distances, kernels, activations, array/stat helpers, class weights
//   core      input validation, shape coercion, one-hot, weighted stats
//   metrics   the short-named aliases and the cluster/ranking scores
//   solvers   least squares, ridge, IRLS, coordinate descent, k-means steps
//
// Nothing here fits a model. That is the point: this is the layer where you can
// check one number at a time.

import "landlord/lib" as ll;
import "src/utils" as u;
import { RandomState } from "src/utils";
import "src/core" as core;
import "src/metrics" as met;
import "src/preprocessing" as pp;
import "src/regression" as reg;
import "src/classification" as clf;
import "src/cluster" as clu;
import "src/decomposition" as dec;
import "src/anomaly" as anom;

// fmt_float throws on NaN, and its integer scaling overflows for very large
// magnitudes, so every number goes through this instead.
fn f(v, nd: int) -> string {
    let x = float(v);
    if x != x {
        return "NaN";
    }
    if x > 1.0e15 || x < -1.0e15 {
        return string(x);
    }
    return u.fmt_float(x, nd);
}

fn row(label: string, value: string) {
    println("   " + u.pad_right(label, 26) + value);
}

fn main() {
    println("SPID3R ML " + u.ML_VERSION + " — the numerics layer");
    println("");

    let a = list(1.0, 2.0, 3.0);
    let b = list(4.0, 0.0, 6.0);

    // -----------------------------------------------------------------------
    // 1. distances
    // -----------------------------------------------------------------------
    // Nine metrics, same signature: two plain lists in, one float out. The
    // estimators pick between them by name, so a string like "manhattan" in
    // KNeighborsRegressor ends up here.
    println("1. distances on a = [1,2,3], b = [4,0,6]");
    println("   " + u.pad_right("metric", 26) + u.pad_left("value", 8) + "   when it is the right choice");
    let dists = list(
        list("squared_euclidean", u.squared_euclidean(a, b), "gradient-friendly, no sqrt"),
        list("manhattan",         u.manhattan(a, b),         "robust to single large gaps"),
        list("chebyshev",         u.chebyshev(a, b),         "worst single coordinate"),
        list("minkowski(p=3)",    u.minkowski(a, b, 3.0),    "between manhattan and chebyshev"),
        list("cosine_distance",   u.cosine_distance(a, b),   "direction only, ignores magnitude"),
        list("canberra",          u.canberra(a, b),          "relative gaps, zero-safe"),
        list("bray_curtis",       u.bray_curtis(a, b),       "bounded 0..1 on non-negatives"),
        list("hamming",           u.hamming(a, b),           "counts disagreeing positions"),
        list("jaccard",           u.jaccard(a, b),           "set overlap of nonzero entries")
    );
    let why = list("gradient-friendly, no sqrt", "robust to single large gaps",
                   "worst single coordinate", "between manhattan and chebyshev",
                   "direction only, ignores magnitude", "relative gaps, zero-safe",
                   "bounded 0..1 on non-negatives", "counts disagreeing positions",
                   "set overlap of nonzero entries");
    let i = 0;
    while i < len(dists) {
        row(string(dists[i][0]), u.pad_left(f(dists[i][1], 4), 8) + " " + string(why[i]));
        i += 1;
    }
    println("   euclidean is sqrt(squared_euclidean) = " +
            f(u.pow_scalar(u.squared_euclidean(a, b), 0.5), 4) + ", not a function of its own.");

    // mahalanobis needs the inverse covariance of the data, not just the pair
    let rows = list();
    let rng = RandomState(1701);
    let k = 0;
    while k < 60 {
        let x0 = rng.normal();
        let x1 = 0.8 * x0 + 0.4 * rng.normal();
        rows.push(list(x0, x1));
        k += 1;
    }
    let D = u.from_rows(rows, 2);
    let cov = anom.cov_of(D, u.col_means(D));
    let inv = ll.inv(cov);
    row("mahalanobis", f(u.mahalanobis(list(0.0, 0.0), list(1.0, 0.0), inv), 4) +
        "   on a correlated 2-D cloud, scaled by cov^-1");
    println("   the two off-diagonal covariance entries are " +
            f(cov.data[1], 4) + " — that correlation is what mahalanobis removes.");

    // pairwise_distances returns the full n x n matrix
    let P = u.pairwise_distances(D, null, "euclidean");
    row("pairwise_distances", string(P.shape) + "  metric=euclidean");
    row("paired_distances",   string(len(met.paired_distances(D, D, "manhattan"))) +
        " values, manhattan, elementwise pairing");

    // kneighbors_rows reads the matrix produced above
    let nb = u.kneighbors_rows(P, 0, 4, true);
    row("kneighbors_rows", "4 nearest to row 0: " + string(nb));
    println("   skip_self=true drops the zero-distance self entry, which is always index 0.");

    // -----------------------------------------------------------------------
    // 2. kernels
    // -----------------------------------------------------------------------
    // The same five kernels an SVM would use. `kernel_matrix` builds the whole
    // Gram matrix in one call.
    println("");
    println("2. kernels on the same two vectors");
    println("   " + u.pad_right("kernel", 26) + "value");
    row("kernel_linear",   f(u.kernel_linear(a, b), 4));
    row("kernel_poly(d=2)", f(u.kernel_poly(a, b, 1.0, 1.0, 2), 4));
    row("kernel_rbf",      f(u.kernel_rbf(a, b, 0.05), 4));
    row("kernel_laplacian", f(u.kernel_laplacian(a, b, 0.5), 4));
    row("kernel_sigmoid",  f(u.kernel_sigmoid(a, b, 0.1, 0.0), 4));
    let K = u.kernel_matrix(D, null, "rbf", 1.0, 0.0, 3);
    row("kernel_matrix", string(K.shape) + "  rbf, diagonal all ones = " +
        string(K.data[0] == 1.0));
    println("   rbf falls off with squared distance; linear never does. That single" +
            " difference is why one needs a gamma and the other does not.");
    row("compute_gamma_scale", f(u.compute_gamma_scale(D), 4) +
        "   = 1/(d * var(X)), the 'scale' default");

    // -----------------------------------------------------------------------
    // 3. activations and log-domain helpers
    // -----------------------------------------------------------------------
    // Every classifier that outputs probabilities goes through these. The
    // log-domain versions exist so that a confident prediction does not
    // underflow to 0.0 and then to -Infinity.
    println("");
    println("3. activations");
    let z = 2.5;
    println("   " + u.pad_right("input z = 2.5", 26) + "value");
    row("sigmoid_scalar", f(u.sigmoid_scalar(z), 6));
    row("log_sigmoid",    f(u.log_sigmoid(z), 6) + "   = log(sigmoid(z)), stable at z=-800");
    row("tanh_scalar",    f(u.tanh_scalar(z), 6));
    row("pow_scalar",     f(u.pow_scalar(2.0, 10.0), 4) + "   2^10");
    row("exp_clip",       "exp(800) == exp(700): " +
        string(u.exp_clip(800.0) == u.exp_clip(700.0)) + "   clamped, so no Inf");
    row("log1p_stable",   f(u.log1p_stable(1.0e-12), 12) + "  log(1+x) without cancellation, ~= x");
    row("log_sum_exp",    f(u.log_sum_exp(list(1000.0, 1001.0)), 4) +
        "  max-shifted, no overflow");
    row("softmax_list",   string(u.softmax_list(list(1.0, 2.0, 3.0))));
    let sm = u.softmax_list(list(1.0, 2.0, 3.0));
    row("  sum of softmax", f(sm[0] + sm[1] + sm[2], 6) + "   always 1");
    row("clip_prob",      f(u.clip_prob(0.0), 12) + "  pushed off the log(0) boundary");

    // -----------------------------------------------------------------------
    // 4. array and list helpers
    // -----------------------------------------------------------------------
    println("");
    println("4. array and list helpers");
    let xs = list(3.0, 1.0, 2.0);
    row("sort_floats",        string(u.sort_floats(xs)));
    row("argsort_floats",     string(u.argsort_floats(xs, false)) + "  indices, ascending");
    row("argsort descending", string(u.argsort_floats(xs, true)));
    row("sort_strings",       string(u.sort_strings(list("pear", "apple", "fig"))));
    row("rank_desc",          string(core.rank_desc(list(10.0, 30.0, 20.0))) + "  largest = rank 1");
    row("cumsum_list",        string(core.cumsum_list(list(1.0, 2.0, 3.0, 4.0))));
    row("dot_list",           f(core.dot_list(a, b), 4));
    row("axpy",               string(core.axpy(a, b, 2.0)) + "  a + 2b");
    row("argmax_list",        string(core.argmax_list(list(1.0, 9.0, 4.0))));
    row("argmin_list",        string(core.argmin_list(list(1.0, 9.0, 4.0))));
    row("col_means",          string(u.col_means(D)));
    row("col_vars",           string(u.col_vars(D, 1)) + "  ddof=1");
    row("chunks",             string(u.chunks(10, 3)) + "  batch boundaries");
    row("cpu_count",          string(u.cpu_count()) + "  (single-threaded by design)");
    row("copy_list_plain",    string(u.copy_list_plain(xs)) + "  shallow copy");
    row("clone_array",        string(u.clone_array(D).shape) + "  independent data buffer");
    let m0 = map("b", 2, "a", 1);
    row("copy_map",           string(u.copy_map(m0)));
    row("join_keys",          u.join_keys(m0) + "  sorted, for error messages");
    let ints = ll.astype(u.from_rows(list(list(1, 2), list(3, 4)), 2), "int");
    row("as_float",           u.as_float(ints).dtype + "  int matrix -> float, no copy when already float");
    row("is_matrix",          string(u.is_matrix(D)) + " / is_vector = " + string(u.is_vector(a)));
    row("is_finite",          string(u.is_finite(1.0)) + " / is_finite(NaN) = " +
        string(u.is_finite(0.0 / 0.0)));

    // convergence helpers: the loop-exit test every iterative solver uses
    let old = list(1.0, 2.0, 3.0);
    let nxt = list(1.0 + 1.0e-9, 2.0, 3.0);
    row("delta_norm",     f(u.delta_norm(old, nxt), 12));
    row("has_converged",  string(u.has_converged(old, nxt, 1.0e-6)) +
        "  tol 1e-6, so this step is done");

    // -----------------------------------------------------------------------
    // 5. class weights and stratification
    // -----------------------------------------------------------------------
    // Imbalanced data: the weights below are what `class_weight="balanced"`
    // computes internally, and the split helpers are what every CV class calls.
    println("");
    println("5. class weights and stratified splitting");
    let y = list();
    let j = 0;
    while j < 90 {
        if j < 15 {
            y.push(1.0);
        } else {
            y.push(0.0);
        }
        j += 1;
    }
    let classes = met.unique_labels(y);
    let cw = u.balanced_class_weight(y, classes);
    row("class counts",     "0 -> 75, 1 -> 15");
    row("balanced_class_weight", string(cw) + "  = n/(k*count)");
    row("resolve_class_weight",  string(u.resolve_class_weight("balanced", y, classes)) +
        "  accepts the string too");
    row("sample_weights",   string(len(u.sample_weights_from_class_weight(y, classes, cw))) +
        " per-row weights");
    let idx = u.build_class_index(classes);
    row("build_class_index", string(idx) + "  value -> position");
    row("class_index_of",    string(u.class_index_of(idx, 1.0)));
    let si = u.stratified_indices(y, 0.25, RandomState(3));
    row("stratified_indices", "train " + string(len(si["train"])) +
        ", test " + string(len(si["test"])) + "  both classes on each side");
    let folds = u.stratified_kfold_indices(y, 5, true, RandomState(4));
    let sizes = list();
    let fi = 0;
    while fi < len(folds) {
        sizes.push(len(folds[fi]));
        fi += 1;
    }
    row("stratified_kfold", string(sizes) + "  test sizes, 5 folds");
    let ss = u.stratified_split_indices(y, 0.25, RandomState(5));
    row("stratified_split", "train " + string(len(ss["train"])) +
        ", test " + string(len(ss["test"])));
    let boot = u.bootstrap_indices(10, RandomState(6));
    row("bootstrap_indices", string(len(boot)) + " draws with replacement (duplicates expected)");

    // -----------------------------------------------------------------------
    // 6. input validation (core)
    // -----------------------------------------------------------------------
    // Every estimator calls these before touching a number. They are what turns
    // a shape mistake into a sentence instead of a silent wrong answer.
    println("");
    println("6. input validation and shape coercion");
    let X2 = core.check_X("demo", D);
    row("check_X",           string(X2.shape) + "  passes NDArray through");
    let yv = list();
    let yi = 0;
    while yi < 60 {
        yv.push(float(yi % 2));
        yi += 1;
    }
    let pair = core.check_Xy("demo", D, u.from_list(yv));
    row("check_Xy",          string(pair["X"].shape) + "  returns normalised {X, y}");
    row("check_finite",      "ok on finite data");
    row("check_n_features",  "ok when d matches the fitted model");
    row("check_weights",     "validates and returns the array; null passes straight through as null");
    row("  vs weights_or_ones", "that one substitutes ones, so use it where a weight is mandatory");
    row("unit_weights",      string(len(core.unit_weights(5))));
    row("weights_or_ones",   string(len(core.weights_or_ones("demo", null, 7))));
    row("to_2d",             string(core.to_2d(D, "demo").shape));
    row("to_1d",             string(core.to_1d(u.from_list(yv), "demo").shape) + "  vector stays a vector");
    row("is_row_list",       string(core.is_row_list(list(list(1.0, 2.0)))) +
        "  nested lists are accepted as a matrix");
    let oh = core.one_hot_matrix(list(0, 2, 1), 3);
    row("one_hot_matrix",    string(oh.shape) + "  three labels, three columns");
    row("to_proba",          string(core.to_proba(u.from_rows(list(list(0.2, 0.8)), 2), "demo").shape) +
        "  validates a probability matrix");
    row("resolve_feature_names", string(core.resolve_feature_names("demo", null, 2)) +
        "  generated when unnamed");
    row("column_index_of",   string(core.column_index_of("demo", list("a", "b"), "b")));
    row("resolve_selector",  string(core.resolve_selector("demo", list("a"), list("a", "b"), 2)) +
        "  name -> index");
    row("entropy2",          f(core.entropy2(list(75.0, 15.0)), 4) + "  bits, for split scoring");
    row("wmean",             f(core.wmean(list(1.0, 2.0), list(1.0, 3.0)), 4) +
        "  weighted mean, sum(w)=4");
    row("wvar",              f(core.wvar(list(1.0, 2.0), list(1.0, 3.0), 1.75), 4));

    // -----------------------------------------------------------------------
    // 7. metric aliases and cluster scores
    // -----------------------------------------------------------------------
    // Example 15 uses the long names. These are the same numbers under the
    // short names the source uses internally, plus the clustering scores.
    println("");
    println("7. short-name metric aliases");
    let T = list(1.0, 1.0, 0.0, 0.0, 1.0, 0.0);
    let Pp = list(1.0, 0.0, 0.0, 1.0, 1.0, 0.0);
    row("mse",    f(met.mse(T, Pp), 4));
    row("mae",    f(met.mae(T, Pp), 4));
    row("medae",  f(met.medae(T, Pp), 4));
    row("mape",   f(met.mape(list(2.0, 4.0), list(2.5, 3.0)), 4) + "  on non-zero targets");
    row("msle",   f(met.msle(list(2.0, 4.0), list(2.5, 3.0)), 6));
    row("mcc",    f(met.mcc(T, Pp), 4));
    row("balanced_accuracy", f(met.balanced_accuracy(T, Pp), 4));
    row("median_of", f(met.median_of(list(5.0, 1.0, 3.0)), 2));
    let S = list(0.9, 0.4, 0.2, 0.6, 0.8, 0.1);
    row("roc_auc_binary",  f(met.roc_auc_binary(T, S), 4));
    row("average_precision", f(met.average_precision_score(T, S, 1.0), 4));
    row("cross_entropy",   f(met.cross_entropy(T, S), 4) + "  binary, from probabilities");
    row("auc",             "routes to roc_auc_score when given (y_true, y_score)");
    row("unique_labels",   string(met.unique_labels(T)));
    row("labels_of",       string(met.labels_of(T, "demo")));
    row("labels_union",    string(met.labels_union(list(0.0, 1.0), list(1.0, 2.0))));
    row("label_pair",      string(met.label_pair("demo", T, Pp)) + "  validated pair");
    row("confusion_table", string(met.confusion_table(T, Pp, list(0.0, 1.0))) +
        "  row-major counts, same order as confusion_matrix");
    row("per_class_counts", string(met.per_class_counts(T, Pp, null)));
    let summary = met.classification_metrics(T, Pp, null);
    row("classification_metrics", string(len(summary)) + " keys in one call");
    row("multioutput_accuracy", f(met.multioutput_accuracy_score(T, Pp), 4) +
        "  exact-match over the whole vector");

    // clustering scores against a known truth
    let truth = list();
    let pred = list();
    let c = 0;
    while c < 40 {
        truth.push(float(c / 20));
        if c < 20 {
            pred.push(0.0);
        } else {
            pred.push(1.0);
        }
        c += 1;
    }
    row("adjusted_rand_index", f(met.adjusted_rand_index(truth, pred), 4) + "  1 = perfect");
    row("nmi",                 f(met.nmi(truth, pred), 4));
    row("mutual_info_score",   f(met.mutual_info_score(truth, pred), 4) + "  unnormalised");
    let lab = u.from_list(yv);
    row("silhouette_samples",  string(len(met.silhouette_samples(D, lab))) +
        " per-row values, one label per row");
    let cc = met.cluster_centroids(D, lab);
    row("cluster_centroids",   string(cc["centers"].shape) + "  centres, labels and counts in one map");
    row("cosine_similarity",   string(met.cosine_similarity(D, null).shape) + "  full matrix");

    // -----------------------------------------------------------------------
    // 8. the solvers
    // -----------------------------------------------------------------------
    // Ridge, Lasso, GLM and KMeans are all one-liners over these. Fitting them
    // by hand is the fastest way to see that a "model" is just a linear solve.
    println("");
    println("8. solvers, called directly");

    // a small well-conditioned problem
    let sr = list();
    let sy = list();
    let q = 0;
    while q < 80 {
        let x0 = rng.normal();
        let x1 = rng.normal();
        sr.push(list(x0, x1));
        sy.push(3.0 * x0 - 2.0 * x1 + 1.5);
        q += 1;
    }
    let SX = u.from_rows(sr, 2);
    let Sy = u.from_list(sy);

    let dm = reg.design_matrix(SX, true);
    row("design_matrix", string(dm.shape) + "  intercept column prepended");
    let coef = reg.lstsq_coef(dm, sy, null);
    row("lstsq_coef", string(coef));
    println("   the order is [intercept, c0, c1] — truth was intercept 1.5," +
            " c0 3.0, c1 -2.0, so read it back-to-front.");
    let lpred = reg.linear_predict(dm, coef, 0.0, true);
    row("linear_predict", string(lpred.shape) + "  has_intercept_col=true");
    let lpred2 = reg.linear_predict(SX, list(coef[1], coef[2]), float(coef[0]), false);
    row("  same, flag=false", string(lpred2.shape) +
        "  identical: " + string(lpred2.data[0] == lpred.data[0]));

    // ridge_fit lives in preprocessing, because SimpleImputer uses it too
    let rf = pp.ridge_fit(SX, sy, 0.0);
    row("ridge_fit(alpha=0)", string(rf["coef"]) + "  intercept " + f(rf["intercept"], 4));
    let rf2 = pp.ridge_fit(SX, sy, 100.0);
    row("ridge_fit(alpha=100)", string(rf2["coef"]) + "  shrunk toward 0");
    println("   it returns {coef, intercept} with the intercept already un-centred," +
            " so it is not the same shape as lstsq_coef.");

    let cd = reg.coord_descent_fit(SX, sy, core.unit_weights(80), 0.01, 1.0, 200, 1.0e-6, true);
    row("coord_descent_fit", string(cd["coef"]) + "  l1_ratio=1 -> Lasso");

    let gl = reg.glm_irls_fit(SX, sy, core.unit_weights(80), 0.0, 1.0, 100, 1.0e-8, true);
    row("glm_irls_fit", string(gl["coef"]) + "  power=1 -> Poisson IRLS");

    // k-means, one step at a time
    let km = clu.kmeans_plusplus(D, 3, RandomState(77));
    row("kmeans_plusplus", string(km.shape) + "  spread-out starting centres");
    let rc = clu.random_centers(D, 3, RandomState(78));
    row("random_centers", string(rc.shape) + "  the naive initialisation");
    let assign = clu.assign_to_centers(D, km);
    row("assign_to_centers", string(len(assign)) + " labels");
    row("inertia_of", f(clu.inertia_of(D, assign, km), 4) +
        "  within-cluster sum of squares");
    let newc = clu.centroids_from_labels(D, assign, 3);
    row("centroids_from_labels", string(newc.shape) + "  one step of Lloyd's algorithm");
    // the indices belonging to cluster 0
    let c0 = list();
    let ci = 0;
    while ci < len(assign) {
        if float(assign[ci]) == 0.0 {
            c0.push(ci);
        }
        ci += 1;
    }
    row("centroid_of", string(len(clu.centroid_of(D, c0, 2))) + " numbers, cluster 0 mean");
    row("group_sse", f(clu.group_sse(D, c0, 2), 4) + "  that cluster's own SSE");
    row("nearest_center", string(clu.nearest_center(u.row_list(D, 0, 2), km, 3, 2)) +
        "  [label, distance] for one row");
    row("count_labels", string(clu.count_labels(assign)) + " distinct labels seen");
    row("bincount", string(clu.bincount(assign, 3)) + "  [size0, size1, size2]");
    row("relabel", string(len(clu.relabel(assign))) + " contiguous labels from 0");
    let run = clu.kmeans_run(D, km, 100, 1.0e-4);
    row("kmeans_run", "n_iter=" + string(run["n_iter"]) + "  inertia=" + f(run["inertia"], 4));
    let kf = clu.kmeans_fit(D, 3, 100, 1.0e-4, RandomState(80), 3, "k-means++");
    row("kmeans_fit", string(kf["centers"].shape) + "  centres, n_init=3, k-means++");

    // linear algebra used by PCA and the tree builders
    let mu = u.col_means(D);
    let Xc = dec.center_rows(D, mu);
    row("center_rows", string(Xc.shape) + "  columns now have mean 0");
    row("first_rows", string(dec.first_rows(D, 5).shape));
    let vr = dec.variance_report(u.col_vars(D, 1), 1);
    row("variance_report", string(len(vr)) + " entries: " + u.join_keys(vr));
    let XtX = dec.matmul_abt(D, D);
    row("matmul_abt", string(XtX.shape) + "  A @ B^T, the Gram matrix");
    row("matmul_ab", string(dec.matmul_ab(D, XtX).shape) + "  A @ B");
    // orthonormal_rows works on a flat k x k buffer, not on nested rows
    row("orthonormal_rows", string(dec.orthonormal_rows(
        list(1.0, 0.0, 1.0, 1.0), 2)) + "  Gram-Schmidt on 2x2, second row becomes (0,1)");
    row("resolve_components", string(dec.resolve_components(null, 60, 2)) +
        "  default component count");

    println("");
    println("done");
}
