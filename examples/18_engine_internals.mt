// examples/18_engine_internals.mt — the functions the classes call.
//
//   spid3r run examples/18_engine_internals.mt
//
// Examples 07-16 drive every estimator through its public face. This one opens
// it up: the linkage algorithm under AgglomerativeClustering, the score
// functions under SelectKBest, the fold builders under the searches, the
// tree path under IsolationForest, the parameter plumbing under Pipeline, and
// the text codec under save/load.
//
// Why bother? Because these are public, and because every one of them is a
// place where a subtle sign or index error hides behind a plausible-looking
// model. Three of the defects found while writing these examples were in
// exactly this layer.
//
//   cluster      linkage, eigen-decomposition, Gaussian density
//   feature      variance / F / chi2 / mutual-information scores, binning
//   selection    fold builders, grid expansion, Bayesian proposals, GP surrogate
//   ensemble     probability alignment, default learners, feature subsets
//   anomaly      isolation-tree paths, COPOD/ECOD tails, thresholds
//   pipeline     step parsing, nested parameters, hashing, summaries
//   persist      value encoding, text codec, registry

import "landlord/lib" as ll;
import "src/utils" as u;
import { RandomState } from "src/utils";
import "src/core" as core;
import "src/metrics" as met;
import "src/cluster" as clu;
import "src/plot" as P;
import "src/feature" as feat;
import "src/model_selection" as ms;
import "src/ensemble" as ens;
import "src/anomaly" as anom;
import "src/pipeline" as pl;
import "src/persistence" as pers;
import "src/regression" as reg;
import "src/classification" as clf;
import "src/preprocessing" as pp;
import { StandardScaler, MinMaxScaler } from "src/preprocessing";
import { Ridge } from "src/regression";
import { DecisionTreeClassifier, LogisticRegression } from "src/classification";
import { Pipeline, make_pipeline, make_transformer_pipeline } from "src/pipeline";
import { IsolationForest } from "src/anomaly";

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
    println("   " + u.pad_right(label, 30) + value);
}

fn main() {
    println("SPID3R ML " + u.ML_VERSION + " — engine internals");
    println("");

    // -----------------------------------------------------------------------
    // a shared dataset: 3 planted groups, two informative columns
    // -----------------------------------------------------------------------
    let rng = RandomState(1818);
    let rows = list();
    let truth = list();
    let g = 0;
    while g < 90 {
        let centre = float(g / 30);
        let x0 = centre * 2.0 + rng.normal() * 0.45;
        let x1 = (2.0 - centre) * 1.5 + rng.normal() * 0.45;
        let x2 = rng.normal();
        let x3 = rng.normal();
        rows.push(list(x0, x1, x2, x3));
        truth.push(centre);
        g += 1;
    }
    let X = u.from_rows(rows, 4);
    println("data: " + string(X.shape) + "   3 planted groups in columns 0-1," +
            " columns 2-3 pure noise");
    println("");

    // -----------------------------------------------------------------------
    // 1. clustering internals
    // -----------------------------------------------------------------------
    println("1. what AgglomerativeClustering does underneath");

    // corr_of: the Pearson coefficient the distance matrix can be built from
    let c0 = list();
    let c1 = list();
    let i = 0;
    while i < 90 {
        c0.push(X.data[i * 4]);
        c1.push(X.data[i * 4 + 1]);
        i += 1;
    }
    row("corr_of(x0, x1)", f(clu.corr_of(c0, c1), 4) +
        "   negative, because the centres move in opposite directions");

    // linkage_from_distances: the merge sequence and the final labels
    let Dm = u.pairwise_distances(X, null, "euclidean");
    let lk = clu.linkage_from_distances(Dm, "ward", 3);
    row("linkage_from_distances", string(len(lk["merges"])) + " merges to reach 3 clusters");
    row("  keys", u.join_keys(lk));
    let ward = met.adjusted_rand_index(truth, lk["labels"]);
    row("  ARI vs truth", f(ward, 4));

    // cut_linkage: apply fewer merges and you get more clusters. `keep` counts
    // merges applied, not clusters kept — to stop at k clusters pass n - k.
    let cut2 = clu.cut_linkage(lk["merges"], 90, 88);
    row("cut_linkage(88 merges)", "2 clusters, ARI " +
        f(met.adjusted_rand_index(truth, cut2), 4) + "   one true group split off");
    let cut5 = clu.cut_linkage(lk["merges"], 90, 85);
    row("cut_linkage(85 merges)", "5 clusters, ARI " +
        f(met.adjusted_rand_index(truth, cut5), 4) + "   over-splitting costs ARI");
    println("   `keep` is the number of merges applied, so k clusters means keep = n - k.");

    // lw_distance: the Lance-Williams update that makes linkage O(n^2)
    row("lw_distance(ward)", f(clu.lw_distance("ward", 1.0, 2.0, 3.0, 4, 4, 4), 4) +
        "   d(i+j,k) from d(i,k), d(j,k), d(i,j), sizes");
    row("lw_distance(single)", f(clu.lw_distance("single", 1.0, 2.0, 3.0, 4, 4, 4), 4) +
        "   = min(dik, djk)");
    row("lw_distance(complete)", f(clu.lw_distance("complete", 1.0, 2.0, 3.0, 4, 4, 4), 4) +
        "   = max(dik, djk)");

    // the eigen-decomposition behind spectral clustering and PCA: build the
    // 4x4 correlation matrix by hand, then power-iterate it
    let cols = list();
    let ci = 0;
    while ci < 4 {
        let col = list();
        let ri = 0;
        while ri < 90 {
            col.push(X.data[ri * 4 + ci]);
            ri += 1;
        }
        cols.push(col);
        ci += 1;
    }
    let aff = list();
    let ra = 0;
    while ra < 4 {
        let ca = 0;
        while ca < 4 {
            aff.push(clu.corr_of(cols[ra], cols[ca]));
            ca += 1;
        }
        ra += 1;
    }
    let vecs = clu.top_eigenvectors(u.from_rows(list(aff), 16), 4, 2, 60);
    row("top_eigenvectors", string(len(vecs)) + " entries from a 4x4 correlation matrix");
    println("   the top two directions are " + string(vecs) + ",");
    println("   which is how spectral clustering embeds before it calls k-means.");

    // gauss_logpdf and logdet_of: the density behind GMM and BayesianRidge
    let cov = anom.cov_of(X, u.col_means(X));
    let prec = ll.inv(cov);
    let ld = clu.logdet_of(prec, cov);
    row("logdet_of", f(ld, 4) + "   log|Sigma|; for the precision it is " + f(0.0 - ld, 4));
    let gl = clu.gauss_logpdf(u.row_list(X, 0, 4), u.col_means(X), prec, ld, 4);
    row("gauss_logpdf", f(gl, 4) + "   row 0 under the fitted Gaussian");

    // -----------------------------------------------------------------------
    // 2. feature score functions
    // -----------------------------------------------------------------------
    // SelectKBest is a switch over these. They are all "one number per column",
    // so the ranking is easy to read and easy to check.
    println("");
    println("2. what SelectKBest scores with");
    let ybin = list();
    let b = 0;
    while b < 90 {
        if float(truth[b]) > 0.5 {
            ybin.push(1.0);
        } else {
            ybin.push(0.0);
        }
        b += 1;
    }
    let yb = u.from_list(ybin);

    row("variance_scores", string(f(feat.variance_scores(X)[0], 3)) + ", " +
        f(feat.variance_scores(X)[2], 3) + "   x0 vs x2: real signal varies, noise does not");
    row("f_classif", string(f(feat.f_classif(X, ybin)[0], 3)) + ", " +
        f(feat.f_classif(X, ybin)[2], 3) + "   ANOVA F, larger = more separated");
    // chi2 is the one score that rejects negative input, so shift first
    let shifted = list();
    let sh = 0;
    while sh < 90 {
        let r0 = u.row_list(X, sh, 4);
        shifted.push(list(float(r0[0]) + 4.0, float(r0[1]) + 4.0,
                          float(r0[2]) + 4.0, float(r0[3]) + 4.0));
        sh += 1;
    }
    let Xnn = u.from_rows(shifted, 4);
    row("chi2", string(f(feat.chi2(Xnn, ybin)[0], 3)) +
        "   requires non-negative input, so the data is shifted by +4");
    row("mutual_info_classif", string(f(feat.mutual_info_classif(X, ybin, 10)[0], 4)) +
        ", " + f(feat.mutual_info_classif(X, ybin, 10)[2], 4) + "   binned, captures non-linear");
    let yreg = u.from_list(truth);
    row("mutual_info_regression", string(f(feat.mutual_info_regression(X, truth, 10)[0], 4)) +
        "   same idea, continuous target");
    row("apply_scorer('variance')", string(len(feat.apply_scorer("variance", X, ybin))) +
        " values   one call, name-dispatched");
    row("select_columns", string(feat.select_columns(X, list(0, 1)).shape) +
        "   the two informative columns only");

    // quantile_bins and mutual_information are the machinery inside the above
    let qb = feat.quantile_bins(c0, 5);
    row("quantile_bins", string(len(qb)) + " bin indices from 5 quantile edges");
    row("mutual_information", f(feat.mutual_information(
        feat.quantile_bins(c0, 5), feat.quantile_bins(c1, 5), 5, 5, 90), 4) +
        "   joint entropy form, x0 vs x1");
    row("ms_list_slice", string(feat.ms_list_slice(list(10.0, 20.0, 30.0, 40.0), 3)) +
        "   take the top k, order preserved");

    // -----------------------------------------------------------------------
    // 3. model-selection internals
    // -----------------------------------------------------------------------
    println("");
    println("3. the fold builders and search plumbing");

    // time_series_split: never trains on the future
    let tss = ms.time_series_split(X, null, 4, null);
    row("time_series_split", string(len(tss)) + " folds, expanding window");
    println("   fold 0 trains on " + string(len(tss[0]["train_index"])) +
            " and tests on " + string(len(tss[0]["test_index"])) +
            "; fold 3 trains on " + string(len(tss[3]["train_index"])) +
            " — the training set only grows forward.");

    // group_split: keep every group on one side of the split
    let groups = list();
    let gi = 0;
    while gi < 90 {
        groups.push(float(gi / 10));
        gi += 1;
    }
    let gs = ms.group_split(X, yb, groups, 0.25, 21);
    row("group_split", "train " + string(len(gs["train_index"])) +
        ", test " + string(len(gs["test_index"])) + ", whole groups per side");

    row("resolve_folds", string(len(ms.resolve_folds(5, 90))) +
        "   an int, or a splitter object, becomes a fold list");
    row("seed_for", string(ms.seed_for(7)) + "   deterministic seed from an index");

    // grid_combinations: the cartesian product GridSearchCV walks
    let space = map("a", list(1.0, 2.0), "b", list(10.0, 20.0, 30.0));
    let combos = ms.grid_combinations(space);
    row("grid_combinations", string(len(combos)) + " candidates from 2x3");
    row("  first / last", string(combos[0]) + "  " + string(combos[5]));
    row("param_key", ms.param_key(map("x", 1, "y", 2)) + "   stable identity for a candidate");
    row("list_of_values", string(ms.list_of_values(u.from_list(list(5.0)))) +
        "   a scalar grid is a one-element list");

    // the Bayesian machinery: a Gaussian-process surrogate over the space.
    // Observed points are 1-D vectors here, so the whole search is visible.
    let xs = list(list(0.0), list(1.0), list(2.0), list(3.0));
    let ys2 = list(0.0, 1.0, 4.0, 9.0);
    row("dist2", f(ms.dist2(list(0.0), list(2.0)), 4) +
        "   squared distance, the GP kernel input");
    row("gp_predict", f(ms.gp_predict(xs, ys2, list(1.5)), 4) +
        "   kernel-weighted mean at x=1.5, between the 1.0 and 4.0 it has seen");
    row("gp_sigma", f(ms.gp_sigma(xs, list(1.5)), 4) +
        "   kernel-weighted RMS distance to the observed points");
    row("gp_sigma(at a seen x)", f(ms.gp_sigma(xs, list(2.0)), 4) +
        "   smaller, but not zero");
    println("   despite the names these are Nadaraya-Watson smoothers, not a real GP");
    println("   posterior: gp_sigma is a roughness measure, so it never collapses to 0.");
    let space2 = map("x", list(0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0));
    let prop = ms.propose_bayes(space2, list("x"), xs, ys2, RandomState(9));
    row("propose_bayes", string(prop) + "   expected improvement picks the next candidate");
    row("sample_param", string(ms.sample_param(list(1.0, 2.0, 3.0), RandomState(11))) +
        "   uniform over a list, or a map(\"low\",..,\"high\",..)");

    // scoring and comparison helpers
    let treg = Ridge(1.0, true);
    treg.fit(u.take_cols(X, list(0, 1)), u.from_list(truth));
    row("default_scoring", ms.default_scoring(treg, u.from_list(truth)) +
        "   picked from the estimator's family, not its class name");
    row("score_estimator", f(ms.score_estimator(treg, u.take_cols(X, list(0, 1)),
        u.from_list(truth), "r2"), 4));
    row("proba_column", string(ms.proba_column(u.from_rows(
        list(list(0.2, 0.8), list(0.6, 0.4)), 2), 1).shape) +
        "   column 1 as a 1-D vector: [0.8, 0.4]");
    row("vectorise", string(ms.vectorise(map("a", 1.0, "b", 2.0), list("a", "b"))) +
        "   a candidate map as an ordered vector");
    row("mean_of", f(ms.mean_of(list(1.0, 2.0, 6.0)), 4));
    row("labels_at_list", string(ms.labels_at_list(
        u.from_list(list(10.0, 20.0, 30.0)), list(0, 2))) + "   gather by index");
    row("unique_labels_sorted", string(ms.unique_labels_sorted(list(2.0, 1.0, 2.0, 0.0))));

    // -----------------------------------------------------------------------
    // 4. ensemble internals
    // -----------------------------------------------------------------------
    // A forest averages trees, but a VotingClassifier has to line up their
    // class columns first — that is aligned_proba.
    println("");
    println("4. how the ensemble combiner lines estimators up");
    // the list is [name, prototype] pairs, and the names must be unique
    let e0 = clf.DecisionTreeClassifier(4, 2, 1.0e-7, 1);
    let e1 = clf.LogisticRegression(1.0);
    let ests = list(list("tree", e0), list("logit", e1));
    ens.check_estimator_list(ests);
    row("check_estimator_list", "2 pairs accepted: tree, logit");
    e0.fit(u.take_cols(X, list(0, 1)), yb);
    e1.fit(u.take_cols(X, list(0, 1)), yb);
    let classes = list(0.0, 1.0);
    let ap = ens.aligned_proba(e0, u.take_cols(X, list(0, 1)), classes);
    row("aligned_proba", string(ap.shape) + "   [n, len(classes)] regardless of the estimator");
    row("proba_labels", string(ens.proba_labels(ap, classes).shape) + "   back to hard labels");
    row("labels_at", string(ens.labels_at(yb, list(0, 1, 2))) + "   take three rows of y");
    row("list_of_labels", string(len(ens.list_of_labels(yb))) + "   validated label vector");
    row("default_classifier", ens.default_classifier().kind() + "   used when you pass no base learner");
    row("default_regressor", ens.default_regressor().kind());
    row("feature_subset", string(ens.feature_subset(4, 2, RandomState(12))) +
        "   a random 2-of-4 column draw, the 'max_features' draw");
    row("resolve_count", string(ens.resolve_count(0.5, 200)) + "   50% of 200");
    row("resolve_samples", string(ens.resolve_samples(null, 200)) + "   default is all rows");

    // -----------------------------------------------------------------------
    // 5. anomaly internals
    // -----------------------------------------------------------------------
    println("");
    println("5. inside IsolationForest and the COPOD/ECOD detectors");

    // average_path_length is the normaliser: a point at depth h becomes a score
    row("average_path_length(1)", f(anom.average_path_length(1), 4));
    row("average_path_length(256)", f(anom.average_path_length(256), 4) + "   ~ 2 ln(n)");

    // build one isolation tree by hand and score a row against it
    let tree = anom.itree_build(X, 8, RandomState(13));
    row("itree_build", "root splits column " + string(tree["feat"]) +
        " at " + f(tree["split"], 4) + ", " + string(tree["size"]) + " rows");
    let normal_row = u.row_list(X, 0, 4);
    let far_row = list(60.0, 60.0, 60.0, 60.0);
    // a short path means the point was isolated in few splits, i.e. unusual
    row("itree_path(normal)", f(anom.itree_path(tree, normal_row, 0), 4) +
        "   deeper path: sits with its neighbours");
    row("itree_path(far)", f(anom.itree_path(tree, far_row, 0), 4) +
        "   shorter path: cut off quickly, so anomalous");

    // COPOD and ECOD work from sorted columns and their skewness
    let sorted_cols = list();
    let skews = list();
    let sc = 0;
    while sc < 4 {
        let col = list();
        let ri = 0;
        while ri < 90 {
            col.push(X.data[ri * 4 + sc]);
            ri += 1;
        }
        sorted_cols.push(u.sort_floats(col));
        skews.push(anom.skewness(col));
        sc += 1;
    }
    row("skewness(x0)", f(skews[0], 4) + "   symmetric, so ~0");
    row("skewness(x2)", f(skews[2], 4) + "   noise column, also ~0");
    row("quantile_sorted", f(anom.quantile_sorted(sorted_cols[0], 0.9), 4) + "   the 90th percentile");
    row("ecdf", f(anom.ecdf(sorted_cols[0], 0.0), 4) + "   fraction of x0 below 0");
    let tails = anom.copod_tails(sorted_cols, 90, normal_row);
    row("copod_tails", u.join_keys(tails) + "   left/right tail probabilities per column");
    row("copod_score", f(anom.copod_score(sorted_cols, skews, 90, normal_row), 4) +
        "   on a normal row");
    row("ecod_score", f(anom.ecod_score(sorted_cols, skews, 90, normal_row), 4) +
        "   ECOD on the same row");

    // thresholds: the cut that turns a score into a flag
    let sc_list = list();
    let si = 0;
    while si < 90 {
        sc_list.push(anom.copod_score(sorted_cols, skews, 90, u.row_list(X, si, 4)));
        si += 1;
    }
    let hi = anom.contamination_threshold(sc_list, 0.1);
    let lo = anom.contamination_threshold_low(sc_list, 0.1);
    row("contamination_threshold", f(hi, 4) + "   top 10%, flagged when score > this");
    row("contamination_threshold_low", f(lo, 4) + "   bottom 10%, for score-is-inlier conventions");

    let dets = list(IsolationForest(30, 64, 0.1, 5), anom.ECOD(0.1), anom.COPOD(0.1));
    let cmp = anom.compare_detectors(dets, X);
    row("compare_detectors", string(len(cmp)) + " rows, one per detector");
    row("  first entry", string(cmp[0]));

    // -----------------------------------------------------------------------
    // 6. pipeline internals
    // -----------------------------------------------------------------------
    println("");
    println("6. what Pipeline parses and stores");
    let steps = list();
    steps.push(map("name", "scale", "est", StandardScaler()));
    steps.push(map("name", "model", "est", Ridge(1.0, true)));
    row("check_steps", string(pl.check_steps(steps, "demo")) + "   validates the name/est shape");
    row("step_index", string(pl.step_index(steps, "model")) + "   position by name");
    row("value_str", pl.value_str(1.5) + " / " + pl.value_str("a") + "   uniform param rendering");

    let nested = pl.nested_get_params(steps);
    row("nested_get_params", string(len(nested)) + " keys, e.g. model__alpha = " +
        string(nested["model__alpha"]));
    let plain_keys = pl.apply_nested_params(steps, map("model__alpha", 5.0, "verbose", 1), "demo");
    row("apply_nested_params", "model.alpha is now " +
        string(steps[1]["est"].get_params()["alpha"]) + "   it mutates in place");
    row("  its return value", string(plain_keys) +
        "   only the keys with no __ are handed back");

    let sig = pl.param_signature(steps[1]["est"]);
    row("param_signature", sig + "   the cache key CachedTransformer uses");
    row("array_hash", string(pl.array_hash(X)) + "   content hash of a matrix");
    row("pipe_check_X", string(pl.pipe_check_X("demo", X).shape) + "   shared input validation");

    let tp = pl.make_transformer_pipeline(list(StandardScaler(), MinMaxScaler()));
    row("make_transformer_pipeline", tp.describe());
    // the round trip: a fitted pipeline -> a plain description -> a new pipeline.
    // The registry maps class name to a zero-argument factory; nothing in the
    // description is executed, and an unknown class raises instead of guessing.
    let small = make_pipeline(list(StandardScaler(), Ridge(1.0, true)));
    small.fit(u.take_cols(X, list(0, 1)), u.from_list(truth));
    let desc = small.to_params();
    row("to_params", string(len(desc["steps"])) + " step entries, keys " +
        u.join_keys(desc["steps"][0]));
    let built = pl.pipeline_from_params(desc, map("Ridge", fn() { return Ridge(1.0, true); },
        "StandardScaler", fn() { return StandardScaler(); }));
    row("pipeline_from_params", built.describe() + "   structure only, no fitted state");
    built.fit(u.take_cols(X, list(0, 1)), u.from_list(truth));
    row("  after fitting", "same prediction: " +
        string(built.predict(u.take_cols(X, list(0, 1))).data[0] ==
               small.predict(u.take_cols(X, list(0, 1))).data[0]));
    let fe = pl.fit_and_evaluate(small, u.take_cols(X, list(0, 1)), u.from_list(truth),
                                 u.take_cols(X, list(0, 1)), u.from_list(truth), "r2");
    row("fit_and_evaluate", string(len(fe)) + " keys: " + u.join_keys(fe));
    row("pipeline_summary", pl.pipeline_summary(small));

    // -----------------------------------------------------------------------
    // 7. persistence internals
    // -----------------------------------------------------------------------
    // save() writes text. That means every fitted value has to become a string
    // and come back as the same number — which is what these functions do.
    println("");
    println("7. the text codec under save and load");
    // encode_value appends one line per value; decode_value reads them back
    // through a cursor, so the same list can hold several objects in sequence
    let payload = map("alpha", 1.5, "deep", list(1.0, list(2.0, "s"), true));
    let out = list();
    pers.encode_value(payload, out);
    row("encode_value", string(len(out)) + " lines for a nested map");
    row("  first lines", string(out[0]) + " | " + string(out[1]) + " | " + string(out[2]));
    let st = map("lines", out, "i", 0);
    let rt = pers.decode_value(st, pers.default_registry());
    row("decode_value", "alpha = " + f(rt["alpha"], 4) +
        ", deep[1][1] = " + string(rt["deep"][1][1]) + "   fully round-tripped");
    row("default_registry", string(len(pers.default_registry())) +
        " classes registered out of the box, e.g. Ridge, KMeans, StandardScaler");

    let fitted = Ridge(0.5, true);
    fitted.fit(u.take_cols(X, list(0, 1)), u.from_list(truth));
    let sp = pers.serialisable_params(fitted);
    row("serialisable_params", string(len(sp)) + " params, all plain values");
    let txt = pers.model_to_text(fitted, map("note", "demo"));
    row("model_to_text", string(len(txt)) + " characters");
    println("   the header carries a created_ms timestamp, so the full text differs");
    println("   on every call — by design. The checksum covers the payload only:");
    // encode the same estimator twice and hash just the payload lines
    let p1 = list();
    let p2 = list();
    pers.encode_value(map("est", fitted), p1);
    pers.encode_value(map("est", fitted), p2);
    row("hash_lines(payload)", string(pers.hash_lines(p1) == pers.hash_lines(p2)) +
        "   identical, so the checksum is a real content hash");
    let back = pers.model_from_text(txt, null);
    row("model_from_text", back.describe());
    row("  predictions identical", string(back.predict(u.take_cols(X, list(0, 1))).data[0] ==
        fitted.predict(u.take_cols(X, list(0, 1))).data[0]));

    // -----------------------------------------------------------------------
    // 8. small conversions shared across modules
    // -----------------------------------------------------------------------
    println("");
    println("8. conversions the modules share");
    row("list_of", string(len(reg.list_of(u.from_list(truth)))) +
        "   NDArray -> plain list, re-exported by five modules");
    row("concat_arrays", string(pp.concat_arrays(X, X).shape) + "   side by side");
    row("index_of_string", string(pp.index_of_string(list("a", "b", "c"), "b")));
    row("percentile_sorted", f(pp.percentile_sorted(u.sort_floats(c0), 0.25), 4) +
        "   linear interpolation between order statistics");
    row("row_array", string(u.row_array(X, 0).shape) + "   one row as a 1-D array");
    row("matrix_rows", string(len(P.matrix_rows(X))) + " rows as nested lists" +
        "   the NDArray -> list-of-rows conversion");
    // orthonormalise is the general form of Gram-Schmidt: k vectors of length
    // n in a flat buffer, so a rectangular basis is allowed
    let orn = clu.orthonormalise(list(1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0), 3, 3);
    row("orthonormalise", string(orn) + "   3x3 in, same shape out, rows orthogonal");
    row("classes_of", string(clf.classes_of(yb)) + "   sorted distinct labels");
    let cidx = u.build_class_index(clf.classes_of(yb));
    row("class_indices", string(len(clf.class_indices(ybin, cidx))) + "   labels -> column positions");
    let sm = clf.softmax_matrix(u.from_rows(list(list(1.0, 2.0, 3.0), list(0.0, 0.0, 0.0)), 3));
    row("softmax_matrix", string(sm.shape) + "   row-wise, each row sums to 1");
    row("argmax_rows", string(clf.argmax_rows(sm, list(0.0, 1.0, 2.0))) +
        "   the winning class per row");

    println("");
    println("done");
}
