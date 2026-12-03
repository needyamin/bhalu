// examples/12_decomposition_feature.mt — the 10 decomposers in
// `ml/decomposition` and the 11 feature transformers in `ml/feature`.
//
//   spid3r run examples/12_decomposition_feature.mt
//
// Part 1 compresses: 6 observed columns generated from 2 latent factors, so a
// correct decomposition should find 2 dimensions and throw the rest away.
//
// Part 2 selects and constructs: given 6 columns of which 3 carry signal, which
// subset should the model see? Every selector in the package answers that
// question differently, and the table shows what each one keeps.

import "landlord/lib" as ll;
import "src/utils" as u;
import { RandomState } from "src/utils";
import "src/decomposition" as dc;
import {
    PCA, IncrementalPCA, KernelPCA, SparsePCA, TruncatedSVD, FastICA,
    FactorAnalysis, NMF, RandomProjection, FeatureAgglomeration
} from "src/decomposition";
import "src/feature" as feat;
import {
    InteractionFeatures, FeatureCrosses, FeatureExtractor, CategoricalTransformer,
    VarianceThreshold, SelectKBest, SelectPercentile, SelectFromModel,
    RFE, RFECV, SequentialFeatureSelector
} from "src/feature";
import { Ridge } from "src/regression";
import { RandomForestClassifier } from "src/classification";
import "src/metrics" as met;

fn main() {
    println("SPID3R ML " + u.ML_VERSION + " — decomposition and feature engineering");
    println("");

    // -----------------------------------------------------------------------
    // data: 2 latent factors, 6 observed columns, small noise
    // -----------------------------------------------------------------------
    let rng = RandomState(606);
    let rows = list();
    let i = 0;
    while i < 200 {
        let f1 = rng.normal();
        let f2 = rng.normal();
        // every observed column is a different mixture of the same two factors
        rows.push(list(
            1.0 * f1 + 0.2 * f2 + rng.normal() * 0.05,
            0.8 * f1 - 0.3 * f2 + rng.normal() * 0.05,
            0.5 * f1 + 0.9 * f2 + rng.normal() * 0.05,
            1.1 * f1 - 0.1 * f2 + rng.normal() * 0.05,
            0.3 * f1 + 1.0 * f2 + rng.normal() * 0.05,
            0.9 * f1 + 0.4 * f2 + rng.normal() * 0.05
        ));
        i += 1;
    }
    let X = u.from_rows(rows, 6);
    println("data: " + string(X.shape) + ", rank 2 by construction");
    println("");

    // -----------------------------------------------------------------------
    // 1. the 10 decomposers
    // -----------------------------------------------------------------------
    println("1. decomposers -> 2 components (output shape, and what they report)");
    println("   " + u.pad_right("transformer", 24) + u.pad_right("shape", 12) + "reported");

    // PCA is the reference: it should show ~100% of the variance in 2 of 6.
    let pca = PCA(2, false);
    let Zp = pca.fit_transform(X);
    println("   " + u.pad_right("PCA", 24) + u.pad_right(string(Zp.shape), 12) +
            "explained " + u.fmt_float(pca.explained_variance_ratio_[0] +
                                        pca.explained_variance_ratio_[1], 4) + " of variance");

    // IncrementalPCA processes the same matrix in batches; on a 200-row matrix
    // the answer should match PCA to three decimals.
    let ipca = IncrementalPCA(2, 50, false);
    let Zi = ipca.fit_transform(X);
    println("   " + u.pad_right("IncrementalPCA", 24) + u.pad_right(string(Zi.shape), 12) +
            "explained " + u.fmt_float(ipca.explained_variance_ratio_[0] +
                                       ipca.explained_variance_ratio_[1], 4) + " of variance");

    // KernelPCA is non-linear: it can separate structure that PCA cannot, but
    // it has no explained-variance ratio to report.
    let kpca = KernelPCA(2, "rbf", null, 3, 1.0, 1);
    println("   " + u.pad_right("KernelPCA", 24) +
            u.pad_right(string(kpca.fit_transform(X).shape), 12) + "kernel space, no ratio");

    // SparsePCA trades variance for interpretability: each component loads on
    // few original columns.
    let spca = SparsePCA(2, 1.0, 0.1, 100, 1.0e-5, 1);
    println("   " + u.pad_right("SparsePCA", 24) +
            u.pad_right(string(spca.fit_transform(X).shape), 12) + "sparse loadings");

    // TruncatedSVD is the one that works on count matrices too (no centring).
    let tsvd = TruncatedSVD(2, 1);
    println("   " + u.pad_right("TruncatedSVD", 24) +
            u.pad_right(string(tsvd.fit_transform(X).shape), 12) + "no centring, LSA-style");

    // FastICA recovers statistically independent sources rather than
    // orthogonal directions of variance.
    let ica = FastICA(2, 200, 1.0e-4, 1);
    println("   " + u.pad_right("FastICA", 24) +
            u.pad_right(string(ica.fit_transform(X).shape), 12) + "independent sources");

    // FactorAnalysis models the noise explicitly — the closest thing here to
    // the generative story we actually used.
    let fa = FactorAnalysis(2, 300, 1.0e-5, 1);
    println("   " + u.pad_right("FactorAnalysis", 24) +
            u.pad_right(string(fa.fit_transform(X).shape), 12) + "latent + noise model");

    // NMF requires non-negative input, so it gets a shifted copy.
    let nonneg = list();
    i = 0;
    while i < 200 {
        nonneg.push(list(float(rows[i][0]) + 4.0, float(rows[i][1]) + 4.0,
                         float(rows[i][2]) + 4.0, float(rows[i][3]) + 4.0,
                         float(rows[i][4]) + 4.0, float(rows[i][5]) + 4.0));
        i += 1;
    }
    let Xnn = u.from_rows(nonneg, 6);
    let nmf = NMF(2, 200, 1.0e-4, 0.0, 1);
    println("   " + u.pad_right("NMF", 24) +
            u.pad_right(string(nmf.fit_transform(Xnn).shape), 12) +
            "additive parts, needs x >= 0");

    // RandomProjection is the cheap option: Johnson-Lindenstrauss says
    // pairwise distances survive, and nothing else does. The bound needs the
    // target dimension to grow like log(n)/eps^2, so 4 components is a fair
    // setting here and 2 is not — the correlation below shows the difference.
    let rp = RandomProjection(4, 1.0, 1);
    println("   " + u.pad_right("RandomProjection(4)", 24) +
            u.pad_right(string(rp.fit_transform(X).shape), 12) + "distances preserved");

    // FeatureAgglomeration merges columns instead of projecting them, so the
    // output columns are still interpretable as groups of originals.
    let fagg = FeatureAgglomeration(3, "ward", "mean", "euclidean");
    println("   " + u.pad_right("FeatureAgglomeration", 24) +
            u.pad_right(string(fagg.fit_transform(X).shape), 12) + "column clusters");

    // how much does the projection cost?
    println("");
    println("   reconstruction: PCA(2) of 6 columns keeps " +
            u.fmt_float(pca.explained_variance_ratio_[0] + pca.explained_variance_ratio_[1], 4) +
            " of the variance");
    let rp2 = RandomProjection(2, 1.0, 1);
    println("   distance correlation, RandomProjection 4 components = " +
            u.fmt_float(distance_correlation(X, rp.transform(X)), 4) +
            ", 2 components = " + u.fmt_float(distance_correlation(X, rp2.fit_transform(X)), 4) +
            "   (1.0 = perfect)");
    println("   two components is below the Johnson-Lindenstrauss threshold for" +
            " 200 points, which is why the second number collapses.");
    println("");

    // -----------------------------------------------------------------------
    // 2. feature construction and selection
    // -----------------------------------------------------------------------
    // A different dataset: 6 columns, of which 2 carry the signal, 1 is weak
    // and 3 are noise. The selectors should keep the first two.
    let srows = list();
    let sy = list();
    i = 0;
    while i < 200 {
        let a = rng.normal();
        let b = rng.normal();
        srows.push(list(a, b,
                        0.35 * a + rng.normal() * 0.5,   // weak
                        rng.normal(), rng.normal(), rng.normal()));  // noise
        sy.push(2.0 * a - 1.5 * b + rng.normal() * 0.2);
        i += 1;
    }
    let Xs = u.from_rows(srows, 6);
    let ys = u.from_list(sy);
    println("2. feature selection on 6 columns (x0, x1 signal; x2 weak; x3-x5 noise)");
    println("   " + u.pad_right("selector", 30) + u.pad_right("kept", 10) + "columns");

    // construction first — these add columns rather than choose them
    let inter = InteractionFeatures(null);
    println("   " + u.pad_right("InteractionFeatures", 30) +
            u.pad_right(string(inter.fit_transform(Xs).shape[1]), 10) +
            "all 15 pairwise products appended");

    let inter2 = InteractionFeatures(4);
    println("   " + u.pad_right("InteractionFeatures(4)", 30) +
            u.pad_right(string(inter2.fit_transform(Xs).shape[1]), 10) +
            "capped at 4 products");

    // FeatureExtractor is the cheap subset: it just keeps named columns
    let ext = FeatureExtractor(list(0, 1, 2));
    println("   " + u.pad_right("FeatureExtractor", 30) +
            u.pad_right(string(ext.fit_transform(Xs).shape[1]), 10) + "x0, x1, x2");

    // CategoricalTransformer expands integer-coded columns
    let catX = list();
    i = 0;
    while i < 60 {
        catX.push(list(float(i % 3), float(i % 2), rng.normal()));
        i += 1;
    }
    let cat = CategoricalTransformer(list(0, 1), "onehot");
    println("   " + u.pad_right("CategoricalTransformer", 30) +
            u.pad_right(string(cat.fit_transform(u.from_rows(catX, 3)).shape[1]), 10) +
            "2 categorical columns expanded");

    // FeatureCrosses combines two categorical columns into one interaction key
    let cross = FeatureCrosses(list(0, 1));
    println("   " + u.pad_right("FeatureCrosses", 30) +
            u.pad_right(string(cross.fit_transform(u.from_rows(catX, 3)).shape[1]), 10) +
            "3x2 combinations -> one column");

    // now the supervised selectors
    let vt = VarianceThreshold(0.9);
    println("   " + u.pad_right("VarianceThreshold(0.9)", 30) +
            u.pad_right(string(vt.fit_transform(Xs).shape[1]), 10) +
            "drops low-variance columns");

    let kb = SelectKBest("f_regression", 2);
    println("   " + u.pad_right("SelectKBest(f_regression, 2)", 30) +
            u.pad_right(string(kb.fit_transform(Xs, ys).shape[1]), 10) +
            "top 2 by F score");

    let sp2 = SelectPercentile("f_regression", 40.0);
    println("   " + u.pad_right("SelectPercentile(40%)", 30) +
            u.pad_right(string(sp2.fit_transform(Xs, ys).shape[1]), 10) +
            "top 40% by F score");

    let sfm = SelectFromModel(Ridge(1.0, true), 0.05);
    println("   " + u.pad_right("SelectFromModel(Ridge)", 30) +
            u.pad_right(string(sfm.fit_transform(Xs, ys).shape[1]), 10) +
            "coefficient above threshold");

    let rfe = RFE(Ridge(1.0, true), 3, 1);
    println("   " + u.pad_right("RFE(Ridge, 3)", 30) +
            u.pad_right(string(rfe.fit_transform(Xs, ys).shape[1]), 10) +
            "recursive elimination");

    let rfecv = RFECV(Ridge(1.0, true), 1, 1, 3, "r2");
    println("   " + u.pad_right("RFECV(Ridge)", 30) +
            u.pad_right(string(rfecv.fit_transform(Xs, ys).shape[1]), 10) +
            "elimination + CV choice");

    let sfs = SequentialFeatureSelector(Ridge(1.0, true), 2, "forward", 3, "r2");
    println("   " + u.pad_right("SequentialFeatureSelector", 30) +
            u.pad_right(string(sfs.fit_transform(Xs, ys).shape[1]), 10) +
            "greedy forward search");
    println("");

    // -----------------------------------------------------------------------
    // 3. does the selection actually help?
    // -----------------------------------------------------------------------
    // Selection only pays when the noise actually costs something, so this
    // block uses a deliberately hostile shape: 30 rows and 18 columns, of which
    // exactly 2 carry signal. A linear model has more parameters than samples.
    println("3. effect on a downstream model (5-fold CV R2, n = 30, 18 columns)");
    let wrows = list();
    let wy = list();
    i = 0;
    while i < 30 {
        let a = rng.normal();
        let b = rng.normal();
        let row = list(a, b);
        let j = 0;
        while j < 16 {
            row.push(rng.normal());
            j += 1;
        }
        wrows.push(row);
        wy.push(2.0 * a - 1.5 * b + rng.normal() * 0.2);
        i += 1;
    }
    let Xw = u.from_rows(wrows, 18);
    let yw = u.from_list(wy);
    println("   all 18 columns            " + u.fmt_float(cv_r2(Xw, yw), 4));
    let kw = SelectKBest("f_regression", 2);
    println("   SelectKBest(2)            " + u.fmt_float(cv_r2(kw.fit_transform(Xw, yw), yw), 4));
    let ew = FeatureExtractor(list(0, 1));
    println("   keep x0,x1 (the truth)    " + u.fmt_float(cv_r2(ew.fit_transform(Xw), yw), 4));
    println("   with more columns than rows the extra columns are pure variance:" +
            " keeping only the two signal columns is the difference between a" +
            " model that generalises and one that memorises.");
    println("");
    println("done");
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// Mean 5-fold R2 of a Ridge on (X, y). Written out rather than imported so the
/// example has no hidden machinery.
fn cv_r2(X, y) -> float {
    let n = int(X.shape[0]);
    let folds = u.kfold_indices(n, 5, true, u.random_state(4));
    let acc = 0.0;
    let f = 0;
    while f < len(folds) {
        let te = folds[f];
        let tr = list();
        let g = 0;
        while g < len(folds) {
            if g != f {
                let q = 0;
                while q < len(folds[g]) {
                    tr.push(folds[g][q]);
                    q += 1;
                }
            }
            g += 1;
        }
        let m = Ridge(1.0, true);
        m.fit(u.take_rows(X, tr), u.take_rows(y, tr));
        acc += met.r2_score(u.take_rows(y, te), m.predict(u.take_rows(X, te)));
        f += 1;
    }
    return u.safe_div(acc, float(len(folds)));
}

/// Pearson correlation between the pairwise distances of the original and the
/// projected data — the quantity Johnson-Lindenstrauss promises to preserve.
fn distance_correlation(A, B) -> float {
    let n = int(A.shape[0]);
    let da = list();
    let db = list();
    let i = 0;
    while i < n {
        let j = i + 1;
        while j < n {
            da.push(u.euclidean(u.row_list(A, i, int(A.shape[1])),
                                u.row_list(A, j, int(A.shape[1]))));
            db.push(u.euclidean(u.row_list(B, i, int(B.shape[1])),
                                u.row_list(B, j, int(B.shape[1]))));
            j += 1;
        }
        i += 1;
    }
    let ma = ll.mean(u.from_list(da), null);
    let mb = ll.mean(u.from_list(db), null);
    let sab = 0.0;
    let saa = 0.0;
    let sbb = 0.0;
    let k = 0;
    while k < len(da) {
        sab += (da[k] - ma) * (db[k] - mb);
        saa += (da[k] - ma) * (da[k] - ma);
        sbb += (db[k] - mb) * (db[k] - mb);
        k += 1;
    }
    return u.safe_div(sab, sqrt(saa * sbb));
}
