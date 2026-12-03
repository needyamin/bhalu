// examples/07_preprocessing.mt — every transformer in `ml/preprocessing`.
//
//   spid3r run examples/07_preprocessing.mt
//
// The point of this file is breadth: one short, real call per class, so you can
// see what each transformer does to the same small dataset. Nothing here is a
// fragment — the whole file is a program.
//
//   7 scalers       Standard, MinMax, Robust, MaxAbs, Normalizer,
//                   QuantileTransformer, PowerTransformer
//   7 encoders      LabelEncoder, OneHotEncoder, OrdinalEncoder, TargetEncoder,
//                   BinaryEncoder, FrequencyEncoder, LabelBinarizer
//   4 imputers      SimpleImputer, KNNImputer, IterativeImputer, MissingIndicator
//   6 constructors  PolynomialFeatures, Binarizer, KBinsDiscretizer,
//                   FunctionTransformer, OutlierClipper, SMOTE
//
// Every transformer follows the same contract, which is why the loops below can
// treat them interchangeably: `fit(X)`, `transform(X)`, `fit_transform(X)`,
// `inverse_transform(X)` where it is meaningful, and `get_feature_names_out()`.

import "landlord/lib" as ll;
import "src/utils" as u;
import { RandomState } from "src/utils";
import "src/preprocessing" as pp;
import {
    StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler, Normalizer,
    QuantileTransformer, PowerTransformer,
    LabelEncoder, OneHotEncoder, OrdinalEncoder, TargetEncoder,
    BinaryEncoder, FrequencyEncoder, LabelBinarizer,
    SimpleImputer, KNNImputer, IterativeImputer, MissingIndicator,
    PolynomialFeatures, Binarizer, KBinsDiscretizer, FunctionTransformer,
    OutlierClipper, SMOTE
} from "src/preprocessing";
import "src/metrics" as met;

fn main() {
    println("SPID3R ML " + u.ML_VERSION + " — preprocessing");
    println("");

    // -----------------------------------------------------------------------
    // the one dataset everything below is applied to
    // -----------------------------------------------------------------------
    let rng = RandomState(707);
    let rows = list();
    let ys = list();
    let i = 0;
    while i < 200 {
        // deliberately heavy tails and a wildly different scale per column:
        // that is what makes the choice of scaler matter at all
        let a = rng.normal() * 12.0 + 40.0;      // mean 40, sd 12
        let b = rng.normal() * 0.02;             // tiny
        let c = exp(rng.normal());               // positive, right-skewed
        let d = rng.normal();                    // already standard
        rows.push(list(a, b, c, d));
        ys.push(3.0 * d - 0.5 * c + rng.normal() * 0.3);
        i += 1;
    }
    let X = u.from_rows(rows, 4);
    let y = u.from_list(ys);
    println("dataset: " + string(X.shape) + "   column means = " + row_string(column_means(X), 4));
    println("");

    // -----------------------------------------------------------------------
    // 1. scalers — same input, seven different definitions of "comparable"
    // -----------------------------------------------------------------------
    println("1. scalers (first row after fit_transform)");
    println("   " + u.pad_right("transformer", 24) + u.pad_right("row 0", 42) +
            u.pad_left("col0 sd", 10));

    let scalers = list();
    scalers.push(StandardScaler(true, true));
    scalers.push(MinMaxScaler(0.0, 1.0));
    scalers.push(RobustScaler(true, true, 25.0, 75.0));
    scalers.push(MaxAbsScaler());
    scalers.push(Normalizer("l2"));
    scalers.push(QuantileTransformer(50, "uniform", 200, 1));
    scalers.push(PowerTransformer("yeo-johnson", true));

    let s = 0;
    while s < len(scalers) {
        let tr = scalers[s];
        let Z = tr.fit_transform(X);
        println("   " + u.pad_right(tr.kind(), 24) + u.pad_right(row_string(row_of(Z, 0), 3), 42) +
                u.pad_left(u.fmt_float(std_of(column_of(Z, 0)), 4), 10));
        s += 1;
    }

    // StandardScaler is the only one whose inverse round-trips to floating
    // point exactness; the others are information-preserving but not exactly
    // invertible in the presence of clamping.
    let sc = StandardScaler();
    let Zs = sc.fit_transform(X);
    let back = sc.inverse_transform(Zs);
    println("");
    println("   StandardScaler round-trip max |error| = " +
            u.fmt_float(max_abs_diff(X, back), 12));

    // Normalizer is a row operation, not a column one — it ignores fit entirely
    let nz = Normalizer("l2");
    let Zn = nz.fit_transform(X);
    println("   Normalizer: row 0 L2 norm before = " + u.fmt_float(l2(row_of(X, 0)), 4) +
            "  after = " + u.fmt_float(l2(row_of(Zn, 0)), 4));
    println("");

    // -----------------------------------------------------------------------
    // 2. encoders — label, category and target space
    // -----------------------------------------------------------------------
    println("2. encoders");

    // LabelEncoder: 1-D labels -> integer codes, and back
    let le = LabelEncoder();
    let codes = le.fit_transform(list(2.0, 1.0, 2.0, 3.0, 1.0));
    println("   LabelEncoder      classes = " + string(le.classes_) +
            "  codes = " + string(to_ints(codes)));
    println("   LabelEncoder      inverse = " + string(to_ints(le.inverse_transform(codes))));

    // OneHotEncoder: integer-valued columns -> indicator columns
    let cats = list(list(0.0, 1.0), list(1.0, 0.0), list(2.0, 1.0), list(0.0, 0.0));
    let oh = OneHotEncoder(false, "ignore", null, null);
    let Xoh = oh.fit_transform(cats);
    println("   OneHotEncoder     " + string(Xoh.shape) + "  names = " +
            string(oh.get_feature_names_out()));

    // drop_first=true avoids the collinearity that bites linear models
    let ohd = OneHotEncoder(true, "ignore", null, null);
    println("   OneHotEncoder     drop_first -> " + string(ohd.fit_transform(cats).shape));

    // OrdinalEncoder: categories -> 0..k-1 per column, unknown -> unknown_value
    let oe = OrdinalEncoder("use_encoded_value", -1.0);
    let Xoe = oe.fit_transform(list(list(5.0), list(7.0), list(5.0), list(9.0)));
    println("   OrdinalEncoder    " + string(Xoe.shape) + "  " + string(to_ints(Xoe)));

    // BinaryEncoder: k categories -> ceil(log2 k) columns, no dummy explosion
    let be = BinaryEncoder();
    let Xbe = be.fit_transform(list(list(0.0), list(1.0), list(2.0), list(3.0), list(4.0)));
    println("   BinaryEncoder     5 categories -> " + string(Xbe.shape[1]) + " columns");

    // FrequencyEncoder: replace each category by how often it occurs
    let fe = FrequencyEncoder();
    let Xfe = fe.fit_transform(list(list(0.0), list(0.0), list(1.0), list(2.0)));
    println("   FrequencyEncoder  counts = " + row_string(column_of(Xfe, 0), 4));

    // TargetEncoder: replace each category by the smoothed mean of y — this is
    // a supervised transformer, so it needs y, and it must be fit inside a CV
    // fold (cv > 0 makes it do that internally) or it leaks.
    let cat_col = list();
    i = 0;
    while i < 200 {
        let g = float(i % 4);
        cat_col.push(list(g));
        i += 1;
    }
    let te = TargetEncoder(2.0, 0, 3);
    let Xte_enc = te.fit_transform(cat_col, y);
    println("   TargetEncoder     encodings = " + string(te.encodings_[0]) +
            "  (global mean " + u.fmt_float(te.global_mean_, 3) + ")");
    println("   TargetEncoder     one category column in, " + string(Xte_enc.shape[1]) +
            " out; row 0 = " + u.fmt_float(Xte_enc.data[0], 3));

    // LabelBinarizer: 1-D labels -> one-vs-all indicator matrix
    let lb = LabelBinarizer(null);
    lb.fit(list(0.0, 1.0, 2.0, 1.0), null);
    println("   LabelBinarizer    classes = " + string(lb.classes_) +
            "  -> " + string(lb.transform(list(0.0, 1.0, 2.0)).shape));
    println("");

    // -----------------------------------------------------------------------
    // 3. imputers — what to do about missing values
    // -----------------------------------------------------------------------
    println("3. imputers (4 columns, 14 missing cells)");
    let miss = list();
    i = 0;
    while i < 40 {
        let a = rng.normal();
        let b = rng.normal() * 3.0;
        let c = rng.normal() + 1.0;
        let d = rng.normal() * 0.5;
        // scatter NaNs through three of the four columns
        if i % 7 == 0 {
            a = nan();
        }
        if i % 11 == 0 {
            b = nan();
        }
        if i % 13 == 0 {
            c = nan();
        }
        miss.push(list(a, b, c, d));
        i += 1;
    }
    let Xm = u.from_rows(miss, 4);
    println("   " + u.pad_right("imputer", 30) + u.pad_left("NaNs in", 8) +
            u.pad_left("NaNs out", 10) + "   first imputed row");
    println("   " + u.pad_right("(raw)", 30) + u.pad_left(string(count_nan(Xm)), 8) +
            u.pad_left("-", 10) + "   " + row_string(row_of(Xm, 0), 3));

    let imputers = list();
    imputers.push(SimpleImputer("mean", null, false));
    imputers.push(SimpleImputer("median", null, false));
    imputers.push(SimpleImputer("most_frequent", null, false));
    imputers.push(SimpleImputer("constant", 0.0, false));
    imputers.push(KNNImputer(3, "uniform"));
    imputers.push(IterativeImputer(5, 1.0e-3, 1.0));

    let m = 0;
    while m < len(imputers) {
        let tr = imputers[m];
        let Zi = tr.fit_transform(Xm);
        let label = tr.kind();
        if tr.kind() == "SimpleImputer" {
            label = "SimpleImputer(" + tr._params["strategy"] + ")";
        }
        println("   " + u.pad_right(label, 30) + u.pad_left(string(count_nan(Xm)), 8) +
                u.pad_left(string(count_nan(Zi)), 10) + "   " + row_string(row_of(Zi, 0), 3));
        m += 1;
    }

    // MissingIndicator keeps the "was it missing" signal as a feature, which is
    // often more informative than the imputed value itself.
    let mi = MissingIndicator("all");
    let Xi = mi.fit_transform(Xm);
    println("   " + u.pad_right("MissingIndicator", 30) + u.pad_left(string(count_nan(Xm)), 8) +
            u.pad_left(string(count_nan(Xi)), 10) + "   " + row_string(row_of(Xi, 0), 0) +
            "  (1 = was missing)");
    println("");

    // -----------------------------------------------------------------------
    // 4. feature construction
    // -----------------------------------------------------------------------
    println("4. feature construction");

    // PolynomialFeatures: degree-2 expansion of 4 columns -> 15 columns
    let pf = PolynomialFeatures(2, false, true);
    let Xp = pf.fit_transform(X);
    println("   PolynomialFeatures  " + string(X.shape) + " -> " + string(Xp.shape) +
            "  names[0:4] = " + string(slice(pf.get_feature_names_out(), 0, 4)));

    // interaction_only=true drops the squares, keeping x_i*x_j only
    let pfi = PolynomialFeatures(2, true, false);
    println("   PolynomialFeatures  interaction_only -> " + string(pfi.fit_transform(X).shape));

    // Binarizer: threshold a column at a value (useful for counts and spikes)
    let bin = Binarizer(0.0);
    let Xb = bin.fit_transform(u.from_rows(rows, 4));
    println("   Binarizer(0)        " + string(Xb.shape) + "  row 0 = " +
            row_string(row_of(Xb, 0), 4));

    // KBinsDiscretizer: quantile bins turn a continuous column into ordinals
    let kb = KBinsDiscretizer(5, "ordinal", "quantile");
    let Xk = kb.fit_transform(X);
    println("   KBinsDiscretizer    " + string(Xk.shape) + "  row 0 = " +
            row_string(row_of(Xk, 0), 4) + "  (bin index per column)");

    // encode="onehot" gives one column per bin instead
    let kbo = KBinsDiscretizer(4, "onehot", "uniform");
    println("   KBinsDiscretizer    onehot -> " + string(kbo.fit_transform(X).shape));

    // FunctionTransformer: any function of the matrix, with an inverse. The
    // callable receives an NDArray and must return one (or a list of rows).
    let ft = FunctionTransformer(fn(A) { return scale_matrix(A, 2.0); },
                                 fn(A) { return scale_matrix(A, 0.5); }, true);
    let Xf = ft.fit_transform(X);
    let Xf_back = ft.inverse_transform(Xf);
    println("   FunctionTransformer x -> 2x -> x/2, round-trip error = " +
            u.fmt_float(max_abs_diff(X, Xf_back), 10));

    // OutlierClipper: winsorise the tails at the 5th/95th percentile
    let oc = OutlierClipper(0.05, 0.05);
    let Xo = oc.fit_transform(X);
    println("   OutlierClipper      max of col 0 before = " + u.fmt_float(max_of(column_of(X, 0)), 3) +
            "  after = " + u.fmt_float(max_of(column_of(Xo, 0)), 3));
    println("");

    // -----------------------------------------------------------------------
    // 5. SMOTE — resampling, not transformation
    // -----------------------------------------------------------------------
    // SMOTE is the one class here that is not a transformer: it changes the
    // number of rows and needs y, so it exposes `fit_resample(X, y)`.
    println("5. SMOTE (class imbalance)");
    let imbalanced_X = list();
    let imbalanced_y = list();
    i = 0;
    while i < 120 {
        // 100 negatives, 20 positives — a 5:1 skew
        let cls = 1.0;
        let shift = 0.0;
        if i < 20 {
            shift = 2.0;
        } else {
            cls = 0.0;
        }
        imbalanced_X.push(list(rng.normal() + shift, rng.normal() + shift));
        imbalanced_y.push(cls);
        i += 1;
    }
    let sm = SMOTE(5, 9);
    let res = sm.fit_resample(u.from_rows(imbalanced_X, 2), u.from_list(imbalanced_y));
    println("   before: " + string(u.from_rows(imbalanced_X, 2).shape) +
            "  positives = " + string(count_equal(imbalanced_y, 1.0)));
    println("   after:  " + string(res["X"].shape) +
            "  positives = " + string(count_equal(to_list(res["y"]), 1.0)));
    println("   the minority class is now synthesised up to parity, not duplicated —" +
            " each new row is a random point on a segment between two real positives.");
    println("");
    println("done");
}

// ---------------------------------------------------------------------------
// small helpers — Spid3r prints floats as full binary expansions, so every
// numeric column here goes through u.fmt_float
// ---------------------------------------------------------------------------

fn row_string(vals: list, nd: int) -> string {
    let out = "[";
    let i = 0;
    while i < len(vals) {
        if i > 0 {
            out += ", ";
        }
        out += fmt_any(vals[i], nd);
        i += 1;
    }
    return out + "]";
}

/// `u.fmt_float` refuses NaN (it compares against zero), and this file prints
/// rows that are *supposed* to contain missing values, so format them here.
fn fmt_any(v, nd: int) -> string {
    let f = float(v);
    if f != f {
        return "NaN";
    }
    return u.fmt_float(f, nd);
}

fn row_of(A, r: int) -> list {
    return u.row_list(A, r, int(A.shape[1]));
}

/// Multiply every entry of a matrix by `k`, returning a fresh NDArray — the
/// shape FunctionTransformer's callable has to have.
fn scale_matrix(A, k: float) {
    let nr = int(A.shape[0]);
    let nc = int(A.shape[1]);
    let rows = list();
    let i = 0;
    while i < nr {
        let row = u.row_list(A, i, nc);
        let j = 0;
        while j < nc {
            row[j] = float(row[j]) * k;
            j += 1;
        }
        rows.push(row);
        i += 1;
    }
    return u.from_rows(rows, nc);
}

fn column_of(A, j: int) -> list {
    let out = list();
    let nr = int(A.shape[0]);
    let nc = int(A.shape[1]);
    let i = 0;
    while i < nr {
        out.push(float(A.data[i * nc + j]));
        i += 1;
    }
    return out;
}

fn column_means(A) -> list {
    let out = list();
    let j = 0;
    while j < int(A.shape[1]) {
        out.push(ll.mean(u.from_list(column_of(A, j)), null));
        j += 1;
    }
    return out;
}

fn std_of(xs: list) -> float {
    let n = len(xs);
    let mu = 0.0;
    let i = 0;
    while i < n {
        mu += xs[i];
        i += 1;
    }
    mu = u.safe_div(mu, float(n));
    let ss = 0.0;
    i = 0;
    while i < n {
        let d = xs[i] - mu;
        ss += d * d;
        i += 1;
    }
    return sqrt(u.safe_div(ss, float(n - 1)));
}

fn max_of(xs: list) -> float {
    let best = xs[0];
    let i = 1;
    while i < len(xs) {
        if xs[i] > best {
            best = xs[i];
        }
        i += 1;
    }
    return best;
}

fn l2(xs: list) -> float {
    let s = 0.0;
    let i = 0;
    while i < len(xs) {
        s += xs[i] * xs[i];
        i += 1;
    }
    return sqrt(s);
}

fn max_abs_diff(A, B) -> float {
    let best = 0.0;
    let i = 0;
    while i < len(A.data) {
        let d = abs(A.data[i] - B.data[i]);
        if d > best {
            best = d;
        }
        i += 1;
    }
    return best;
}

fn count_nan(A) -> int {
    let c = 0;
    let i = 0;
    while i < len(A.data) {
        if A.data[i] != A.data[i] {
            c += 1;
        }
        i += 1;
    }
    return c;
}

fn count_equal(xs: list, want: float) -> int {
    let c = 0;
    let i = 0;
    while i < len(xs) {
        if float(xs[i]) == want {
            c += 1;
        }
        i += 1;
    }
    return c;
}

fn to_ints(A) -> list {
    let out = list();
    let i = 0;
    while i < len(A.data) {
        out.push(int(A.data[i]));
        i += 1;
    }
    return out;
}

fn to_list(A) -> list {
    let out = list();
    let i = 0;
    while i < len(A.data) {
        out.push(A.data[i]);
        i += 1;
    }
    return out;
}

fn slice(xs: list, a: int, b: int) -> list {
    let out = list();
    let i = a;
    while i < b and i < len(xs) {
        out.push(xs[i]);
        i += 1;
    }
    return out;
}
