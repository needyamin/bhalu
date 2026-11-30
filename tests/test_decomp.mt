// t_decomp.mt — smoke test for the decomposition / reduction transformers.
import "landlord/lib" as ll;
import "src/utils" as u;
import { RandomState } from "src/utils";
import "src/core" as core;
import { BaseTransformer } from "src/core";
import "src/decomposition" as D;
import { PCA, IncrementalPCA, KernelPCA, SparsePCA, TruncatedSVD,
         FastICA, FactorAnalysis, NMF, RandomProjection,
         FeatureAgglomeration } from "src/decomposition";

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
    let rng = RandomState(13);
    // 5-D data with two dominant directions plus small noise
    let rows = list();
    let i = 0;
    while i < 200 {
        let a = rng.normal();
        let b = rng.normal();
        rows.push(list(
            2.0 * a + 0.1 * rng.normal(),
            1.5 * a + 0.1 * rng.normal(),
            -1.0 * a + 0.2 * rng.normal(),
            1.0 * b + 0.1 * rng.normal(),
            0.8 * b + 0.1 * rng.normal()
        ));
        i += 1;
    }
    let X = u.from_rows(rows, 5);
    print("data: " + string(X.shape));

    // ---- PCA
    let p = PCA(2, false);
    let Z = p.fit_transform(X);
    print(pad("PCA", 26) + " shape=" + string(Z.shape)
        + " evr=" + string(round(p.explained_variance_ratio_[0], 4))
        + "," + string(round(p.explained_variance_ratio_[1], 4))
        + " cum=" + string(round(p.cumulative_variance_ratio()[1], 4)));
    let Xr = p.inverse_transform(Z);
    print(pad("PCA inverse", 26) + " rmse=" + string(round(rmse(X, Xr), 4)));

    let pw = PCA(2, true);
    let Zw = pw.fit_transform(X);
    let v0 = col_var(Zw, 0);
    let v1 = col_var(Zw, 1);
    print(pad("PCA whiten", 26) + " colvar=" + string(round(v0, 3)) + "," + string(round(v1, 3)));

    // ---- IncrementalPCA
    let ip = IncrementalPCA(2, 25, false);
    let Zi = ip.fit_transform(X);
    print(pad("IncrementalPCA", 26) + " shape=" + string(Zi.shape)
        + " seen=" + string(ip.n_samples_seen_)
        + " evr=" + string(round(ip.explained_variance_ratio_[0], 4)));

    // ---- TruncatedSVD
    let ts = TruncatedSVD(2, 3);
    let Zt = ts.fit_transform(X);
    print(pad("TruncatedSVD", 26) + " shape=" + string(Zt.shape)
        + " ratio=" + string(round(ts.explained_variance_ratio_[0], 4)));

    // ---- KernelPCA
    let kp = KernelPCA(2, "rbf", null, 3, 1.0, 7);
    let Zk = kp.fit_transform(X);
    print(pad("KernelPCA", 26) + " shape=" + string(Zk.shape)
        + " err=" + string(round(kp.reconstruction_error(X), 4)));

    // ---- SparsePCA
    let sp = SparsePCA(2, 0.5, 0.1, 60, 1.0e-5, 7);
    sp.fit(X);
    print(pad("SparsePCA", 26) + " sparsity=" + string(round(sp.sparsity_[0], 3))
        + " iters=" + string(sp.n_iter_) + " conv=" + string(sp.converged_));

    // ---- FastICA: mix two independent sources
    let mix_rows = list();
    let m = 0;
    while m < 300 {
        let s1 = rng.uniform(-1.0, 1.0);
        let s2 = rng.normal();
        mix_rows.push(list(1.0 * s1 + 0.5 * s2, 0.4 * s1 + 1.0 * s2, 0.2 * s1 - 0.8 * s2));
        m += 1;
    }
    let Mx = u.from_rows(mix_rows, 3);
    let ica = FastICA(2, 400, 1.0e-5, 7);
    let S = ica.fit_transform(Mx);
    print(pad("FastICA", 26) + " shape=" + string(S.shape)
        + " iters=" + string(ica.n_iter_) + " conv=" + string(ica.converged_));

    // ---- FactorAnalysis
    let fa = FactorAnalysis(2, 200, 1.0e-5, 7);
    let F = fa.fit_transform(X);
    print(pad("FactorAnalysis", 26) + " shape=" + string(F.shape)
        + " loglike=" + string(round(fa.loglike_, 1))
        + " noise0=" + string(round(fa.noise_variance_[0], 4)));

    // ---- NMF on non-negative data
    let nrows = list();
    let q = 0;
    while q < 120 {
        let a = rng.uniform(0.0, 1.0);
        let b = rng.uniform(0.0, 1.0);
        nrows.push(list(3.0 * a + 0.1 * b, 2.0 * a + 0.2 * b, 0.1 * a + 3.0 * b, 0.2 * a + 2.5 * b));
        q += 1;
    }
    let Xn = u.from_rows(nrows, 4);
    let nmf = NMF(2, 300, 1.0e-5, 0.0, 7);
    let Wm = nmf.fit_transform(Xn);
    print(pad("NMF", 26) + " W=" + string(Wm.shape)
        + " err=" + string(round(nmf.reconstruction_err_, 4)));
    let Xnr = nmf.inverse_transform(Wm);
    print(pad("NMF inverse", 26) + " rmse=" + string(round(rmse(Xn, Xnr), 4)));

    // ---- RandomProjection
    let rp = RandomProjection(2, 1.0, 7);
    let Zr = rp.fit_transform(X);
    print(pad("RandomProjection", 26) + " shape=" + string(Zr.shape));
    let rps = RandomProjection(3, 0.5, 7);
    let Zrs = rps.fit_transform(X);
    print(pad("RandomProjection sparse", 26) + " shape=" + string(Zrs.shape));

    // ---- FeatureAgglomeration
    let fa2 = FeatureAgglomeration(3, "average", "mean", "euclidean");
    let Za = fa2.fit_transform(X);
    print(pad("FeatureAgglomeration", 26) + " shape=" + string(Za.shape)
        + " sizes=" + string(fa2.cluster_sizes_));
    let Xb = fa2.inverse_transform(Za);
    print(pad("FeatureAgglomeration inv", 26) + " shape=" + string(Xb.shape));

    print("");
    print("--- clone / params ---");
    let c1 = p.clone();
    print("clone=" + c1.kind() + " n_components=" + string(c1.get_params()["n_components"])
        + " fitted=" + string(c1.is_fitted()));
    print("done");
}

fn rmse(A, B) -> float {
    let n = len(A.data);
    let s = 0.0;
    let i = 0;
    while i < n {
        let d = A.data[i] - B.data[i];
        s += d * d;
        i += 1;
    }
    return sqrt(s / float(n));
}

fn col_var(A, j: int) -> float {
    let n = A.shape[0];
    let d = A.shape[1];
    let s = 0.0;
    let i = 0;
    while i < n {
        let v = A.data[i * d + j];
        s += v * v;
        i += 1;
    }
    return s / float(n);
}
