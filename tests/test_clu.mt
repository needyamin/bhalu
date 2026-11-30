// t_clu.mt — smoke test for the 15 clustering algorithms.
import "landlord/lib" as ll;
import "src/utils" as u;
import { RandomState } from "src/utils";
import "src/core" as core;
import { BaseClusterer } from "src/core";
import "src/cluster" as cl;
import { KMeans, MiniBatchKMeans, KMedoids, DBSCAN, HDBSCAN, OPTICS,
         AgglomerativeClustering, HierarchicalClustering, SpectralClustering,
         MeanShift, AffinityPropagation, BIRCH, GaussianMixture, FuzzyCMeans,
         BisectingKMeans } from "src/cluster";
import "src/metrics" as met;

fn pad(name: string, w: int) -> string {
    let s = name;
    while len(s) < w {
        s = s + " ";
    }
    return s;
}

fn main() {
    let rng = RandomState(7);
    // three well separated 2-D blobs
    let rows = list();
    let centres = list(list(-6.0, -6.0), list(0.0, 6.0), list(7.0, -3.0));
    let c = 0;
    while c < 3 {
        let i = 0;
        while i < 30 {
            let x = centres[c][0] + rng.normal();
            let y = centres[c][1] + rng.normal();
            rows.push(list(x, y));
            i += 1;
        }
        c += 1;
    }
    let X = u.from_rows(rows, 2);
    print("data: " + string(X.shape));

    let models = list();
    models.push(KMeans(3, 300, 1.0e-4, 10, "k-means++", 7));
    models.push(MiniBatchKMeans(3, 60, 30, 1.0e-4, 3, "k-means++", 7));
    models.push(KMedoids(3, 100, "euclidean", 7));
    models.push(DBSCAN(1.5, 4, "euclidean"));
    models.push(HDBSCAN(5, 5, "euclidean"));
    models.push(OPTICS(4, 1.0e18, 2.5, "euclidean"));
    models.push(AgglomerativeClustering(3, "ward", "euclidean"));
    models.push(HierarchicalClustering(3, "average", "euclidean"));
    models.push(SpectralClustering(3, null, 10, 7));
    models.push(MeanShift(null, 300, 1.0e-3, true));
    models.push(AffinityPropagation(0.6, 200, null, 15, "euclidean"));
    models.push(BIRCH(3, 1.5, 50, 7));
    models.push(GaussianMixture(3, 200, 1.0e-3, 1.0e-6, 7));
    models.push(FuzzyCMeans(3, 2.0, 150, 1.0e-5, 7));
    models.push(BisectingKMeans(3, 100, 1.0e-4, 3, 7));

    let i = 0;
    while i < len(models) {
        let m = models[i];
        let name = m.kind();
        let t0 = now_ms();
        m.fit(X);
        let dt = now_ms() - t0;
        let lab = m.labels_;
        let acc = 0.0;
        let sil = -1.0;
        if m.n_clusters_ >= 2 {
            sil = met.silhouette_score(X, lab);
        }
        let line = pad(name, 30) + " k=" + string(m.n_clusters_);
        line = line + " noise=" + string(count_noise(lab, len(lab)));
        line = line + " sil=" + string(round(sil, 3));
        line = line + " " + string(dt) + "ms";
        print(line);
        i += 1;
    }

    // second pass: predict round-trip on the inductive models
    print("");
    print("--- inductive models: predict on training data ---");
    let j = 0;
    while j < len(models) {
        let m = models[j];
        let name = m.kind();
        let ok = true;
        try {
            let pred = m.predict(X);
            let agree = 0;
            let t = 0;
            while t < len(m.labels_) {
                if pred.data[t] == m.labels_[t] {
                    agree += 1;
                }
                t += 1;
            }
            print(pad(name, 30) + " predict agreement=" + string(round(float(agree) / float(len(m.labels_)), 3)));
        } catch (e) {
            print(pad(name, 30) + " predict: not inductive (expected)");
        }
        j += 1;
    }

    print("");
    print("--- validation helper ---");
    let km = KMeans(3, 300, 1.0e-4, 10, "k-means++", 7);
    km.fit(X);
    let v = cl.cluster_validation(X, km.labels_);
    print("silhouette=" + string(round(v["silhouette"], 3)));
    print("davies_bouldin=" + string(round(v["davies_bouldin"], 3)));
    print("calinski_harabasz=" + string(round(v["calinski_harabasz"], 3)));

    print("");
    print("--- elbow sweep ---");
    let sweep = cl.k_sweep(X, 1, 5, 7);
    let s = 0;
    while s < len(sweep) {
        let r = sweep[s];
        let line = "k=" + string(r["k"]) + " inertia=" + string(round(r["inertia"], 2));
        if r.has("silhouette") {
            line = line + " sil=" + string(round(r["silhouette"], 3));
        }
        print(line);
        s += 1;
    }

    print("");
    print("--- hierarchical: fcluster + cophenet ---");
    let hc = HierarchicalClustering(3, "average", "euclidean");
    hc.fit(X);
    print("linkage rows=" + string(len(hc.linkage_)));
    let z = hc.linkage_[0];
    print("first merge: a=" + string(z[0]) + " b=" + string(z[1]) + " d=" + string(round(z[2], 3)) + " n=" + string(z[3]));
    let fc = hc.fcluster(2.0);
    print("fcluster(2.0) k=" + string(cl.count_labels(fc)));
    print("cophenet=" + string(round(hc.cophenet(X), 4)));

    print("");
    print("--- gaussian mixture: BIC sweep ---");
    let gk = 1;
    while gk <= 4 {
        let gm = GaussianMixture(gk, 200, 1.0e-3, 1.0e-6, 7);
        gm.fit(X);
        print("k=" + string(gk) + " bic=" + string(round(gm.bic(X), 1)) + " aic=" + string(round(gm.aic(X), 1)));
        gk += 1;
    }
    print("done");
}

fn round(v: float, nd: int) -> float {
    let f = u.pow_scalar(10.0, float(nd));
    return float(int(v * f + 0.5)) / f;
}

fn count_noise(labels: list, n: int) -> int {
    let c = 0;
    let i = 0;
    while i < n {
        if labels[i] < 0 {
            c += 1;
        }
        i += 1;
    }
    return c;
}
