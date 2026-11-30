// examples/03_clustering.mt — unsupervised structure discovery.
//
//   spid3r run examples/03_clustering.mt
//
// Demonstrates: four clustering algorithms on the same data, internal
// validation indices, a k sweep (the "elbow"), and how to label new points
// with an inductive model.

import "landlord/lib" as ll;
import "src/utils" as u;
import { RandomState } from "src/utils";
import "src/cluster" as clu;
import { KMeans, DBSCAN, AgglomerativeClustering, GaussianMixture, MeanShift } from "src/cluster";
import "src/decomposition" as dc;
import { PCA } from "src/decomposition";
import "src/metrics" as met;

fn main() {
    // ---- 1. four blobs with different spreads, plus a few stray points
    let rng = RandomState(303);
    let centres = list(list(0.0, 0.0), list(6.0, 0.0), list(0.0, 6.0), list(6.0, 6.0));
    let rows = list();
    let c = 0;
    while c < 4 {
        let ctr = centres[c];
        let i = 0;
        while i < 60 {
            rows.push(list(ctr[0] + rng.normal() * 0.7, ctr[1] + rng.normal() * 0.7));
            i += 1;
        }
        c += 1;
    }
    // two isolated points that no sensible algorithm should merge into a blob
    rows.push(list(11.0, 11.0));
    rows.push(list(-5.0, 11.0));
    let X = u.from_rows(rows, 2);
    println("dataset: " + string(X.shape) + "  (4 blobs + 2 strays)");

    // ---- 2. run several algorithms
    println("");
    println(u.pad_right("algorithm", 28) + u.pad_left("clusters", 10) +
            u.pad_left("noise", 8) + u.pad_left("silhouette", 12) + "  DB / CH");
    let models = list();
    models.push(KMeans(4, 200, 1.0e-5, 10, "k-means++", 1));
    models.push(AgglomerativeClustering(4, "ward", "euclidean"));
    models.push(GaussianMixture(4, 200, 1.0e-6, 1.0e-6, 1));
    models.push(DBSCAN(1.2, 6, "euclidean"));
    models.push(MeanShift(null, 1.5, 200, 1.0e-3));

    let i = 0;
    while i < len(models) {
        let m = models[i];
        m.fit(X);
        let lab = m.labels_;
        let noise = 0;
        let j = 0;
        while j < len(lab) {
            if lab[j] < 0.0 {
                noise += 1;
            }
            j += 1;
        }
        let k = len(u.unique_floats(lab));
        if noise > 0 {
            k = k - 1;
        }
        let sil = 0.0;
        let db = 0.0;
        let ch = 0.0;
        if k >= 2 and noise < len(lab) {
            sil = met.silhouette_score(X, lab);
            let v = clu.cluster_validation(X, lab);
            db = v["davies_bouldin"];
            ch = v["calinski_harabasz"];
        }
        println(u.pad_right(m.kind(), 28) + u.pad_left(string(k), 10) +
                u.pad_left(string(noise), 8) + u.pad_left(u.fmt_float(sil, 4), 13) +
                u.pad_left(u.fmt_float(db, 4), 8) + " / " + u.fmt_float(ch, 1));
        i += 1;
    }

    // ---- 3. choose k with an elbow sweep
    println("");
    println("KMeans elbow (inertia) and silhouette by k:");
    let sweep = clu.k_sweep(X, 2, 6, 2);
    let s = 0;
    while s < len(sweep) {
        let row = sweep[s];
        println("  k=" + string(row["k"]) + "  inertia=" + u.pad_left(u.fmt_float(row["inertia"], 2), 10) +
                "   silhouette=" + u.fmt_float(row["silhouette"], 4));
        s += 1;
    }

    // ---- 4. label unseen points with an inductive model
    let km = KMeans(4, 200, 1.0e-5, 10, "k-means++", 1);
    km.fit(X);
    let probe = list(list(0.2, 0.1), list(6.1, 5.9), list(3.0, 3.0));
    let P = u.from_rows(probe, 2);
    let labels = km.predict(P);
    println("");
    println("KMeans assignments for probe points:");
    let p = 0;
    while p < len(probe) {
        println("  (" + string(probe[p][0]) + ", " + string(probe[p][1]) + ") -> cluster " +
                string(int(labels.data[p])));
        p += 1;
    }
    println("  distance to each centre:");
    p = 0;
    while p < len(probe) {
        let row = u.row_list(P, p, 2);
        let line = "    ";
        let q = 0;
        while q < km.n_clusters_ {
            let ctr = u.row_list(km.cluster_centers_, q, 2);
            line += "c" + string(q) + "=" + u.pad_left(u.fmt_float(u.euclidean(row, ctr), 3), 9) + "  ";
            q += 1;
        }
        println(line);
        p += 1;
    }

    // ---- 5. a 2-D view of the cluster geometry
    let pca = PCA(2);
    let Z = pca.fit_transform(X);
    println("");
    println("PCA projection: " + string(Z.shape) +
            "  variance explained = " + u.fmt_float(pca.explained_variance_ratio_[0] +
                                                     pca.explained_variance_ratio_[1], 4));
}
