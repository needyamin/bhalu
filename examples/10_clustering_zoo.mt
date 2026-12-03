// examples/10_clustering_zoo.mt — all 15 clusterers in `ml/cluster` on one
// dataset, scored against the truth they are not allowed to see.
//
//   spid3r run examples/10_clustering_zoo.mt
//
// Four blobs with different spreads, plus two isolated strays that no sensible
// algorithm should absorb into a cluster. Because the labels are known here, we
// can report an external index (adjusted Rand) next to the internal ones
// (silhouette, Davies-Bouldin, Calinski-Harabasz) — in real work only the
// internal ones exist.
//
// Two families are visible in the table:
//   * centroid / model-based  — need `n_clusters` up front, always return it
//   * density / affinity      — discover the count, and can say "noise" (-1)

import "landlord/lib" as ll;
import "src/utils" as u;
import { RandomState } from "src/utils";
import "src/cluster" as clu;
import {
    KMeans, MiniBatchKMeans, KMedoids, DBSCAN, HDBSCAN, OPTICS,
    AgglomerativeClustering, HierarchicalClustering, SpectralClustering,
    MeanShift, AffinityPropagation, BIRCH, GaussianMixture, FuzzyCMeans,
    BisectingKMeans
} from "src/cluster";
import "src/metrics" as met;

fn main() {
    println("SPID3R ML " + u.ML_VERSION + " — clustering zoo");
    println("");

    // -----------------------------------------------------------------------
    // data: 4 blobs of 60 points + 2 strays
    // -----------------------------------------------------------------------
    let rng = RandomState(515);
    let centres = list(list(0.0, 0.0), list(6.0, 0.0), list(0.0, 6.0), list(6.0, 6.0));
    let rows = list();
    let truth = list();
    let c = 0;
    while c < 4 {
        let ctr = centres[c];
        let i = 0;
        while i < 60 {
            rows.push(list(ctr[0] + rng.normal() * 0.7, ctr[1] + rng.normal() * 0.7));
            truth.push(float(c));
            i += 1;
        }
        c += 1;
    }
    rows.push(list(11.0, 11.0));
    truth.push(-1.0);
    rows.push(list(-5.0, 11.0));
    truth.push(-1.0);
    let X = u.from_rows(rows, 2);
    println("dataset: " + string(X.shape) + "   (4 blobs, 2 strays labelled -1)");
    println("");

    println("algorithm                     clusters  noise  silhouette    DB       CH     ARI   note");
    println("----------------------------  --------  -----  ----------  ------  -------  ------  ----");

    // `want` is the n_clusters hint; the density methods take null and decide
    // for themselves.
    let models = list();
    let wants = list();
    let notes = list();

    push(models, wants, notes, KMeans(4, 300, 1.0e-5, 10, "k-means++", 1), 4, "Lloyd, k-means++");
    push(models, wants, notes, MiniBatchKMeans(4, 100, 1024, 1.0e-4, 3, "k-means++", 1), 4, "sampled updates");
    push(models, wants, notes, KMedoids(4, 300, "euclidean", 1), 4, "medoid, not mean");
    push(models, wants, notes, DBSCAN(1.2, 6, "euclidean"), null, "eps density, marks noise");
    push(models, wants, notes, HDBSCAN(8, null, "euclidean"), null, "density hierarchy — see note");
    push(models, wants, notes, OPTICS(6, 1.0e18, 1.2, "euclidean"), null, "reachability ordering");
    push(models, wants, notes, AgglomerativeClustering(4, "ward", "euclidean"), 4, "bottom-up merge");
    push(models, wants, notes, HierarchicalClustering(4, "average", "euclidean"), 4, "average linkage");
    push(models, wants, notes, SpectralClustering(4, null, 10, 1), 4, "graph spectrum");
    push(models, wants, notes, MeanShift(null, 1.5, 300, 1.0e-3), null, "mode seeking, over-segments");
    push(models, wants, notes, AffinityPropagation(0.5, 200, null, 15, "euclidean"), null, "message passing");
    push(models, wants, notes, BIRCH(4, 0.5, 50, 1), 4, "CF tree");
    push(models, wants, notes, GaussianMixture(4, 200, 1.0e-3, 1.0e-6, 1), 4, "soft assignment");
    push(models, wants, notes, FuzzyCMeans(4, 2.0, 150, 1.0e-5, 1), 4, "membership degrees");
    push(models, wants, notes, BisectingKMeans(4, 100, 1.0e-4, 3, 1), 4, "recursive 2-means");

    let r = 0;
    while r < len(models) {
        let m = models[r];
        m.fit(X);
        let lab = m.labels_;

        let noise = 0;
        let i = 0;
        while i < len(lab) {
            if lab[i] < 0.0 {
                noise += 1;
            }
            i += 1;
        }
        let k = len(u.unique_floats(lab));
        if noise > 0 {
            k = k - 1;
        }

        // internal indices need at least two non-noise clusters; ARI needs the
        // truth, which we happen to have here
        let sil = 0.0;
        let db = 0.0;
        let ch = 0.0;
        if k >= 2 and noise < len(lab) {
            sil = met.silhouette_score(X, lab);
            let v = clu.cluster_validation(X, lab);
            db = v["davies_bouldin"];
            ch = v["calinski_harabasz"];
        }
        let ari = met.adjusted_rand_score(truth, lab);

        println(u.pad_right(m.kind(), 30) + u.pad_left(string(k), 8) +
                u.pad_left(string(noise), 7) + u.pad_left(u.fmt_float(sil, 4), 12) +
                u.pad_left(u.fmt_float(db, 3), 8) + u.pad_left(u.fmt_float(ch, 0), 9) +
                u.pad_left(u.fmt_float(ari, 3), 8) + "  " + notes[r]);
        r += 1;
    }
    println("");

    // -----------------------------------------------------------------------
    // how each family represents a result
    // -----------------------------------------------------------------------
    println("1. hard assignment vs membership");

    let km = KMeans(4, 300, 1.0e-5, 10, "k-means++", 1);
    km.fit(X);
    println("   KMeans          labels_ has " + string(len(km.labels_)) +
            " entries, one per row, values in {0..3}");

    let gm = GaussianMixture(4, 200, 1.0e-3, 1.0e-6, 1);
    gm.fit(X);
    let resp = gm.predict_proba(X);
    let row0 = u.row_list(resp, 0, 4);
    println("   GaussianMixture predict_proba -> " + string(resp.shape) +
            ", row 0 = " + row_string(row0, 3) + "  (sums to 1)");

    let fcm = FuzzyCMeans(4, 2.0, 150, 1.0e-5, 1);
    fcm.fit(X);
    // FuzzyCMeans exposes the membership matrix directly instead of going
    // through predict_proba — it is the model's primary output, not a derived
    // probability.
    println("   FuzzyCMeans     membership_ " + string(fcm.membership_.shape) +
            ", row 0 = " + row_string(u.row_list(fcm.membership_, 0, 4), 3) +
            "  (rows sum to 1)");
    println("");

    // -----------------------------------------------------------------------
    // inductive vs transductive
    // -----------------------------------------------------------------------
    // Only the models that learn an explicit rule can label a *new* point
    // without refitting. Density and graph methods cannot.
    println("2. labelling unseen points");
    let probe = u.from_rows(list(list(0.2, 0.1), list(6.1, 5.9), list(3.0, 3.0)), 2);
    let inductive = list();
    let names = list();
    inductive.push(KMeans(4, 300, 1.0e-5, 10, "k-means++", 1));
    names.push("KMeans");
    inductive.push(GaussianMixture(4, 200, 1.0e-3, 1.0e-6, 1));
    names.push("GaussianMixture");
    inductive.push(BisectingKMeans(4, 100, 1.0e-4, 3, 1));
    names.push("BisectingKMeans");

    let p = 0;
    while p < len(inductive) {
        let m = inductive[p];
        m.fit(X);
        let lab = m.predict(probe);
        println("   " + u.pad_right(names[p], 18) + " -> clusters " +
                string(ints(lab)) + "   (no refit needed)");
        p += 1;
    }
    println("   DBSCAN / OPTICS / HDBSCAN / SpectralClustering are transductive:" +
            " they have no predict, because the cluster is defined by the graph" +
            " of the training points, not by a rule.");
    println("");

    // -----------------------------------------------------------------------
    // choosing k when you do not know it
    // -----------------------------------------------------------------------
    println("3. k sweep (the elbow and the silhouette agree here)");
    let sweep = clu.k_sweep(X, 2, 7, 1);
    let s = 0;
    while s < len(sweep) {
        let row = sweep[s];
        println("   k=" + string(row["k"]) +
                "   inertia=" + u.pad_left(u.fmt_float(row["inertia"], 1), 10) +
                "   silhouette=" + u.fmt_float(row["silhouette"], 4));
        s += 1;
    }
    println("");
    println("note: HDBSCAN reports a single cluster on this data whatever" +
            " min_cluster_size is set to — its cluster extraction collapses the" +
            " hierarchy, which is a known defect (documentation/limitations.md)." +
            " DBSCAN and OPTICS find the four blobs correctly.");
    println("");
    println("done");
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn push(models: list, wants: list, notes: list, m, want, note: string) {
    models.push(m);
    wants.push(want);
    notes.push(note);
    return null;
}

fn row_string(vals: list, nd: int) -> string {
    let out = "[";
    let i = 0;
    while i < len(vals) {
        if i > 0 {
            out += ", ";
        }
        out += u.fmt_float(float(vals[i]), nd);
        i += 1;
    }
    return out + "]";
}

fn ints(A) -> list {
    let out = list();
    let i = 0;
    while i < len(A.data) {
        out.push(int(A.data[i]));
        i += 1;
    }
    return out;
}
