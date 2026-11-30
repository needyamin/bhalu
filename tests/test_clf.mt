import "landlord/lib" as ll;
import { BaseEstimator, BaseClassifier } from "src/core";
import "src/classification" as C;
import { LogisticRegression, RidgeClassifier, Perceptron, SGDClassifier, PassiveAggressiveClassifier } from "src/classification";
import { DecisionTreeClassifier, RandomForestClassifier, ExtraTreesClassifier } from "src/classification";
import { GradientBoostingClassifier, AdaBoostClassifier, HistGradientBoostingClassifier } from "src/classification";
import { KNeighborsClassifier, SVC, LinearSVC, KernelSVM } from "src/classification";
import { GaussianNB, MultinomialNB, BernoulliNB, ComplementNB, CategoricalNB } from "src/classification";
import { LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis, GaussianProcessClassifier } from "src/classification";
fn main() {
    // three gaussian blobs
    let X = list();
    let y = list();
    let centers = list(list(0.0, 0.0), list(6.0, 0.0), list(3.0, 6.0));
    let r = 1;
    let seed = 7;
    let i = 0;
    while i < 60 {
        let cl = i % 3;
        let cx = centers[cl][0];
        let cy = centers[cl][1];
        let a = float((i * 37 + seed) % 21) / 10.0 - 1.0;
        let b = float((i * 53 + seed * 3) % 21) / 10.0 - 1.0;
        X.push(list(cx + a, cy + b));
        y.push(float(cl));
        i += 1;
    }
    let models = list(
        new LogisticRegression(10.0), new RidgeClassifier(1.0), new Perceptron(),
        new SGDClassifier("log_loss"), new PassiveAggressiveClassifier(),
        new DecisionTreeClassifier(5), new RandomForestClassifier(10),
        new ExtraTreesClassifier(10), new GradientBoostingClassifier(15),
        new AdaBoostClassifier(10), new HistGradientBoostingClassifier(15, 0.2, 4, 3),
        new KNeighborsClassifier(3), new SVC(10.0), new LinearSVC(1.0), new KernelSVM(10.0),
        new GaussianNB(), new MultinomialNB(), new BernoulliNB(1.0, 0.5),
        new ComplementNB(), new CategoricalNB(),
        new LinearDiscriminantAnalysis(), new QuadraticDiscriminantAnalysis(),
        new GaussianProcessClassifier()
    );
    let k = 0;
    while k < len(models) {
        let m = models[k];
        let Xf = X;
        if m.kind() == "MultinomialNB" or m.kind() == "ComplementNB" {
            Xf = list();
            let q = 0;
            while q < len(X) { Xf.push(list(abs(X[q][0]), abs(X[q][1]))); q += 1; }
        }
        if m.kind() == "CategoricalNB" {
            Xf = list();
            let q = 0;
            while q < len(X) { Xf.push(list(float(int(abs(X[q][0]))), float(int(abs(X[q][1]))))); q += 1; }
        }
        m.fit(Xf, y);
        let s = m.score(Xf, y);
        println(pad(m.kind(), 34) + " acc=" + ll.g6(s));
        k += 1;
    }
}
fn pad(s: string, n: int) -> string {
    let out = s;
    while len(out) < n { out += " "; }
    return out;
}
