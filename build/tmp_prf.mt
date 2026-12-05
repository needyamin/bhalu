import "vendor/landlord/lib" as ll;
import "src/lib" as b;
fn main() {
    // TP=2, FP=2, FN=1 -> precision=0.5, recall=2/3, f1=4/7
    let yt = ll.array(list(1.0, 1.0, 1.0, 0.0, 0.0), null);
    let yp = ll.array(list(1.0, 1.0, 0.0, 1.0, 1.0), null);
    println("precision = " + string(b.precision_score(yt, yp)));
    println("recall    = " + string(b.recall_score(yt, yp)));
    println("f1        = " + string(b.f1_score(yt, yp)));
}
