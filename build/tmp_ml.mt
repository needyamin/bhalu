import "vendor/landlord/lib" as ll;
import "src/lib" as b;
fn main() {
    // row0: TP=1 FP=1  -> p=0.5 r=1.0 f1=2/3
    // row1: TP=1 FN=1  -> p=1.0 r=0.5 f1=2/3
    // samples means:   p=0.75 r=0.75 f1=2/3
    let yt = ll.array(list(list(1.0, 0.0), list(1.0, 0.0)), null);
    let yp = ll.array(list(list(1.0, 1.0), list(1.0, 0.0)), null);
    println("precision samples = " + string(b.precision_score(yt, yp, "samples")));
    println("recall    samples = " + string(b.recall_score(yt, yp, "samples")));
    println("f1        samples = " + string(b.f1_score(yt, yp, "samples")));
}
