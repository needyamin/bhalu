import "src/utils" as u;
import { RandomState } from "src/utils";
fn main() {
    let r = new RandomState(42);
    let xs = list();
    let i = 0;
    while i < 5 { xs.push(r.next_float()); i += 1; }
    println(string(xs));
    let r2 = new RandomState(42);
    let ys = list();
    i = 0;
    while i < 5 { ys.push(r2.next_float()); i += 1; }
    println(string(ys));
    println(string(u.sort_strings(list("b","a","c"))));
    println(string(u.sort_floats(list(3.0,1.0,2.0))));
    println(string(u.argsort_floats(list(3.0,1.0,2.0))));
    println(string(u.euclidean(list(0.0,0.0), list(3.0,4.0))));
    println(string(u.log_sum_exp(list(1000.0, 1001.0))));
    println(string(u.softmax_list(list(1.0,2.0,3.0))));
    let X = u.from_rows(list(list(0.0,0.0), list(3.0,4.0), list(1.0,1.0)), 2);
    println(u.pairwise_distances(X).str());
    println(string(u.compute_gamma_scale(X)));
    println(string(u.balanced_class_weight(list(0.0,0.0,0.0,1.0), list(0.0,1.0))));
    println(string(u.build_class_index(list(0.0,1.0))));
    let rr = new RandomState(1);
    println(string(rr.permutation(5)));
    println(string(rr.sample_indices(10, 3)));
    println(string(u.col_means(X)));
    println(string(u.col_vars(X)));
}
