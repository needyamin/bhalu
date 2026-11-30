// t_neural.mt — the transformer module: tokeniser, gradient correctness,
// convergence, generation and protocol conformance.
//
// The gradient check is the important part. The attention backward pass is
// derived by hand (Spid3r has no autograd), so "it trains" is not evidence that
// it is right — a sign error can still reduce the loss. Every parameter of a
// tiny model is compared against a central finite difference instead, and the
// comparison is done at a small step (1e-6) so that ReLU kinks do not dominate.
import "landlord/lib" as ll;
import "src/utils" as u;
import "src/core" as core;
import "src/neural" as N;
import { GPT, CharTokenizer } from "src/neural";

fn check(cond: bool, msg: string) {
    if not cond {
        throw "FAIL: " + msg;
    }
}

fn check_near(got: float, want: float, tol: float, msg: string) {
    if abs(got - want) > tol {
        throw "FAIL: " + msg + " (got " + string(got) + ", want " + string(want) + ")";
    }
}

fn main() {
    // ---- tokeniser ---------------------------------------------------------
    let tok = CharTokenizer();
    tok.fit("hello world");
    check(tok.size() == 8, "vocabulary is the 8 distinct characters");
    let ids = tok.encode("hello");
    check(len(ids) == 5, "encode length");
    check(tok.decode(ids) == "hello", "encode/decode round-trip");
    check(tok.encode("h?z")[1] == 0, "unknown characters map to id 0");
    check(tok.itos[0] == "h", "ids follow first-seen order");
    print("tokeniser: vocab=" + string(tok.size()) + " ok");

    // ---- construction ------------------------------------------------------
    let corpus = "abcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabc";
    let m = GPT(8, 2, 1, 6, 0.05, 0);
    m.init_weights(corpus);
    check(m.is_fitted(), "init_weights marks the model fitted");
    check(m.kind() == "GPT", "kind is the class name");
    check(m.family() == "language_model", "family is language_model");
    check(m.vocab_size_ == 3, "vocabulary learned from the corpus");
    check(m.n_parameters() == 960, "parameter count for d=8, h=2, 1 block, T=6");

    let c = m.clone();
    check(c.kind() == "GPT", "clone keeps the class");
    check(not c.is_fitted(), "clone is unfitted");
    check(c.d_model == 8, "clone keeps hyper-parameters");
    check(c.get_params()["max_len"] == 6, "get_params exposes max_len");

    let bad = false;
    try { GPT(7, 2, 1, 6, 0.05, 0); } catch (e) { bad = true; }
    check(bad, "d_model not divisible by n_heads is rejected");

    // ---- gradient check ----------------------------------------------------
    // Loss is cross-entropy over a fixed window; compare every parameter's
    // analytic gradient with a central difference of the same loss.
    let inputs = list(0, 1, 2, 0, 1, 2);
    let targets = list(1, 2, 0, 1, 2, 0);
    let loss = m.compute_grads(inputs, targets);
    let ps = m.params();
    let gs = m.grads();
    check(len(ps) == len(gs), "one gradient per parameter");

    let eps = 1.0e-6;
    let worst = 0.0;
    let n_checked = 0;
    let i = 0;
    while i < len(ps) {
        let v = ps[i]["value"];
        let g = gs[i];
        let k = 0;
        while k < len(v.data) {
            let orig = v.data[k];
            v.data[k] = orig + eps;
            let lp = m.batch_loss(inputs, targets);
            v.data[k] = orig - eps;
            let lm = m.batch_loss(inputs, targets);
            v.data[k] = orig;
            let num = (lp - lm) / (2.0 * eps);
            let err = abs(num - g.data[k]);
            if err > worst {
                worst = err;
            }
            n_checked += 1;
            k += 1;
        }
        i += 1;
    }
    check(n_checked == 960, "gradient check covered every parameter");
    check(worst < 1.0e-6, "analytic gradients match finite differences (max err " + string(worst) + ")");
    print("gradcheck: " + string(n_checked) + " params, max err=" + string(worst));

    // ---- convergence -------------------------------------------------------
    // Uniform guessing gives ln(3) = 1.0986. A model that has learned the cycle
    // must get well below that.
    let trained = GPT(8, 2, 1, 6, 0.05, 80);
    trained.fit(corpus);
    let n = len(trained.loss_history);
    check(n == 80, "one loss per step");
    let start_loss = trained.loss_history[0];
    let sum = 0.0;
    let j = n - 10;
    while j < n {
        sum += trained.loss_history[j];
        j += 1;
    }
    let end_loss = sum / 10.0;
    check(start_loss > 0.9, "initial loss is near ln(3) (" + string(start_loss) + ")");
    check(end_loss < 0.35, "training reduces loss below 0.35 (" + string(end_loss) + ")");
    check(end_loss < start_loss * 0.5, "loss at least halved");
    check(trained.n_iter_ == 80, "n_iter_ records the steps");
    print("train: loss " + string(start_loss) + " -> " + string(end_loss));

    // ---- scoring -----------------------------------------------------------
    let s = trained.score(corpus);
    check(s < 0.0, "mean log-likelihood is negative");
    check(s > -1.0, "the model is better than uniform (" + string(s) + ")");
    let ppl = trained.perplexity(corpus);
    check(ppl < 3.0, "perplexity is below the uniform value of 3 (" + string(ppl) + ")");
    print("score: " + string(s) + " perplexity=" + string(ppl));

    // ---- generation --------------------------------------------------------
    let text = trained.generate("abc", 18, 0.2, 0, 7);
    check(len(text) == 21, "generate returns prompt + n_tokens characters");
    check(text[0] == "a", "the prompt is preserved");
    // It was trained on "abc" repeated, so every generated character must be one
    // of the three and the cycle must be respected.
    let ok = true;
    let k = 1;
    while k < len(text) {
        if text[k] != text[k - 1] {
            let nxt = "a";
            if text[k - 1] == "a" { nxt = "b"; }
            if text[k - 1] == "b" { nxt = "c"; }
            if text[k] != nxt { ok = false; }
        }
        k += 1;
    }
    check(ok, "generation follows the learned cycle: " + text);
    let again = trained.generate("abc", 18, 0.2, 0, 7);
    check(again == text, "the same seed reproduces the same sample");
    let hot = trained.generate("abc", 18, 1.5, 0, 7);
    check(len(hot) == 21, "high temperature still produces the requested length");
    print("generate: " + text);

    // ---- protocol edges ----------------------------------------------------
    let unfitted = GPT(8, 2, 1, 6, 0.05, 0);
    let threw = false;
    try { unfitted.generate("a", 4); } catch (e) { threw = true; }
    check(threw, "generate on an unfitted model throws");
    threw = false;
    try { unfitted.logits(list(0)); } catch (e) { threw = true; }
    check(threw, "logits on an unfitted model throws");
    threw = false;
    try { trained.get_state(); } catch (e) { threw = true; }
    check(threw, "get_state refuses to pretend transformer weights are serialisable");
    threw = false;
    try { GPT(8, 2, 1, 6, 0.05, 0).fit("ab"); } catch (e) { threw = true; }
    check(threw, "a corpus shorter than max_len is rejected");

    print("done");
}
