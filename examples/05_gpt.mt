// examples/05_gpt.mt — train a character-level GPT and sample from it.
//
//   spid3r run examples/05_gpt.mt
//
// Demonstrates: a decoder-only transformer built from scratch — multi-head
// causal self-attention with a hand-written backward pass — trained on a small
// corpus, then used to generate text with temperature and top-k sampling.
//
// Scale, honestly: the interpreter runs at about 1.1M multiply-adds per second,
// so this is a 16-dimensional, one-block model with a 24-character context. It
// learns the shape of the corpus in about a minute and reproduces its phrasing.
// It does not write English. Enlarging `d_model` or `max_len` costs quadratically
// in context length per layer.

import "landlord/lib" as ll;
import "src/utils" as u;
import "src/neural" as N;
import { CharTokenizer, CausalSelfAttention, GPTBlock, GPT } from "src/neural";

fn main() {
    // A small, deliberately repetitive corpus: short sentences, a handful of
    // nouns and verbs, so a tiny model has a chance to learn the structure.
    let corpus = "the cat sat on the mat . " +
                 "the dog sat on the log . " +
                 "the cat saw the dog . " +
                 "the dog saw the cat . " +
                 "the sun rose over the hill . " +
                 "the wind moved the grass . " +
                 "the river ran to the sea . " +
                 "the cat ran to the hill . " +
                 "the dog ran to the sea . " +
                 "the sun saw the cat . " +
                 "the wind saw the dog . " +
                 "the river saw the sun . ";

    println("corpus: " + string(len(corpus)) + " characters");
    println("");

    // -----------------------------------------------------------------------
    // the three pieces `GPT` is assembled from, one forward pass each
    // -----------------------------------------------------------------------
    // CharTokenizer: the vocabulary is exactly the characters in the corpus, in
    // first-seen order, so the ids are stable and small enough to read.
    let tok = CharTokenizer();
    tok.fit(corpus);
    let ids = tok.encode("the cat");
    println("CharTokenizer        vocab = " + string(tok.size()) +
            "   \"the cat\" -> " + string(ids) + " -> \"" + tok.decode(ids) + "\"");

    // CausalSelfAttention: (t, d_model) in, (t, d_model) out. The mask is why
    // position i cannot see position j > i.
    let d_model = 12;
    let t = 6;
    let xrows = list();
    let i0 = 0;
    while i0 < t {
        let row = list();
        let j0 = 0;
        while j0 < d_model {
            row.push(0.1 * float((i0 + 1) * (j0 + 1) % 7) - 0.3);
            j0 += 1;
        }
        xrows.push(row);
        i0 += 1;
    }
    let x = u.from_rows(xrows, d_model);
    let attn = CausalSelfAttention(d_model, 3, 7);
    let a = attn.forward(x);
    println("CausalSelfAttention  " + string(x.shape) + " -> " + string(a.shape) +
            "   heads = " + string(attn.n_heads) + " x " + string(attn.d_head) + " wide");

    // GPTBlock: pre-norm attention plus a 4x MLP, with a residual around each.
    let block = GPTBlock(d_model, 3, 7);
    let b = block.forward(x);
    println("GPTBlock             " + string(x.shape) + " -> " + string(b.shape) +
            "   (layer-norm, attention, residual, MLP, residual)");
    println("");

    // d_model=16, 2 heads, 1 block, 24-character context, 160 Adam steps.
    let model = GPT(12, 2, 2, 24, 0.015, 160);
    let t0 = now_ms();
    model.fit(corpus);
    let elapsed = now_ms() - t0;

    println("model:   " + string(model.n_parameters()) + " parameters");
    println("vocab:   " + string(model.vocab_size_) + " characters");
    println("trained: " + string(model.n_iter_) + " steps in " + string(elapsed) + " ms");
    println("");

    // Loss curve: the first value is near ln(vocab) — the cost of guessing
    // uniformly — and it falls as the model picks up the corpus statistics.
    println("loss");
    let i = 0;
    while i < len(model.loss_history) {
        if i % 40 == 0 or i == len(model.loss_history) - 1 {
            let bar = "";
            let w = int(model.loss_history[i] * 12.0);
            let b = 0;
            while b < w {
                bar = bar + "#";
                b += 1;
            }
            println("  " + u.pad_left(string(i), 3) + "  " +
                    u.pad_right(u.fmt_float(model.loss_history[i], 3), 6) + " " + bar);
        }
        i += 1;
    }
    println("");

    println("perplexity on the corpus: " +
            u.fmt_float(model.perplexity(corpus), 3) + "  (uniform would be " +
            u.fmt_float(float(model.vocab_size_), 1) + ")");
    println("");

    // Sampling. Low temperature follows the corpus closely; higher temperature
    // explores, and at some point stops being grammatical.
    println("generated, prompt \"the cat\", 48 characters");
    let temps = list(0.3, 0.7, 1.2);
    let names = list("temperature 0.3", "temperature 0.7", "temperature 1.2");
    let k = 0;
    while k < len(temps) {
        let text = model.generate("the cat", 48, temps[k], 0, 11);
        println("  " + u.pad_right(names[k], 18) + text);
        k += 1;
    }
    println("");

    // top-k keeps only the k most likely next characters, which removes the
    // long tail that produces most of the nonsense.
    println("generated, top-k sampling (k=5)");
    let t2 = model.generate("the dog", 48, 0.9, 5, 3);
    println("  " + u.pad_right("k=5, temperature 0.9", 18) + t2);
    println("");

    println("done");
}
