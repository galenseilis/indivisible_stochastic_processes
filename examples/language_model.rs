use indivisible::{IndivisibleLanguageModel, Rng, Vocab};

fn main() {
    // A small indivisible stochastic language model:
    // latent dynamics are indivisible within clauses; punctuation/conjunctions
    // act as division events where the latent anchor is reset.
    let corpus = [
        "the bright wave carries deep memory , while the quiet observer records each phase .",
        "the quantum system evolves without collapse , and the hidden state guides every word .",
        "a coherent wave links distant events , while a sudden division resets the clock .",
        "the quiet observer measures the system , and the bright wave shifts its phase .",
        "every word reflects a hidden state , while every clause preserves quantum memory .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
    ];

    let (vocab, encoded) = Vocab::build(&corpus);
    let mut model = IndivisibleLanguageModel::new(4, vocab.len(), 0.65, &mut Rng::new(2026));

    let before = model.corpus_log_likelihood(&encoded, &vocab);
    let after = model.fit(&encoded, &vocab, 40, 0.8, 10);
    println!("indivisible language model");
    println!("token mean log-likelihood: {before:.4} -> {after:.4}");
    println!(
        "indivisibility score (CK violation): {:.6}",
        model.indivisibility_score()
    );

    println!("samples:");
    let mut rng = Rng::new(99);
    for i in 1..=5 {
        println!("  {i}. {}", model.sample_sequence(&vocab, 20, &mut rng));
    }
}
