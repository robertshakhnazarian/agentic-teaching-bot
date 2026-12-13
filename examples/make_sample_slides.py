"""Generates examples/sample_slides.pdf (a small 12-slide NLP lecture) for testing.
For the submission's sample package, use REAL course slides (e.g. an AUA NLP lecture PDF)."""
from pathlib import Path

from reportlab.lib.pagesizes import landscape, A4
from reportlab.pdfgen import canvas

SLIDES = [
    ("Attention and the Transformer", ["Natural Language Processing - Lecture 7",
                                       "American University of Armenia"]),
    ("Recap: RNN encoder-decoder", ["Seq2seq models encode the source sentence into one fixed-size vector",
                                    "The decoder generates the target sequence token by token",
                                    "Bottleneck: long sentences are compressed into a single vector",
                                    "Vanishing gradients make long-range dependencies hard to learn"]),
    ("Attention: the idea", ["Let the decoder look at all encoder hidden states at every step",
                             "Compute a relevance score between the decoder state and each encoder state",
                             "Softmax over scores gives attention weights that sum to 1",
                             "Context vector = weighted sum of encoder states (Bahdanau et al., 2015)"]),
    ("Queries, keys and values", ["Each token is projected into a query q, key k and value v",
                                  "Q = X W_Q, K = X W_K, V = X W_V",
                                  "The query asks: which other tokens are relevant to me?",
                                  "Keys are matched against queries; values carry the information"]),
    ("Scaled dot-product attention", ["Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V",
                                      "Scaling by sqrt(d_k) keeps dot products from growing with dimension",
                                      "Large dot products push softmax into regions with tiny gradients",
                                      "Cost is quadratic in sequence length: O(n^2 d)"]),
    ("Worked example", ["Sentence: 'the cat sat'; d_k = 2",
                        "q(sat) = [1, 0]; k(the) = [0, 1], k(cat) = [2, 0], k(sat) = [1, 1]",
                        "Scores = [0, 2, 1] / sqrt(2) = [0, 1.41, 0.71]",
                        "Softmax approx [0.14, 0.57, 0.29]: 'sat' attends mostly to 'cat'"]),
    ("Self-attention and masking", ["Self-attention: queries, keys and values all come from the same sequence",
                                    "Every token can attend to every other token in one step",
                                    "Causal mask: in the decoder a token may not attend to future positions",
                                    "Mask is applied by setting future scores to minus infinity before softmax"]),
    ("Multi-head attention", ["Run h attention heads in parallel with different projections",
                              "Each head can capture a different relation (syntax, coreference, position)",
                              "Concatenate head outputs and project with W_O",
                              "Original Transformer: h = 8 heads, d_model = 512, d_k = 64"]),
    ("Positional encoding", ["Attention is permutation-invariant: it has no notion of word order",
                             "Add positional encodings to token embeddings",
                             "Sinusoidal: PE(pos, 2i) = sin(pos / 10000^(2i/d_model))",
                             "Modern models often use learned or rotary positional embeddings (RoPE)"]),
    ("The Transformer block", ["Multi-head self-attention -> Add & LayerNorm",
                               "Position-wise feed-forward network -> Add & LayerNorm",
                               "Residual connections help gradients flow through deep stacks",
                               "Encoder: 6 blocks; decoder adds cross-attention to encoder outputs"]),
    ("Encoder-only, decoder-only, encoder-decoder", ["Encoder-only (BERT): bidirectional, good for classification",
                                                     "Decoder-only (GPT, Llama): causal, good for generation",
                                                     "Encoder-decoder (T5, original Transformer): translation, summarization",
                                                     "Choice depends on the task and how the model is pre-trained"]),
    ("Summary", ["Attention removes the fixed-vector bottleneck of seq2seq",
                 "Scaled dot-product attention: softmax(QK^T / sqrt(d_k)) V",
                 "Multi-head attention + positional encodings + residual blocks = Transformer",
                 "Reading: Vaswani et al. (2017) 'Attention Is All You Need'"]),
]


def build(path: Path):
    w, h = landscape(A4)
    c = canvas.Canvas(str(path), pagesize=(w, h))
    for i, (title, bullets) in enumerate(SLIDES, 1):
        c.setFont("Helvetica-Bold", 30)
        c.drawString(60, h - 90, title)
        c.setFont("Helvetica", 19)
        y = h - 160
        for b in bullets:
            c.drawString(80, y, "• " + b)
            y -= 42
        c.setFont("Helvetica", 11)
        c.drawRightString(w - 40, 30, f"NLP L7 · {i}")
        c.showPage()
    c.save()


if __name__ == "__main__":
    out = Path(__file__).with_name("sample_slides.pdf")
    build(out)
    print("wrote", out)
