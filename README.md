# Deep Learning Practical — Transformers & Attention Mechanisms (PR 5)

This repository contains a complete hands-on notebook (`PR6.ipynb`) and archived visualizations (`plots/`) exploring Transformer architectures, attention mechanics from scratch, positional representations, normalization, encoder/decoder paradigms, and practical evaluation on movie review sentiment data.

## Environment & Models Used
- **Stack:** Python, PyTorch (`torch`), Hugging Face `transformers` & `datasets`, NumPy, Pandas, Matplotlib, and Seaborn (run in Jupyter / Google Colab).
- **Pretrained Models:**
  - `distilbert-base-uncased-finetuned-sst-2-english` (and `distilbert-base-uncased` for masked language modeling)
  - `gpt2` (causal / decoder-only text generation)
  - `t5-small` (encoder-decoder text-to-text tasks)
- **Archived Plots (`plots/`):**
  - `plots/attention_scratch.png`
  - `plots/attention_heads.png`
  - `plots/positional_encoding.png`
  - `plots/causal_mask.png`
  - `plots/scaling_quadratic.png`

---

## Task Summaries

### Task 1: Environment Setup, Tokenization & Pretrained Model Anatomy
- **Pipelines & Tokenization:** High-level Hugging Face `pipeline` calls provide quick inference, while explicit tokenizers handle subword segmentation, special tokens (`[CLS]`, `[SEP]`, `[PAD]`), and input IDs cleanly.
- **Batching & Padding:** Batching sequences of unequal lengths requires padding up to a shared length (`padding=True` / `max_length`) paired with an `attention_mask` (`1` for real tokens, `0` for padding) so dummy tokens do not distort representations.
- **Model Structure:** Inspecting `distilbert-base-uncased-finetuned-sst-2-english` reveals the embedding layer, stacked Transformer encoder blocks, and sequence classification head (`pre_classifier` and `classifier`).

### Task 2: Attention Mechanisms From Scratch & Verification
- **Scaled Dot-Product Attention:** Computing $Q$, $K$, and $V$ projections, scaling dot products by $\frac{1}{\sqrt{d_k}}$, applying softmax across key positions, and taking a weighted sum of $V$ produces context-aware token representations. Dividing by $\sqrt{d_k}$ prevents large dot-product magnitudes from pushing softmax into near-zero gradient saturation regions.
- **Luong Attention:** Comparing Luong-style scoring/alignment against scaled dot-product attention highlights how alignment scores weight source/context states dynamically.
- **Order-Blindness Without Position Info:** Pure self-attention treats tokens as a set—permuting token order without positional information permutes outputs identically rather than capturing sequence order.
- **Library Verification:** Comparing scratch attention computations against DistilBERT's attention outputs confirms the mathematical alignment between custom implementations and library layers.

### Task 3: Multi-Head Attention, Positional Encodings & Layer Normalization
- **Multi-Head Attention & Entropy:** Splitting representations across multiple attention heads lets different heads focus on distinct syntactic, local, or long-range relationships. Measuring attention entropy distinguishes focused/peaked heads (low entropy) from broader/distributed heads (high entropy).
- **Sinusoidal vs. Learned Positional Embeddings:** Sinusoidal encodings inject deterministic periodic position signals across dimensions without extra learned parameters, whereas learned positional embeddings store trainable vectors per position up to a fixed maximum length.
- **LayerNorm vs. BatchNorm:** Layer Normalization normalizes across feature dimensions per individual token/example independently of batch size, making it far more stable for variable-length sequences and small batches than Batch Normalization.

### Task 4: Encoder-Only Architecture & Masked Language Modeling (MLM)
- **Encoder Block & Residual Flow:** Each DistilBERT encoder block pairs multi-head self-attention and a feed-forward network (`768 -> 3072 -> 768`) with residual skip connections and LayerNorm. Tracking `[CLS]` cosine similarity and token L2 norms across layers shows smooth representation refinement without exploding or vanishing norms.
- **Masked Language Modeling (`fill-mask`):** Using `distilbert-base-uncased` with `[MASK]` tokens demonstrates predicting missing words using full bidirectional context.
- **Bidirectional Sensitivity:** Changing words *after* `[MASK]` (`"to go fishing"` vs. `"to deposit his paycheck"`) shifts top predictions (`bank` in a riverbank/fishing sense vs. a financial institution/branch), showing why right-hand context matters.
- **Padding Mask Effect:** Proper attention masks keep real-token hidden states consistent with unpadded inputs; removing/corrupting the mask lets real tokens attend to `[PAD]` tokens and alters their hidden representations.

### Task 5: Decoder-Only & Encoder-Decoder Transformers (GPT-2 & T5)
- **Architecture Comparison:** Encoder-only models use bidirectional attention (strong for classification/understanding), decoder-only models use causal masking for autoregressive generation, and encoder-decoder models combine a bidirectional encoder with a causal + cross-attention decoder for sequence-to-sequence tasks.
- **Causal Attention Mask:** Masking future token positions ($j > i$) with $-\infty$ before softmax produces a lower-triangular attention weight matrix with zeros in the upper triangle, preventing tokens from looking ahead during generation.
- **GPT-2 Generation:** Autoregressive decoding generates tokens step by step; greedy decoding favors high-probability/repetitive continuations, while temperature, top-$k$, and top-$p$ sampling introduce controlled diversity.
- **T5 Text-to-Text Tasks:** Prefixed prompts (`translate English to French:`, `translate English to German:`, `summarize:`, `cola sentence:`) show `t5-small` handling translation, summarization, and grammaticality checks within a unified text-to-text interface.

### Task 6: Evaluation on IMDB Subset, Context Window Limits, Scaling & Limitations
- **IMDB 200-Sample Evaluation:** Evaluating `distilbert-base-uncased-finetuned-sst-2-english` on a 200-sample subset of the IMDB test set yields accuracy, precision, recall, F1 score, and throughput metrics, while highlighting domain/length/nuance mismatches between short SST-2 reviews and longer film critiques.
- **Context Window & Truncation:** DistilBERT caps sequence length at `512` tokens; truncating longer reviews can drop late-arriving sentiment cues near the end of a text.
- **Quadratic Attention Scaling ($O(L^2)$):** Measuring forward-pass latency across sequence lengths from `32` to `512` and plotting against both $L$ and $L^2$ illustrates the quadratic compute growth with sequence length.
- **Factual & Hallucination Limitations:** Prompting GPT-2 on factual queries shows that next-token probability modeling does not guarantee factual accuracy or up-to-date knowledge without external grounding or verification.

---

## Overall Practical Conclusion
Working from tokenization and scratch attention implementations up to full encoder-only, decoder-only, and encoder-decoder models clarifies both why Transformer self-attention is so effective and where practical constraints—such as $O(L^2)$ compute cost, fixed context windows, padding masks, and ungrounded generation—require careful engineering in real applications.
