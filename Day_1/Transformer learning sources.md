
# 🔥 Transformer Architecture — Quick but Deep Refresher

## 1. Why Transformers?
Transformers replaced RNNs/LSTMs by allowing:
- Parallel training
- Global context capture
- Better long-range dependency modeling
- Multi-modal capabilities (text, image, audio → LLMs)

---

## ⚙️ 2. Encoder–Decoder Architecture (Original Transformer)
*(From “Attention Is All You Need,” 2017)*

### Encoder Block
Each encoder layer contains:
- Self-Attention (Multi-Head)
- Add & Norm
- Feed-Forward Network (FFN) (Position-wise dense)
- Add & Norm

➡️ **Purpose:** Encode the input sequence into contextual embeddings.

### Decoder Block
Each decoder layer has 3 attention modules:
- Masked Self-Attention (prevents looking ahead, autoregressive)
- Cross-Attention (Encoder → Decoder attention, helps focus on relevant input)
- Feed-Forward Network
- Residuals + LayerNorm everywhere

➡️ **Purpose:** Generate output sequence one token at a time.

---

## 🧠 3. Self-Attention Refresher
Self-attention computes attention scores between every pair of tokens.

**Given:**  
- Query (Q)  
- Key (K)  
- Value (V)  

**Formula:**  
`Attention(Q, K, V) = softmax(QKᵀ / √dₖ) V`

**Why Multi-head?**  
- Multiple projections → different “views” of context (syntax, semantics, coreference, etc.)

**Intuition:**  
“Which words should I pay attention to, and how much?”

---

## ⚡ 4. Positional Encoding
Transformers have no recurrence or convolution, so they need ordering info.

**PE (Original):**
- `sin(position / 10000^(2i/d))`
- `cos(position / 10000^(2i/d))`

**Modern LLMs use:**
- Rotary embeddings (RoPE)
- ALiBi
- Learned position embeddings

---

## 🏗️ 5. What Modern LLMs Use?
- Decoder-only architecture (GPT family)
- Self-attention only (no encoder)
- Masked attention for autoregressive generation

---

## 🧩 6. High-Level Diagram

```
Input → [Embeddings + Positional Encoding]
           ↓
      Encoder Stack (N=6)
           ↓
      Encoded Context
           ↓
      Decoder Stack (N=6)
           ↓
    Output Token Distribution
```

---

## 📚 Best Learning Resources (Curated)

### Blogs
- [Transformers from scratch](https://peterbloem.nl/blog/transformers)
### 🟥 Reddit Threads


### 📝 Medium Articles (High Quality)
- [Illustrated Transformer – Most Popular](https://jalammar.github.io/illustrated-transformer/)s
- [Transformers in Vision & NLP](https://towardsdatascience.com/transformers-141e32e69591)

### 📄 Research Papers (Must-Read)
- ⭐ [Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762)
- [BERT (Encoder-only)](https://arxiv.org/abs/1810.04805)
- [GPT-3 (Decoder-onlyLanguage Models are Few-Shot Learners)](https://arxiv.org/abs/2005.14165)
- [RoPE positional embeddings (used in Llama, GPT-4)](https://arxiv.org/abs/2104.09864)

### 🎥 Best YouTube Videos (Top-Tier Explanations)
**Beginner → Intermediate**
- [Transformers, the tech behind LLMs | Deep Learning Chapter 5](https://www.youtube.com/watch?v=wjZofJX0v4M&t)
- [Stanford CME295 Transformers & LLMs | Autumn 2025 | Lecture 1 - Transformer](https://www.youtube.com/watch?v=Ub3GoFaUcds)
- [How Attention Mechanism Works in Transformer Architecture](https://www.youtube.com/watch?v=OZGgAJ97V00https://www.youtube.com/watch?v=KMHkbXzHn7s&t)
- [Illustrated Guide to Transformers Neural Network: A step by step explanation](https://www.youtube.com/watch?v=4Bdc55j80l8)

**Advanced / Research Level**
- [Andrej Karpathy – State of GPT](https://www.youtube.com/watch?v=bZQun8Y4L2A)
- [Let's build GPT: from scratch, in code, spelled out.](https://www.youtube.com/watch?v=kCc8FmEb1nY)

---

## 🔍 Cheat Sheet Summary (10 Seconds)
- Transformer = Encoder + Decoder + Attention
- Self-Attention → focus on important tokens
- Multi-Head Attention → multiple perspectives
- Positional Encoding → adds order
- Encoder → bidirectional context
- Decoder → autoregressive generation
- Modern LLMs → decoder-only transformers