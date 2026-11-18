# TF-IDF and BM25 — Full Documentation

> Reference notes for the RAG project retrieval stage.
> Covers TF-IDF, then BM25, then a line-by-line explanation of our `bm25_scores` function.

---

## 1. The problem retrieval solves

Given a **question**, we must find the few **chunks** (slices of files) most likely to answer it, out of ~18,000. We do it by **lexical matching**: score each chunk by the words it shares with the question, return the top-k.

Two scoring methods are classic:

- **TF-IDF** — the simple baseline.
- **BM25** — TF-IDF with two important fixes. *(This is what we implement.)*

Both rest on the same idea:

> A word matters to a chunk if it appears **often in that chunk**, **unless** it appears **everywhere in the corpus**.

---

## 2. TF-IDF

TF-IDF multiplies two numbers: **TF** (how often) × **IDF** (how rare).

### 2.1 Term Frequency (TF)

How many times a term `t` appears in one document `d`, usually scaled by the document's length:

```
TF(t, d) = count(t in d) / total_words(d)
```

Example: in a 500-word article, "panda" appears 15 times → `TF = 15/500 = 0.03`.

**Meaning:** more mentions → more relevant.

### 2.2 Inverse Document Frequency (IDF)

How rare the term is across all `N` documents:

```
IDF(t) = log( N / df(t) )
```

where `df(t)` = number of documents containing `t`.

- Common word ("the"): in all 1000 docs → `log(1000/1000) = log(1) = 0`.
- Rare word ("bamboo"): in 10 docs → `log(1000/10) = log(100) ≈ 2`.

**Meaning:** rare words are informative; common words tell you nothing. `log` keeps rare words from dominating by a crazy margin.

### 2.3 The TF-IDF score

```
TF-IDF(t, d) = TF(t, d) × IDF(t)
```

Multiply because **both** must hold: a frequent word that is also rare is a strong signal. A frequent-but-common word ("the") scores 0 because its IDF is 0.

### 2.4 Worked example

Corpus of 3 documents:

| Doc | Text | Words |
|-----|------|-------|
| 1 | the cat sat on the mat | 6 |
| 2 | the cat caught the mouse | 5 |
| 3 | the dog barked at the cat | 6 |

Score "mouse" in Doc 2:

```
TF  = 1/5 = 0.2
IDF = log(3/1) = log(3) ≈ 0.477
TF-IDF = 0.2 × 0.477 ≈ 0.095
```

"the" scores 0 everywhere: `IDF = log(3/3) = 0`.

### 2.5 Why TF-IDF isn't enough — two weaknesses

**Weakness 1 — linear term frequency (keyword stuffing).**
If a word appears 100 times, TF-IDF gives it 100× the score of appearing once. A spam page repeating "shoes" 500 times wins unfairly.

**Weakness 2 — document length bias.**
A long document accumulates word matches just by being long. A 500-page book mentioning "cat" 15 times beats a focused 1-page article mentioning it 6 times — even though the short one is entirely about cats.

BM25 fixes exactly these two problems.

---

## 3. BM25 (Best Matching 25)

### 3.1 What BM25 fixes

- **Saturation** → extra mentions give diminishing returns (fixes weakness 1).
- **Length normalization** → long documents are penalized against the corpus average (fixes weakness 2).
- Same **IDF** idea (rare = informative), in a slightly sharper form.

### 3.2 The full formula

```
                 ┌─ for each word in the query ─┐
score(chunk) =  Σ   IDF(word) × TF_component(word, chunk)
                word

                        f · (k1 + 1)
TF_component = ────────────────────────────────────
                f + k1 · ( 1 − b + b · |D|/avgdl )

                   N − df + 0.5
IDF = ln( ───────────────────── + 1 )
                    df + 0.5
```

### 3.3 Each symbol explained

| Symbol | Meaning | In our code |
|--------|---------|-------------|
| `f` | how many times **this query word** appears in **this chunk** | `freq` (from postings) |
| `\|D\|` | total length (token count) of **this chunk** | `index.doc_len[chunk_id]` |
| `avgdl` | average chunk length across the whole corpus | `index.avgdl` |
| `df` | number of chunks that contain the word | `len(posting)` |
| `N` | total number of chunks | `index.n_chunks` (`n`) |
| `k1` | saturation knob (≈ 1.5) — how fast TF flattens | `k1` |
| `b` | length-penalty knob (≈ 0.75) — how much length matters | `b` |

> **Key distinction:** `f` is about **one word** (this query word, this chunk). `|D|` is about the **whole chunk** (its total size, any words). Within one chunk, `|D|` is fixed; `f` changes per query word.

### 3.4 IDF — what each operation means

```
IDF = ln( 1 + (N − df + 0.5) / (df + 0.5) )
```

Built up piece by piece:

1. **`(N − df) / df`** → "how surprising is this word?" Compares chunks that *don't* have it (`N − df`) to chunks that *do* (`df`). Rare word → big; common word → near 0.
2. **`+ 0.5`** (top and bottom) → smoothing; avoids divide-by-zero and keeps the math stable at the extremes.
3. **`ln`** → compresses the scale, so a word 1000× rarer isn't worth 1000× more (just a few times more). Stops one rare word from dominating.
4. **`+ 1`** inside the log → keeps IDF **≥ 0**. Without it, a word in more than half the chunks gives a ratio < 1, and `log(<1)` is negative — a negative weight would wrongly *subtract* score. The `+1` floors a useless word at 0.

### 3.5 The TF component — what each operation means

```
TF_component = f · (k1 + 1) / ( f + k1 · (1 − b + b · |D|/avgdl) )
```

- **The fraction saturates.** As `f` grows, top grows like `f·(k1+1)`, bottom like `f` → the ratio approaches a **ceiling of `k1+1`** and stops. That's why the 2nd mention helps a lot and the 40th barely.
- **`k1` (in the denominator)** sets *how fast* it flattens. Small `k1` → saturates early; large `k1` → stays near-linear longer.
- **`(k1 + 1)` (on top)** scales the curve so the ceiling is a clean `k1+1`.
- **`|D| / avgdl`** = this chunk's length vs. average. It's in the denominator, so a **long chunk → bigger bottom → smaller score** (penalized for matching by accident).
- **`1 − b + b·(…)`** is a dial:
  - `b = 0` → term becomes `1` → length ignored.
  - `b = 1` → full length penalty.
  - `b = 0.75` → the standard blend.

### 3.6 Worked example (BM25)

`N = 4`, word in 2 chunks → `df = 2`, `avgdl = 100`. Chunk A: `f = 4`, `|D| = 100`, `k1 = 1.5`, `b = 0.75`.

```
IDF = ln(1 + (4 − 2 + 0.5)/(2 + 0.5)) = ln(1 + 1.0) = ln(2) ≈ 0.69

length_norm = 1 − 0.75 + 0.75·(100/100) = 1.0
TF_component = 4·2.5 / (4 + 1.5·1.0) = 10 / 5.5 ≈ 1.82

BM25 contribution = 0.69 × 1.82 ≈ 1.26
```

Bump `f` from 4 → 40: TF_component only rises 1.82 → ~2.41 (saturation). Make the chunk 5× longer (`|D| = 500`): TF_component drops 1.82 → 1.0 (length penalty).

---

## 4. Our `bm25_scores` function, explained

```python
def bm25_scores(index, query_tokens, k1=1.5, b=0.75):
    scores = {}
    n = index.n_chunks
    avgdl = index.avgdl
    for token in query_tokens:
        posting = index.postings.get(token)
        if posting is None:
            continue
        df = len(posting)
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        for chunk_id, freq in posting:
            denos = freq + k1 * (1 - b + b * (index.doc_len[chunk_id] / avgdl))
            tf = (freq * (k1 + 1)) / denos
            scores[chunk_id] = scores.get(chunk_id, 0) + (idf * tf)
    return scores
```

Line by line — **what each calculation means and what each number is for:**

| Line | What it does | Why / what the number is |
|------|--------------|--------------------------|
| `scores = {}` | empty map `chunk_id → running score` | we accumulate evidence here |
| `n = index.n_chunks` | total number of chunks (`N`) | needed by IDF to judge rarity |
| `avgdl = index.avgdl` | average chunk length | needed by the length penalty |
| `for token in query_tokens` | loop each query word | this is the `Σ over query words` |
| `posting = index.postings.get(token)` | the term's list of `(chunk_id, freq)` | tells us which chunks have the word, and how often |
| `if posting is None: continue` | skip words not in the corpus | a word nowhere adds nothing |
| `df = len(posting)` | document frequency (`df`) | how many chunks contain the word |
| `idf = math.log(1 + (n - df + 0.5)/(df + 0.5))` | the word's rarity weight (`IDF`) | rare word → big; common → ~0 |
| `for chunk_id, freq in posting` | loop each chunk with the word | `freq` is `f` for this chunk |
| `index.doc_len[chunk_id]` | this chunk's length (`\|D\|`) | the length-penalty input |
| `denos = freq + k1*(1 - b + b*(dl/avgdl))` | denominator of the TF fraction | makes it **saturate** + apply **length penalty** |
| `tf = (freq*(k1+1))/denos` | the saturating **TF component** | value between 0 and `k1+1` |
| `scores[chunk_id] = scores.get(chunk_id, 0) + idf*tf` | add `IDF × TF_component` | accumulate evidence across query words |
| `return scores` | `{chunk_id: score}` | later sorted to get the top-k |

**The `scores.get(chunk_id, 0)` trick:** "this chunk's total so far, or 0 the first time." This is how a chunk matching **several** query words sums all their contributions.

> Naming note: `denos` = *denominator*; `tf` here is the *TF component* (the whole fraction), while `freq` is the raw term frequency `f`.

---

## 5. How it maps to the index (the stored tables)

The index (`BM25Index`) stores exactly what the formula consumes:

| Field | Holds | Used for |
|-------|-------|----------|
| `postings` | `term → [(chunk_id, freq), …]` | gives `f` and (via length) `df` |
| `doc_len` | token count per chunk | `\|D\|` |
| `avgdl` | average chunk length | length penalty |
| `n_chunks` | total chunks | `N` in IDF |
| `sources` | `(file_path, start, end)` per chunk | turn a winning `chunk_id` back into a result |

Building (indexing) fills these once; scoring (retrieval) just reads them. Nothing is recomputed per query.

---

## 6. Cheat sheet

- **TF** — how often a word is in a chunk.
- **DF** — how many chunks contain a word.
- **IDF** — rarity weight: `ln(1 + (N−df+0.5)/(df+0.5))`.
- **Saturation (`k1`)** — extra mentions give diminishing returns; ceiling `k1+1`.
- **Length penalty (`b`)** — long chunks discounted vs `avgdl`.
- **Score** — `Σ IDF × TF_component`, over query words, then sort → top-k.

## 7. Defaults and tuning

- `k1 = 1.5`, `b = 0.75` are standard defaults (Elasticsearch uses `k1 = 1.2`).
- Lower `k1` → flattens sooner. Higher `b` → punishes long chunks harder.
- Report the effect of `max_chunk_size` on recall@k in the README.

---

*Implemented from scratch (no BM25 library) so every number is explainable.*
