# Pocket LLM · One-bit Lily

Lily is a **4,744-byte offline chatbot** written in 36 lines of ASCII Python. [bit.py](bit.py) contains all 18,820 one-bit weights, a word-level attention encoder and a character decoder. Each new character takes a handful of bitwise operations and population counts.

## Try it

Download [bit.py](https://raw.githubusercontent.com/lyang36/pocket_llm/main/bit.py) and run it with Python 3.12 or later. The standard library is enough. Press Enter on a blank line to quit.

```sh
python bit.py
```

```
> My name is Ada
Lily> nice to meet you, Ada!
> What is my name?
Lily> you're Ada!
> I like cats.
Lily> i love their tiny purrs!
> I'm scared of cats.
Lily> hold my hand. i'm here.
> Tell me a story, not a joke.
Lily> a seed sneezed. a forest grew!
> Tell me a joke, not a story.
Lily> what do frogs eat? french flies!
```

These are practice examples. Lily is a small English dialogue experiment. She has 56 possible reply patterns, including three that use a name. She can recognize new ways of asking for familiar things. She cannot invent a new story, look up a fact, or reliably handle several requests in one sentence. Only the name persists across turns.

## What one bit means

The complete script is 4,744 ASCII bytes over 36 lines. All 18,820 matrix and vector entries are signs. Each occupies one bit before text encoding. The attention calculations use floating point and three shared scale factors. The next-character loop uses integer bitwise operations.

| Constant | Meaning |
| --- | --- |
| `V` | The 33 output symbols, including newline to stop and a name placeholder |
| `S` | Three scale factors for attention, the residual update and pooling |
| `s` | 2,942 Base85 characters carrying 18,820 sign bits, a leading marker and byte padding |
| `H`, `T` | Hash offsets and verification tags for the input vocabulary |

The binary matrices total 2,353 bytes when packed. The 7,040 encoder signs and 11,780 decoder signs give this model more parameters than the previous 5,168-weight model. The smaller precision makes the full script 489 bytes shorter than `short_std.py`.

## How it works

The encoder lowercases the prompt, normalizes curly apostrophes and keeps English words in order. Each word gets an embedding from `E`. The small hash distinguishes 328 training tokens, including name-state markers. Most unfamiliar words share one unknown vector. An unseen word can occasionally match the tag for a known word. Punctuation and numbers are mostly lost. Prompt length has no fixed cutoff, and attention time grows quadratically with word count.

For each word the first call to `mix` computes causal attention over that word and all earlier words. `A` projects the query and `B` projects the result into the residual stream. A second call to `mix` uses `U` to pool the contextualized vectors. The highest scoring row of `R` selects one of 56 learned conditioning vectors in `C`. Three rows are masked when there is no name. The command line recognizes "Call me Ada" and "My name is Ada", stores one name and inserts it at the generated placeholder.

The decoder starts with newline. For each position, `c` is the selected vector, `p` the matching row of `L`, and `f` the row of `F` for the previous character. All three vectors are 76 signs wide. For each channel the expression `(c+p)*f+c*p` gives 3 when all three signs agree and -1 otherwise. The mask `m` marks exactly those agreements. Counting the positive bits that overlap each row of `O` ranks characters just like a signed dot product. The winner feeds back into the next step. The script contains no list of reply strings. The discrete conditioning choice limits it to the learned repertoire even though the decoder generates each character.

## Where the model came from

The previous pruned and fine-tuned [stories260K](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K) checkpoint supplied the next-character predictions for one example per reply. With the correct prefixes supplied, the predictions matched the written training targets. See [NOTICE.txt](NOTICE.txt) for attribution.

This version changes the architecture. It trains a new attention encoder on labeled dialogue and a binary character decoder on the earlier model's predictions. Training gradually pushed the weights toward signs, then tested individual and paired bit flips. The original transformer layers are absent from the runtime. Improvements combine architecture changes, additional practice questions and tuning. These tests do not isolate a benefit from one-bit precision alone.

## Results

Exact matches require the chosen reference reply, including punctuation. Each test question has a single reference. The small sets cover this character's topics only.

| Set | Previous short_std.py | bit.py |
| --- | ---: | ---: |
| Original practice prompts | 406/406 | 406/406 |
| Practice with contrasting meanings | 45/45 | 45/45 |
| Added practice prompts | 41/188 | 188/188 |
| Development paraphrases | 7/53 | 47/53 |
| Development contrasts | 1/12 | 9/12 |
| Development probe | 5/15 | 12/15 |
| Fresh wording after model selection | 5/32 | 20/32 |
| Fresh subset excluding possible unknown-word augmentation matches | 4/27 | 15/27 |

The 32 fresh questions have different reference replies and no exact normalized training matches. Five become possible training patterns when unfamiliar words map to the unknown embedding. The final row excludes all five. All 32 produced complete familiar replies. Twelve missed the intended answer. For example, "I'm not feeling very happy." got "want a hug, little friend?" while "Big dogs scare me." got "i love their wagging tails!" The earlier development sets informed the training examples. Their scores overstate performance on new wording.

## Verification and rebuilding

Clone this repository to get the model, data, test scripts and checkpoints. Run these commands from its root directory. The first two checks need only Python 3.12 or later.

```powershell
python -I -S test_bit.py -v
python -I -S verify_bit.py bit.py --show
```

Install NumPy with `python -m pip install -r requirements.txt` for the next commands. `pack_bit.py` rebuilds the standalone file from the two saved final checkpoints, checks every sign and tests each decoder trajectory. `check_bit_data.py` checks the stricter 27-question split.

```powershell
python pack_bit.py
python check_bit_data.py
```

To replay the final discrete tuning from the included intermediate checkpoints, run the following commands in a separate copy. These overwrite the output checkpoints and script in that copy.

```powershell
python tune_rank.py rank_76_36_1
python tune_bit_encoder.py bin_enc_16_41
python pack_bit.py
```

The earlier training stages used Python 3.12, NumPy 2.5.2 and PyTorch 2.6.0 on CPU. To repeat those stages, run the two commands below before the tuning commands. The random seeds are fixed. Multithreaded training can produce different signs and scores on reruns. Use the included final checkpoints for the exact tested script.

```powershell
python fit_rank.py 76 36 1450 1
python train_bit_encoder.py 16 41 5400 1
```
