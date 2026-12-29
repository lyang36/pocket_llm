# Pocket LLM · One-bit Lily

Lily is a **4,744-byte offline chatbot**. All 18,820 one-bit weights and the code that runs them fit in [36 lines of Python](bit.py).

[Download bit.py](https://raw.githubusercontent.com/lyang36/pocket_llm/main/bit.py) and run it with Python 3.12 or later. No packages or model downloads needed.

```sh
python bit.py
```

```text
> I like cats.
Lily> i love their tiny purrs!
> I'm scared of cats.
Lily> hold my hand. i'm here.
> Tell me a story, not a joke.
Lily> a seed sneezed. a forest grew!
```

Try `Call me Ada`, then `What is my name?` Press Enter on a blank line to quit.

Lily uses attention over the words in your prompt to choose one of 56 learned reply patterns. A short loop generates the reply one character at a time. The weights in `s` are +1 or -1. Attention uses floating-point math and three shared scales in `S`. Unfamiliar questions can get an unrelated answer.

<details>
<summary>Model credit and upstream license</summary>

A pruned, fine-tuned version of Andrej Karpathy's [stories260K](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K) supplied the decoder's training targets.

```text
MIT License
Copyright (c) 2023 Andrej

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

</details>
