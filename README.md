# Pocket LLM · One-bit Lily

Lily is a **4,744-byte chatbot**. All 18,820 one-bit weights and the code that runs them fit in [36 lines of Python](bit.py).

**[Chat with Lily in your browser][chat]** · [Download bit.py](https://raw.githubusercontent.com/lyang36/pocket_llm/main/bit.py)

The demo opens in LiveCodes and runs [this version of bit.py](https://github.com/lyang36/pocket_llm/blob/e95d2efb548e82b1d460ea51424464112791123ce4aa7621eebdd5d72ef2db8e/bit.py) in your browser with Pyodide. Give Python a few seconds to load, then try `Call me Ada` followed by `What is my name?`

### Sample replies

<details>
<summary>I like cats.</summary>

> i love their tiny purrs!

</details>
<details>
<summary>I'm scared of cats.</summary>

> hold my hand. i'm here.

</details>
<details>
<summary>Tell me a story, not a joke.</summary>

> a seed sneezed. a forest grew!

</details>

### Run offline

Download just `bit.py` and run it with Python 3.12 or later. Press Enter on a blank line to quit.

```sh
python bit.py
```

Lily uses attention over the words in your prompt to choose one of 56 learned reply patterns. A short loop generates the reply one character at a time. The weights in `s` are +1 or -1. Attention uses floating-point math and three shared scales in `S`. Unfamiliar questions can get an unrelated answer.

### Model credit

Lily's decoder learned from a pruned, fine-tuned version of **Andrej Karpathy's [stories260K checkpoint](https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K)**. Karpathy trained the [TinyLlamas](https://huggingface.co/karpathy/tinyllamas) models on [TinyStories](https://arxiv.org/abs/2305.07759) by Ronen Eldan and Yuanzhi Li.

<details>
<summary>Upstream MIT license</summary>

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

[chat]: <https://livecodes.io/?mode=result&html=%3Cstyle%3Ebody%7Bfont%3A17px%2F1.5%20system-ui%3Bmax-width%3A36em%3Bmargin%3A7vh%20auto%3Bpadding%3A0%205%25%3Bbackground%3A%23f6f7ed%3Bcolor%3A%23184937%7Dp%7Bwhite-space%3Apre-wrap%3Boverflow-wrap%3Aanywhere%7Dform%7Bdisplay%3Aflex%3Bgap%3A8px%3Bpadding-bottom%3A56px%7Dinput%2Cbutton%7Bfont%3Ainherit%3Bpadding%3A10px%3Bborder%3A1px%20solid%3Bborder-radius%3A12px%7Dinput%7Bflex%3A1%3Bmin-width%3A0%7Dbutton%7Bbackground%3A%23184937%3Bcolor%3Awhite%3Bpadding%3A0%2020px%7D%3C%2Fstyle%3E%3Ch1%3EOne-bit%20Lily%3C%2Fh1%3E%3Cp%20id%3Dt%20aria-live%3Dpolite%3ELoading%20Lily...%3C%2Fp%3E%3Cform%20id%3Df%3E%3Cinput%20id%3Dq%20placeholder%3D%22Type%20a%20message%22%20maxlength%3D240%20disabled%3E%3Cbutton%20disabled%3ESend%3C%2Fbutton%3E%3C%2Fform%3E%3Cscript%20src%3Dhttps%3A%2F%2Fcdn.jsdelivr.net%2Fpyodide%2Fv0.27.7%2Ffull%2Fpyodide.js%3E%3C%2Fscript%3E%3Cscript%3E%0A%28async%28%29%3D%3E%7B%0Alet%20p%3Dawait%20loadPyodide%28%29%2Ca%3Dawait%20fetch%28%22https%3A%2F%2Fraw.githubusercontent.com%2Flyang36%2Fpocket_llm%2Fe95d2efb548e82b1d460ea51424464112791123ce4aa7621eebdd5d72ef2db8e%2Fbit.py%22%29%0Ap.globals.set%28%22__name__%22%2C%22lily%22%29%0Ap.runPython%28await%20a.text%28%29%29%0Alet%20r%3Dp.globals.get%28%22reply%22%29%2Cn%3D%22%22%0At.textContent%3D%22Lily%20%20%20%22%2Br%28%22hello%22%29%0Aq.disabled%3Df.lastChild.disabled%3Dfalse%0Aq.focus%28%29%0Af.onsubmit%3De%3D%3E%7B%0Ae.preventDefault%28%29%0Alet%20s%3Dq.value.trim%28%29%2Cm%3Ds.match%28%2F%5E%28%3F%3Amy%20name%20is%7Ccall%20me%29%20%28%5B%5Cw%27-%5D%7B1%2C24%7D%29%5B.!%5D%3F%24%2Fi%29%0Aif%28!s%29return%0Aif%28m%29n%3Dm%5B1%5D%0At.textContent%2B%3D%22%5Cn%5CnYou%20%20%20%22%2Bs%2B%22%5CnLily%20%20%20%22%2Br%28s%2Cn%2C!!m%29%0Aq.value%3D%22%22%0Aq.focus%28%29%0Af.scrollIntoView%28%29%0A%7D%0A%7D%29%28%29.catch%28e%3D%3Et.textContent%3D%22Could%20not%20load%20Lily.%20Reload%20or%20run%20bit.py%20locally.%22%29%0A%3C%2Fscript%3E>
