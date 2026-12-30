# Caliper

**Run a 14B model on one 16 GB card, and prove every word it gives you.**

Caliper is a local inference engine with an exact mode: every token is checked
against the model's original full-precision weights before you get it.

Built by Aetherion Substrata Ltd.

## Results

14B dense model, one 16 GB card, single stream:

| mode | what you get | tokens a second |
| --- | --- | --- |
| Resident | the whole model held on the card, no measurable loss | 12.4 |
| Exact | every token the one the original weights choose | 1.9 |

Quality of resident mode against the original model:

| | perplexity | quiz |
| --- | --- | --- |
| original | 51.928 | 26/40 |
| Caliper | 51.901 | 26/40 |

Exact mode repeats token for token at a fixed guess length.

## What it does

- Two modes, one switch, both loaded once and shared
- Its own chat page: copy, regenerate, attach files, export
- Shows you which words the original model would have chosen differently, and
  swaps them in with a click
- Compare any reply against exact mode, word by word
- Works with chat clients and agents on the same PC
- Runs dense Qwen2 and Llama-style models. Bring your own weights
- Everything stays on your PC

## Download

The app download goes up on this page. Press **Watch > Releases** to be told
the moment it lands.

## Licence

Free to use. Not open source: no copying, changing or reselling. See LICENSE.
