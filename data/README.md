# Data

`wikitext-2-raw-v1/` holds the WikiText-2 (raw) language modelling dataset by Merity et al. (2017), exported unchanged from the Hugging Face dataset `Salesforce/wikitext`, configuration `wikitext-2-raw-v1`.

| File | Lines | Used in this project |
|---|---:|---|
| `test.parquet` | 4,358 | Yes: every experiment (287,644 GPT-2 tokens when joined with blank lines) |
| `validation.parquet` | 3,760 | No (included for completeness) |
| `train.parquet` | 36,718 | No (included for completeness) |

Each file has one column, `text`, with one line of the original article text per row. `src/lowrank_lib.py` reads `test.parquet` and joins the lines with `"\n\n"` before tokenizing, exactly as with the Hugging Face copy; the two give identical tokens.

**Source and license.** WikiText is derived from verified Good and Featured Wikipedia articles and is distributed under the Creative Commons Attribution-ShareAlike license (CC BY-SA). Cite: S. Merity, C. Xiong, J. Bradbury, R. Socher, "Pointer Sentinel Mixture Models," ICLR 2017, [arXiv:1609.07843](https://arxiv.org/abs/1609.07843).

GPT-2 weights are not stored here; they download automatically from Hugging Face (`gpt2`) on first run.
