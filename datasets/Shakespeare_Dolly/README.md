---
license: cc-by-sa-3.0
task_categories:
- text-generation
language:
- en
size_categories:
- 1K<n<10K
---

# Summary
`shakespeare-dolly` is a derivative dataset of [`databricks-dolly-15k`](https://huggingface.co/datasets/databricks/databricks-dolly-15k), released under the [Creative Commons Attribution-ShareAlike 3.0 Unported License](https://creativecommons.org/licenses/by-sa/3.0/legalcode).

This dataset blends rewritten and original instruction–response examples designed for instruction-following research.  
Some responses are rewritten by AI in the style of Shakespearean English, while others remain unchanged from the Dolly dataset with simplified structure and new metadata columns.
It was created for our [`ATōMIZER tutorial on Fine-tuning small language models for custom style`](https://www.nola-ai.com/posts/style-tuning-atomizer).

Supported Tasks:
- Instruction Following  
- Stylistic Generation  
- Text-to-Text Generation  

Languages: English  
Version: 1.0  

**Owner: NOLA-AI**

---

# Dataset Overview
`shakespeare-dolly` explores how language models can adapt to stylistic shifts while maintaining semantic alignment with human-written instructions.  
Each example originates from the human-generated Dolly 15k corpus created by Databricks employees and was modified in one of two ways:

1. **Shakespearean Style Rewrite** — Original Dolly responses were rewritten manually to emulate Early Modern English diction and rhythm.  
2. **Column Reduction and Labeling** — Structural simplifications were applied to remove unused columns and introduce new descriptive fields.

This dataset preserves the openness and licensing of the original while demonstrating derivative transformation for creative text generation tasks.

---

# Dataset

## Structure
Each record includes the following fields:

| Field | Description |
|--------|--------------|
| `instruction` | The task or question presented to the model |
| `response` | The generated or rewritten answer |
| `label` | Indicates whether the response was rewritten or left original |
| `style_tag` | Describes the if the row is stylized or not with the tag <STYLIZED>|

### Removed Columns
- `context`  
- `category`