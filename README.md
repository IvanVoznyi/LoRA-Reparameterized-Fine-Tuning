# LoRA: Reparameterized Fine-Tuning

A tutorial that builds LoRA from an empty file, with its main variants (rsLoRA, DoRA, PiSSA, LoRA+), and measures every
claim on three trained models: an LLM, a Vision Transformer and a convolution + attention hybrid.

Open **`index.html`** in a browser, or the GitHub Pages address below. It is one self-contained page (fonts and syntax colouring load from the internet;
everything else, including the interactive widgets, runs offline).

## What is in this folder

All the Python code is in `python/`; run it from there (`cd python`). The scripts read and write `runs/` and the page templates one folder up.

| File | What it is | Runs on its own? |
|---|---|---|
| `index.html` | The tutorial (22 chapters, interactive) | yes, open it |
| `python/lora.py` | The LoRA library the tutorial teaches line by line: LoRA, rsLoRA, DoRA, PiSSA, LoRA+, merging, the off switch, saving adapters, rank tools, 6 checks | **yes**: `python lora.py check` |
| `python/variants.py` | Each method as its own small copy-ready class (chapter 3), checked against `lora.py` | **yes**: `python variants.py` (needs `lora.py` next to it) |
| `python/merge.py` | Merging, method by method (chapter 18): `merge_lora`, `merge_dora`, `merge_pissa`, ..., `export_merged`, and the checks behind the chapter's numbers | **yes**: `python merge.py` (needs `lora.py` next to it) |
| `python/single/lora_<method>.py` | `python/lora.py` with only one method in it (chapter 9) | **yes**: `python single/lora_dora.py check` |
| `python/make_single.py` | Generates `single/` from `lora.py` and runs each file's checks | yes |
| `python/lab.py` | The 40 fine-tuning runs of Part III (rank, learning rate, layers, forgetting, variants) | needs the earlier books' trained models, see below |
| `python/segment.py` | Chapter 21: a classifier taught person segmentation; `both` = one adapter for two tasks | needs the hybrid model + the people photos |
| `python/detect_segment.py` | Chapter 21: boxes + masks from one adapter; `seeds 10` = every setting with 10 seeds | needs the hybrid model + the people photos |
| `runs/` | Every measured number and picture the page shows (`*.json`, `*.png`) | data |
| `python/build_lora.py`, `python/tables.py`, `lora_template.html`, `part3.html`, `part4.html`, `lora_script.js`, `lora_widgets.js` | Rebuild the page from the code and `runs/` | needs `../ModernTransformer/build.py` and `book_template.html` |

## Using LoRA in your own model

Only `python/lora.py` is needed (PyTorch is the one dependency):

```python
import lora as L

adapters = L.inject(model, [r"blocks\.\d+\.attn\.(q|kv|proj)", r"blocks\.\d+\.mlp\.(w_gate|w_up|w_down)"], r=16, alpha=32)
# ... add a new head if the task is new, then train whatever has requires_grad=True ...
L.set_enabled(model, False)     # the original model, exactly
L.set_enabled(model, True)      # the adapted model
torch.save(L.adapter_state(model), "my_task.pt")   # only the adapter: a few MB
L.merge_all(model)              # fold it in for deployment: no extra cost
# or, to ship a plain model with no LoRA code: import merge; merge.export_merged(model)
```

Variants: `rslora=True`, `dora=True`, `init="pissa"` in `inject`; LoRA+ is `L.param_groups(model, lr, b_ratio=16)`.
If your model has BatchNorm, keep it in eval mode while training an adapter (chapter 16), or the off switch breaks.

## Re-running the measurements

The experiments expect this tutorial's folder next to the earlier books' projects, as on the machine they were made on:

```
Plan/
  LoRADeepDive/        this folder
  ModernTransformer/   book 1: the LLM (runs/modern, data/)
  ModernViT/           book 2: the ViT (runs/modern, data/raw/cifar-100-binary)
  ModernHybrid/        book 3: the hybrid (runs/modern_arch_2020_recipe, data/imagenet64)
  transformer_diagrams/vis_data10/   the ten labelled people photos (read only)
```

| Command | Time on an Apple M2 Max |
|---|---|
| `python lab.py vit` / `llm` / `hybrid` | ~16 / ~11 / ~34 min |
| `python segment.py`, `python segment.py both` | ~6 min, ~5 min |
| `python detect_segment.py`, `python detect_segment.py seeds 10` | ~8 min, ~2.5 h (resumes) |
| `python build_lora.py` | seconds; also regenerates and checks `single/` |

ImageNet itself is not included: download ILSVRC-2012 under its terms from image-net.org.
