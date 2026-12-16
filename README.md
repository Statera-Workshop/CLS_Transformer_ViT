# CLS_Transformer_ViT

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 1).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | Crop36 (36 classes), ImageNet-pretrained, fine-tuned |
| Verdict | **pass** - converged |
| Metric | top1 = **0.9392** (reference: chance / trivial baseline = 0.0278) |
| Training loss, first 10 % → last 10 % | 0.94145 → 0.05797 |
| Compute | 0.083 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 4/4 pass |

![training loss](results/curve.png)

## Notes

ImageNet-pretrained, fine-tuned 5 epochs at 224 px (adapted)

## Method and Workshop deviations

See the docstring at the top of `code/cls.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/cls.py --model vit
python - <<'EOF'
import json; print(json.load(open("runs/cls_vit/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
