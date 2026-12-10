# World families for B0

Five `cvc.world_family/1` families of libcvc's `generated_world` (version 2), 600 m across, each
with a `cvc.world_split/1` split: train 1–9999, validation 10000–10099, test 20000–20099. What each
family is, and why soft ground and a dense city at this size are not families, is in
[docs/learning-validation.md](../../docs/learning-validation.md) §12.2.

```bash
grl-snam train --worlds experiments/families/town.split.json --role train --validation-role validation ...
python experiments/learning_proof/family_headroom.py sweep --split experiments/families/town.split.json ...
cvc terrain family experiments/families/town.family.json --id     # the family's id (libcvc's CLI)
```

A split reads every family file beside it, so the five share this directory; each split names its
own family by id.
