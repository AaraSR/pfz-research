# checkpoints/

Pretrained `.keras` files are **not** stored in this repository. Put your own files here (the
expected names are in `manifest.json`) or download them from your Hugging Face repo:

    python -m pfz fetch-checkpoints --model st_unet --repo-id AaraSR/pfz-research

`manifest.json` lists the expected file names. `sha256` and `size_bytes` are `null` until you run
`python -m pfz manifest` on your own checkpoints. No checkpoint has been uploaded anywhere by this repository.

HuggingFace Repository: [AaraSR/pfz-research](https://huggingface.co/AaraSR/pfz-research/tree/main)
