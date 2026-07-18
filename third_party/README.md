# third_party/

DPVO is **not vendored** here (it has its own license and compiled CUDA
extensions). Clone it into this folder:

```bash
git clone https://github.com/princeton-vl/DPVO.git third_party/dpvo_repo
```

Then follow DPVO's own build instructions (its `environment.yml` + `pip install .`)
to compile the CUDA extensions, and download its pretrained weights (see the main
[README](../README.md#2-model-weights-not-committed)).

The code finds the repo at `third_party/dpvo_repo` by default, or wherever the
`DPVO_REPO` environment variable points.
