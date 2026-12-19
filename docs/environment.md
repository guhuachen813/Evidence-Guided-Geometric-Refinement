# Reproduction environments

`requirements.txt` gives flexible minimum versions for the public components.
`requirements-reproduction.txt` pins their direct dependencies as tested on
Linux x86-64 with CPython 3.12.3 and CPU-only PyTorch (no CUDA). Install into
an isolated environment and run the data-free tests. GitHub Actions uses the
Ubuntu 24.04 runner and a supported CPython 3.12 patch version; the job prints
its resolved interpreter version:

```bash
python -m pip install -r requirements-reproduction.txt
PYTHONPATH=src python -m unittest discover -s tests -v
python examples/synthetic_check.py
```

The archived manuscript runs include CUDA training and inference on a separate
GPU environment. No complete package snapshot tying the original Python,
PyTorch, TorchVision, CUDA or driver versions to those runs was available in
the archived records checked for this release. The CPU pins document the
public verification environment only; they do not establish exact versions or
bitwise reproduction for the original GPU runs.
