# Contributing

For a reproducible report, include the PFSS-Torch and PyTorch versions, operating system, dtype, device, grid size, radius and the smallest example that demonstrates the behavior. Try to reproduce with the synthetic example first. Only share data you are authorized to redistribute.

For a code change, create a branch, install with `python -m pip install -e ".[dev,solar]"`, then run `python -m unittest discover -s tests -v` and `python tools/check_examples.py solar --report /tmp/pfss-examples.json`. Add a regression test. Report the physical units and field conventions if a numerical result changes. Explain any proposed reference update and retain the old results for comparison.

Keep optional imports lazy. New examples should run offline. Keep FITS observations, local paths, notebooks with private outputs and credentials out of contributions. See [the reproduction guide](docs/reproduction.md) for checks requiring the separate archive.

## Build the documentation

From the source root with the solar and dev extras installed, run the following commands. The first writes an interactive viewer and a synthetic figure. The second builds a standalone HTML file with all guides and the viewer embedded.

```sh
python tools/gallery.py build/art
python tools/build_site.py build/art build/1.1.0/index.html
```

Open the generated page locally and check the links, equations and interactive field lines before distributing a new version.
