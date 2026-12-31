# Tyrosine from Python

Evolves a network that computes XOR, with the Python package `tyrosine`.

```sh
pip install tyrosine
python xor.py new walker                # start a lineage called "walker"
python xor.py list                      # list saved lineages
python xor.py resume walker             # continue a saved lineage
python xor.py fork walker 20 walker-2   # "walker-2", from generation 20 of "walker"
```

Lineages are saved in the folder `xor-project/`. To see them in a window, open that folder in
[`tyrosine-manager`](../../tyrosine-manager/). The
[user guide](../../docs/USER_GUIDE.md#3-using-the-python-package) explains the rest.

To use the copy of Tyrosine in this repository, install it with
`pip install ../../tyrosine-python` (needs Rust).
