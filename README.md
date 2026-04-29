# better-grayscale

Convert academic papers to grayscale with better separation between colors.

Unlike standard luminance-based conversion, **better-grayscale** uses perceptual
distance (CIEDE2000 Delta E) to assign distinct grayscale values to colours that
are visually different but happen to have the same luminance — making formerly
colour-coded plots still readable when printed in black-and-white.

## How it works

1. **Rasterisation** – Each PDF page is rendered at high resolution (default 300 DPI).
2. **Colour clustering** – Dominant colours are identified with Mini-Batch K-Means in CIELAB space.
3. **Perceptual-distance optimisation** – A 1-D multidimensional scaling (MDS) problem
   is solved so that the grayscale separation between any two colours mirrors their
   original CIEDE2000 Delta E distance.  White (background) and black (text) are locked
   as anchors.
4. **Pixel remapping** – Every pixel is re-mapped using Gaussian-kernel soft assignment
   across all cluster centroids for smooth, anti-aliased output.
5. **PDF assembly** – Re-mapped pages are compiled into a new output PDF.

## Installation

```bash
pip install -r requirements.txt
pip install .
```

## Usage

```bash
better-grayscale input.pdf output_gray.pdf
```

### Options

| Flag | Default | Description |
|---|---|---|
| `--dpi N` | 300 | Rasterisation resolution |
| `--clusters K` | 10 | Number of K-Means colour clusters (2–20) |
| `--monochrome-threshold T` | 5.0 | Pages with colour variance below this are converted via simple L* mapping |
| `--blend-sigma S` | 3.0 | Gaussian blending kernel width (CIELAB units) |
| `--verbose` / `-v` | off | Print progress |

## Technology stack

| Purpose | Library |
|---|---|
| PDF rendering | [PyMuPDF](https://pymupdf.readthedocs.io/) |
| Colour math & Delta E | [scikit-image](https://scikit-image.org/) |
| Clustering | [scikit-learn](https://scikit-learn.org/) |
| Optimisation | [scipy.optimize](https://docs.scipy.org/doc/scipy/reference/optimize.html) |
| Matrix ops | [NumPy](https://numpy.org/) |

## Running tests

```bash
pip install pytest
pytest tests/
```
