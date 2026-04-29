"""
better_grayscale/converter.py

Core conversion pipeline for the perceptual distance (Delta E) aware PDF
grayscale converter.

Pipeline:
    Phase A – Extraction and Quantization
        1. Rasterize each PDF page at high resolution (default 300 DPI).
        2. Convert the RGB image to CIELAB (perceptually uniform colour space).
        3. Subsample pixels and run K-Means clustering to find dominant colours.

    Phase B – Perceptual Distance Optimisation
        1. Compute the pairwise CIEDE2000 Delta E matrix between cluster centroids.
        2. Lock the background centroid (L* > 90, highest frequency) to g = 100.
        3. Lock the text/axes centroid (lowest L*, L* < 10) to g = 0.
        4. Solve a 1-D MDS problem (L-BFGS-B) to assign grayscale values to the
           remaining centroids so that their separation mirrors the original
           perceptual distances.

    Phase C – Reconstruction
        1. For every pixel, compute a distance-weighted blend across all centroids
           (Gaussian kernel in CIELAB space) and apply the optimised grayscale
           values – this smoothly handles anti-aliased edges.
        2. Compile the resulting grayscale images into a new output PDF.
"""

from __future__ import annotations

import io
import math
from typing import Optional

import numpy as np
from PIL import Image
from scipy.optimize import minimize
from skimage.color import deltaE_ciede2000, rgb2lab
from sklearn.cluster import MiniBatchKMeans

# ---------------------------------------------------------------------------
# Phase A helpers
# ---------------------------------------------------------------------------


def rasterize_page(page, dpi: int = 300) -> np.ndarray:
    """Rasterize a PyMuPDF page to a float32 RGB array in [0, 1].

    Parameters
    ----------
    page:
        A ``fitz.Page`` object.
    dpi:
        Rasterisation resolution in dots per inch.

    Returns
    -------
    np.ndarray
        Shape ``(H, W, 3)``, dtype ``float32``, values in ``[0, 1]``.
    """
    import fitz  # local import keeps the rest of the module testable without fitz

    mat = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    return img.astype(np.float32) / 255.0


def rgb_to_lab(rgb_image: np.ndarray) -> np.ndarray:
    """Convert a float32 RGB image in [0, 1] to CIELAB.

    Parameters
    ----------
    rgb_image:
        Shape ``(H, W, 3)``, float32 in ``[0, 1]``.

    Returns
    -------
    np.ndarray
        Shape ``(H, W, 3)``, float64 in LAB space (L* in [0, 100]).
    """
    return rgb2lab(rgb_image)


def is_monochrome(lab_image: np.ndarray, threshold: float = 5.0) -> bool:
    """Return *True* when the page has negligible colour variation.

    Monochrome pages skip the expensive optimisation pipeline and fall back to
    a simple L*-channel grayscale mapping.

    Parameters
    ----------
    lab_image:
        Shape ``(H, W, 3)`` CIELAB image.
    threshold:
        Sum of ``a*`` and ``b*`` channel variances below which the page is
        considered monochrome.
    """
    a_var = float(np.var(lab_image[:, :, 1]))
    b_var = float(np.var(lab_image[:, :, 2]))
    return (a_var + b_var) < threshold


def subsample_pixels(lab_image: np.ndarray, max_pixels: int = 50_000) -> np.ndarray:
    """Return a flat array of LAB pixels, downsampled when the image is large.

    Parameters
    ----------
    lab_image:
        Shape ``(H, W, 3)`` CIELAB image.
    max_pixels:
        Maximum number of pixels to return.

    Returns
    -------
    np.ndarray
        Shape ``(N, 3)`` where ``N <= max_pixels``.
    """
    h, w, _ = lab_image.shape
    total = h * w
    if total <= max_pixels:
        return lab_image.reshape(-1, 3)
    step = max(1, math.ceil(math.sqrt(total / max_pixels)))
    return lab_image[::step, ::step, :].reshape(-1, 3)


def cluster_colors(
    lab_pixels: np.ndarray,
    n_clusters: int = 10,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, MiniBatchKMeans]:
    """Run Mini-Batch K-Means on LAB pixels.

    Parameters
    ----------
    lab_pixels:
        Shape ``(N, 3)`` array of CIELAB pixels.
    n_clusters:
        Number of clusters ``K``.
    random_state:
        Random seed for reproducibility.

    Returns
    -------
    centroids : np.ndarray
        Shape ``(K, 3)`` cluster centroids in LAB space.
    frequencies : np.ndarray
        Shape ``(K,)`` fractional frequency of each cluster (sums to 1).
    kmeans : MiniBatchKMeans
        Fitted clustering model (used for ``predict`` / ``transform``).
    """
    n_clusters = min(n_clusters, len(lab_pixels))
    kmeans = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=3,
        max_iter=200,
    )
    labels = kmeans.fit_predict(lab_pixels)
    counts = np.bincount(labels, minlength=n_clusters)
    frequencies = counts / counts.sum()
    return kmeans.cluster_centers_, frequencies.astype(np.float64), kmeans


# ---------------------------------------------------------------------------
# Phase B helpers
# ---------------------------------------------------------------------------


def compute_delta_e_matrix(centroids: np.ndarray) -> np.ndarray:
    """Compute the pairwise CIEDE2000 Delta E matrix for *centroids*.

    Parameters
    ----------
    centroids:
        Shape ``(K, 3)`` array of CIELAB centroids.

    Returns
    -------
    np.ndarray
        Symmetric ``(K, K)`` matrix of CIEDE2000 distances.
    """
    k = len(centroids)
    delta_e = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        for j in range(i + 1, k):
            lab1 = centroids[i].reshape(1, 1, 3)
            lab2 = centroids[j].reshape(1, 1, 3)
            de = float(deltaE_ciede2000(lab1, lab2)[0, 0])
            delta_e[i, j] = de
            delta_e[j, i] = de
    return delta_e


def identify_fixed_clusters(
    centroids: np.ndarray,
    frequencies: np.ndarray,
) -> tuple[Optional[int], Optional[int]]:
    """Identify the background and text/axes cluster indices.

    Background cluster:
        Highest-frequency cluster with L* > 90 → locked to grayscale 100
        (white).

    Text/axes cluster:
        Cluster with the lowest L* among those with L* < 10 → locked to
        grayscale 0 (black).

    Parameters
    ----------
    centroids:
        Shape ``(K, 3)`` CIELAB centroids.
    frequencies:
        Shape ``(K,)`` fractional frequencies.

    Returns
    -------
    bg_idx : int or None
        Index of the background cluster (or *None* if not found).
    text_idx : int or None
        Index of the text/axes cluster (or *None* if not found).
    """
    k = len(centroids)

    # Background: highest-frequency cluster with L* > 90
    bg_candidates = [(i, frequencies[i]) for i in range(k) if centroids[i][0] > 90]
    bg_idx: Optional[int] = (
        max(bg_candidates, key=lambda x: x[1])[0] if bg_candidates else None
    )

    # Text/axes: darkest cluster with L* < 10
    text_candidates = [(i, centroids[i][0]) for i in range(k) if centroids[i][0] < 10]
    text_idx: Optional[int] = (
        min(text_candidates, key=lambda x: x[1])[0] if text_candidates else None
    )

    return bg_idx, text_idx


def optimize_grayscale_values(
    centroids: np.ndarray,
    frequencies: np.ndarray,
    delta_e_matrix: np.ndarray,
    bg_idx: Optional[int],
    text_idx: Optional[int],
) -> np.ndarray:
    """Find the 1-D grayscale values that best preserve perceptual distances.

    Objective (stress function):

        Minimise  Σ_{i<j}  w_ij · (|g_i − g_j| − α · ΔE_ij)²

    where
        w_ij = freq_i · freq_j · (1 + ΔE_ij)
        α    = 95 / max(ΔE)   (adaptive scaling so the solver stays in bounds)

    Fixed anchors: background → 100, text/axes → 0.

    Parameters
    ----------
    centroids:
        Shape ``(K, 3)`` CIELAB centroids.
    frequencies:
        Shape ``(K,)`` fractional frequencies.
    delta_e_matrix:
        Shape ``(K, K)`` pairwise CIEDE2000 distances.
    bg_idx:
        Index of the background cluster, or *None*.
    text_idx:
        Index of the text/axes cluster, or *None*.

    Returns
    -------
    np.ndarray
        Shape ``(K,)`` grayscale values in ``[0, 100]``.
    """
    k = len(centroids)
    fixed: dict[int, float] = {}
    if bg_idx is not None:
        fixed[bg_idx] = 100.0
    if text_idx is not None:
        fixed[text_idx] = 0.0

    free_indices = [i for i in range(k) if i not in fixed]

    # Initialise free variables using L* (already in [0, 100]).
    # A tiny deterministic offset (proportional to position) is added so that
    # clusters with identical L* start at distinct points, allowing L-BFGS-B to
    # discover the correct ordering without hitting a zero-gradient plateau.
    x0 = np.array(
        [centroids[i][0] + pos * 0.1 for pos, i in enumerate(free_indices)],
        dtype=np.float64,
    )
    x0 = np.clip(x0, 1.0, 99.0)

    # Adaptive alpha so the largest Delta E fits within [0, 100]
    max_de = float(delta_e_matrix.max())
    alpha = (95.0 / max_de) if max_de > 0 else 1.0

    # Pre-compute weight matrix
    weight_matrix = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        for j in range(k):
            if i != j:
                weight_matrix[i, j] = (
                    frequencies[i] * frequencies[j] * (1.0 + delta_e_matrix[i, j])
                )

    # Build a full grayscale vector from fixed + free values
    def _build_g(x: np.ndarray) -> np.ndarray:
        g = np.zeros(k)
        for idx, val in fixed.items():
            g[idx] = val
        for pos, idx in enumerate(free_indices):
            g[idx] = x[pos]
        return g

    def stress(x: np.ndarray) -> float:
        g = _build_g(x)
        total = 0.0
        for i in range(k):
            for j in range(i + 1, k):
                target = alpha * delta_e_matrix[i, j]
                actual = abs(g[i] - g[j])
                total += weight_matrix[i, j] * (actual - target) ** 2
        return total

    def stress_grad(x: np.ndarray) -> np.ndarray:
        g = _build_g(x)
        grad = np.zeros(len(free_indices))
        for pos, idx in enumerate(free_indices):
            dg = 0.0
            for j in range(k):
                if j == idx:
                    continue
                target = alpha * delta_e_matrix[idx, j]
                diff = g[idx] - g[j]
                actual = abs(diff)
                sign = 1.0 if diff >= 0 else -1.0
                dg += 2.0 * weight_matrix[idx, j] * (actual - target) * sign
            grad[pos] = dg
        return grad

    if not free_indices:
        return _build_g(np.array([]))

    result = minimize(
        stress,
        x0,
        jac=stress_grad,
        method="L-BFGS-B",
        bounds=[(0.0, 100.0)] * len(free_indices),
        options={"maxiter": 1000, "ftol": 1e-10},
    )

    return _build_g(result.x)


# ---------------------------------------------------------------------------
# Phase C helpers
# ---------------------------------------------------------------------------


def remap_pixels(
    lab_image: np.ndarray,
    centroids: np.ndarray,
    grayscale_values: np.ndarray,
    kmeans: MiniBatchKMeans,
    blend_sigma: float = 3.0,
    chunk_size: int = 100_000,
) -> np.ndarray:
    """Map every pixel to an optimised grayscale value with Gaussian blending.

    For each pixel a soft assignment is computed across all cluster centroids
    (Gaussian kernel in CIELAB distance), so that pixels near cluster
    boundaries receive a smooth blend rather than a hard step — preserving the
    anti-aliased appearance of fine plot lines.

    Parameters
    ----------
    lab_image:
        Shape ``(H, W, 3)`` CIELAB image.
    centroids:
        Shape ``(K, 3)`` cluster centroids.
    grayscale_values:
        Shape ``(K,)`` optimised grayscale values in ``[0, 100]``.
    kmeans:
        Fitted clustering model (unused here but kept for interface symmetry).
    blend_sigma:
        Width of the Gaussian kernel in CIELAB units.  Larger values produce
        softer blending; smaller values approach a hard nearest-centroid
        assignment.
    chunk_size:
        Number of pixels processed per batch to limit peak memory usage.

    Returns
    -------
    np.ndarray
        Shape ``(H, W)`` grayscale image with values in ``[0, 100]``.
    """
    h, w, _ = lab_image.shape
    flat = lab_image.reshape(-1, 3).astype(np.float32)
    n = len(flat)

    centroids_f32 = centroids.astype(np.float32)
    gv_f32 = grayscale_values.astype(np.float32)

    out = np.empty(n, dtype=np.float32)
    inv_two_sigma_sq = 1.0 / (2.0 * blend_sigma * blend_sigma)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk = flat[start:end]                          # (B, 3)
        # Squared distances to every centroid:  (B, K)
        diff = chunk[:, np.newaxis, :] - centroids_f32[np.newaxis, :, :]
        sq_dist = (diff * diff).sum(axis=2)
        # Gaussian weights
        weights = np.exp(-sq_dist * inv_two_sigma_sq)   # (B, K)
        weights /= weights.sum(axis=1, keepdims=True).clip(min=1e-12)
        out[start:end] = weights @ gv_f32               # (B,)

    return out.reshape(h, w)


# ---------------------------------------------------------------------------
# High-level page and document converters
# ---------------------------------------------------------------------------


def convert_page_to_grayscale(
    page,
    dpi: int = 300,
    n_clusters: int = 10,
    monochrome_threshold: float = 5.0,
    blend_sigma: float = 3.0,
) -> np.ndarray:
    """Convert a single PyMuPDF page to an 8-bit grayscale numpy array.

    Parameters
    ----------
    page:
        A ``fitz.Page`` object.
    dpi:
        Rasterisation resolution.
    n_clusters:
        Number of K-Means colour clusters (K ∈ [8, 12] recommended).
    monochrome_threshold:
        Sum of a* and b* variance below which the page is treated as already
        monochrome, skipping the expensive optimisation.
    blend_sigma:
        Gaussian blending kernel width in CIELAB units.

    Returns
    -------
    np.ndarray
        Shape ``(H, W)`` uint8 grayscale image.
    """
    rgb = rasterize_page(page, dpi=dpi)
    lab = rgb_to_lab(rgb)

    if is_monochrome(lab, threshold=monochrome_threshold):
        # Fast path: use L* channel directly
        gray = (lab[:, :, 0] / 100.0 * 255.0).clip(0, 255).astype(np.uint8)
        return gray

    lab_pixels = subsample_pixels(lab)
    k = max(2, min(n_clusters, len(lab_pixels)))
    centroids, frequencies, kmeans = cluster_colors(lab_pixels, n_clusters=k)

    delta_e = compute_delta_e_matrix(centroids)
    bg_idx, text_idx = identify_fixed_clusters(centroids, frequencies)
    grayscale_values = optimize_grayscale_values(
        centroids, frequencies, delta_e, bg_idx, text_idx
    )

    gray_f = remap_pixels(lab, centroids, grayscale_values, kmeans, blend_sigma=blend_sigma)
    return (gray_f / 100.0 * 255.0).clip(0, 255).astype(np.uint8)


def convert_pdf(
    input_path: str,
    output_path: str,
    dpi: int = 300,
    n_clusters: int = 10,
    monochrome_threshold: float = 5.0,
    blend_sigma: float = 3.0,
    verbose: bool = False,
) -> None:
    """Convert a full-colour PDF to a perceptually optimised grayscale PDF.

    Parameters
    ----------
    input_path:
        Path to the source PDF.
    output_path:
        Path where the grayscale PDF will be written.
    dpi:
        Rasterisation resolution (higher = better quality, slower).
    n_clusters:
        Number of K-Means colour clusters (8–12 recommended).
    monochrome_threshold:
        Pages whose colour variance is below this are converted via a simple
        L* mapping rather than the full optimisation pipeline.
    blend_sigma:
        Gaussian blending width for anti-aliasing at cluster boundaries.
    verbose:
        If *True*, print progress information to stdout.
    """
    import fitz

    doc = fitz.open(input_path)
    out_doc = fitz.open()

    try:
        for page_num in range(len(doc)):
            if verbose:
                print(f"  Page {page_num + 1}/{len(doc)} …", flush=True)

            page = doc[page_num]
            gray = convert_page_to_grayscale(
                page,
                dpi=dpi,
                n_clusters=n_clusters,
                monochrome_threshold=monochrome_threshold,
                blend_sigma=blend_sigma,
            )

            # Encode grayscale array → PNG in memory
            pil_img = Image.fromarray(gray, mode="L")
            buf = io.BytesIO()
            pil_img.save(buf, format="PNG")
            buf.seek(0)
            img_bytes = buf.read()

            # Insert into output PDF at the correct physical size
            pt_w = gray.shape[1] * 72.0 / dpi
            pt_h = gray.shape[0] * 72.0 / dpi
            new_page = out_doc.new_page(width=pt_w, height=pt_h)
            new_page.insert_image(fitz.Rect(0, 0, pt_w, pt_h), stream=img_bytes)

        out_doc.save(output_path, garbage=4, deflate=True)
    finally:
        out_doc.close()
        doc.close()

    if verbose:
        print(f"Saved → {output_path}")
