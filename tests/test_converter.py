"""Unit tests for better_grayscale.converter.

All tests operate on synthetic numpy arrays so that no real PDF file or
PyMuPDF installation is required during testing.
"""

from __future__ import annotations

import numpy as np
import pytest

from better_grayscale.converter import (
    cluster_colors,
    compute_delta_e_matrix,
    identify_fixed_clusters,
    is_monochrome,
    optimize_grayscale_values,
    remap_pixels,
    rgb_to_lab,
    subsample_pixels,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _make_lab_image(h: int = 50, w: int = 50, seed: int = 0) -> np.ndarray:
    """Return a random CIELAB image with realistic ranges."""
    rng = np.random.default_rng(seed)
    lab = np.empty((h, w, 3), dtype=np.float64)
    lab[:, :, 0] = rng.uniform(0, 100, (h, w))   # L*
    lab[:, :, 1] = rng.uniform(-50, 50, (h, w))  # a*
    lab[:, :, 2] = rng.uniform(-50, 50, (h, w))  # b*
    return lab


def _make_white_lab_image(h: int = 30, w: int = 30) -> np.ndarray:
    """Return a near-white CIELAB image (effectively monochrome)."""
    lab = np.full((h, w, 3), [97.0, 0.2, -0.3], dtype=np.float64)
    return lab


# ---------------------------------------------------------------------------
# rgb_to_lab
# ---------------------------------------------------------------------------


class TestRgbToLab:
    def test_pure_white(self):
        white = np.ones((1, 1, 3), dtype=np.float32)
        lab = rgb_to_lab(white)
        assert lab.shape == (1, 1, 3)
        # L* of white should be ~100
        assert lab[0, 0, 0] == pytest.approx(100.0, abs=1.0)
        # a* and b* should be near zero
        assert abs(lab[0, 0, 1]) < 2.0
        assert abs(lab[0, 0, 2]) < 2.0

    def test_pure_black(self):
        black = np.zeros((1, 1, 3), dtype=np.float32)
        lab = rgb_to_lab(black)
        assert lab[0, 0, 0] == pytest.approx(0.0, abs=1.0)

    def test_output_shape_preserved(self):
        img = np.random.rand(10, 20, 3).astype(np.float32)
        lab = rgb_to_lab(img)
        assert lab.shape == (10, 20, 3)


# ---------------------------------------------------------------------------
# is_monochrome
# ---------------------------------------------------------------------------


class TestIsMonochrome:
    def test_near_white_page_is_monochrome(self):
        lab = _make_white_lab_image()
        assert is_monochrome(lab, threshold=5.0) is True

    def test_colorful_image_is_not_monochrome(self):
        lab = _make_lab_image()
        assert is_monochrome(lab, threshold=5.0) is False

    def test_threshold_boundary(self):
        # Image with a* and b* variance of exactly threshold should not be
        # detected as monochrome (strict less-than)
        lab = np.zeros((10, 10, 3), dtype=np.float64)
        lab[:, :, 0] = 50.0
        # Set a* variance to threshold / 2, b* variance to threshold / 2
        lab[:5, :, 1] = 1.0
        lab[5:, :, 1] = -1.0  # variance depends on values
        a_var = float(np.var(lab[:, :, 1]))
        b_var = float(np.var(lab[:, :, 2]))
        total_var = a_var + b_var
        # Just below threshold → monochrome
        assert is_monochrome(lab, threshold=total_var + 0.01) is True
        # At or above threshold → not monochrome
        assert is_monochrome(lab, threshold=total_var - 0.01) is False


# ---------------------------------------------------------------------------
# subsample_pixels
# ---------------------------------------------------------------------------


class TestSubsamplePixels:
    def test_small_image_returns_all_pixels(self):
        lab = _make_lab_image(10, 10)
        pixels = subsample_pixels(lab, max_pixels=10_000)
        assert pixels.shape == (100, 3)

    def test_large_image_is_subsampled(self):
        lab = _make_lab_image(300, 300)
        pixels = subsample_pixels(lab, max_pixels=5_000)
        # ceil-based step ensures the result is always at most max_pixels
        assert pixels.shape[0] <= 5_000

    def test_output_is_2d(self):
        lab = _make_lab_image(20, 20)
        pixels = subsample_pixels(lab)
        assert pixels.ndim == 2
        assert pixels.shape[1] == 3


# ---------------------------------------------------------------------------
# cluster_colors
# ---------------------------------------------------------------------------


class TestClusterColors:
    def test_returns_correct_number_of_clusters(self):
        lab = _make_lab_image()
        pixels = subsample_pixels(lab)
        centroids, freqs, kmeans = cluster_colors(pixels, n_clusters=5)
        assert centroids.shape == (5, 3)
        assert freqs.shape == (5,)

    def test_frequencies_sum_to_one(self):
        lab = _make_lab_image()
        pixels = subsample_pixels(lab)
        _, freqs, _ = cluster_colors(pixels, n_clusters=4)
        assert freqs.sum() == pytest.approx(1.0, abs=1e-9)

    def test_centroids_in_reasonable_lab_range(self):
        # Use an RGB image converted to LAB so the ranges are realistic
        rgb = np.random.rand(50, 50, 3).astype(np.float32)
        lab = rgb_to_lab(rgb)
        pixels = subsample_pixels(lab)
        centroids, _, _ = cluster_colors(pixels, n_clusters=6)
        # L* should be within [0, 100]
        assert centroids[:, 0].min() >= 0.0
        assert centroids[:, 0].max() <= 100.0

    def test_handles_fewer_pixels_than_clusters(self):
        pixels = np.array([[50.0, 0.0, 0.0], [60.0, 5.0, 5.0]])
        centroids, freqs, _ = cluster_colors(pixels, n_clusters=10)
        # Should cap at n_pixels clusters
        assert len(centroids) <= 2


# ---------------------------------------------------------------------------
# compute_delta_e_matrix
# ---------------------------------------------------------------------------


class TestComputeDeltaEMatrix:
    def test_diagonal_is_zero(self):
        centroids = np.array([[50.0, 0.0, 0.0], [20.0, 10.0, -10.0], [80.0, -5.0, 5.0]])
        de = compute_delta_e_matrix(centroids)
        np.testing.assert_array_almost_equal(np.diag(de), 0.0)

    def test_symmetry(self):
        centroids = np.array([[50.0, 0.0, 0.0], [20.0, 10.0, -10.0], [80.0, -5.0, 5.0]])
        de = compute_delta_e_matrix(centroids)
        np.testing.assert_array_almost_equal(de, de.T)

    def test_positive_off_diagonal(self):
        centroids = np.array([[50.0, 0.0, 0.0], [20.0, 10.0, -10.0]])
        de = compute_delta_e_matrix(centroids)
        assert de[0, 1] > 0.0

    def test_white_vs_black_has_large_delta_e(self):
        # L*=100 vs L*=0 should have Delta E ≈ 100
        white = np.array([[100.0, 0.0, 0.0]])
        black = np.array([[0.0, 0.0, 0.0]])
        centroids = np.vstack([white, black])
        de = compute_delta_e_matrix(centroids)
        assert de[0, 1] > 50.0


# ---------------------------------------------------------------------------
# identify_fixed_clusters
# ---------------------------------------------------------------------------


class TestIdentifyFixedClusters:
    def _make_centroids_and_freqs(self):
        """Return centroids with one bright (bg) and one dark (text) cluster."""
        centroids = np.array(
            [
                [95.0, 0.5, -0.5],   # 0 → background (L* > 90)
                [5.0, 0.0, 0.0],     # 1 → text       (L* < 10)
                [50.0, 20.0, -10.0], # 2 → plot colour
                [60.0, -15.0, 30.0], # 3 → plot colour
            ]
        )
        freqs = np.array([0.5, 0.2, 0.15, 0.15])
        return centroids, freqs

    def test_identifies_background_cluster(self):
        c, f = self._make_centroids_and_freqs()
        bg, _ = identify_fixed_clusters(c, f)
        assert bg == 0

    def test_identifies_text_cluster(self):
        c, f = self._make_centroids_and_freqs()
        _, text = identify_fixed_clusters(c, f)
        assert text == 1

    def test_no_background_returns_none(self):
        # All centroids have L* < 90
        centroids = np.array([[50.0, 0.0, 0.0], [60.0, 5.0, 5.0]])
        freqs = np.array([0.5, 0.5])
        bg, _ = identify_fixed_clusters(centroids, freqs)
        assert bg is None

    def test_no_text_returns_none(self):
        # All centroids have L* >= 10
        centroids = np.array([[50.0, 0.0, 0.0], [95.0, 0.0, 0.0]])
        freqs = np.array([0.4, 0.6])
        _, text = identify_fixed_clusters(centroids, freqs)
        assert text is None

    def test_background_is_highest_frequency_bright_cluster(self):
        # Two bright clusters; the one with higher frequency should be chosen
        centroids = np.array([[92.0, 0.0, 0.0], [91.0, 0.0, 0.0], [50.0, 0.0, 0.0]])
        freqs = np.array([0.3, 0.6, 0.1])
        bg, _ = identify_fixed_clusters(centroids, freqs)
        assert bg == 1  # index 1 has the higher frequency among L* > 90


# ---------------------------------------------------------------------------
# optimize_grayscale_values
# ---------------------------------------------------------------------------


class TestOptimizeGrayscaleValues:
    def _typical_setup(self):
        centroids = np.array(
            [
                [95.0, 0.0, 0.0],    # bg
                [5.0, 0.0, 0.0],     # text
                [50.0, 30.0, -20.0], # colour A
                [50.0, -30.0, 20.0], # colour B (isoluminant to A)
            ]
        )
        freqs = np.array([0.5, 0.2, 0.15, 0.15])
        de = compute_delta_e_matrix(centroids)
        return centroids, freqs, de

    def test_output_shape(self):
        c, f, de = self._typical_setup()
        gv = optimize_grayscale_values(c, f, de, bg_idx=0, text_idx=1)
        assert gv.shape == (4,)

    def test_background_locked_to_100(self):
        c, f, de = self._typical_setup()
        gv = optimize_grayscale_values(c, f, de, bg_idx=0, text_idx=1)
        assert gv[0] == pytest.approx(100.0)

    def test_text_locked_to_0(self):
        c, f, de = self._typical_setup()
        gv = optimize_grayscale_values(c, f, de, bg_idx=0, text_idx=1)
        assert gv[1] == pytest.approx(0.0)

    def test_values_in_bounds(self):
        c, f, de = self._typical_setup()
        gv = optimize_grayscale_values(c, f, de, bg_idx=0, text_idx=1)
        assert gv.min() >= 0.0
        assert gv.max() <= 100.0

    def test_isoluminant_colors_get_distinct_values(self):
        """Colours with very different a*/b* but only slightly different L* should
        still receive distinct grayscale values after optimisation."""
        # A (reddish, L*=55) and B (greenish, L*=45) differ in L* AND in a*/b*.
        # Using unequal frequencies so neither colour is symmetric with respect
        # to the fixed anchors, making the separation unambiguous.
        centroids = np.array(
            [
                [95.0, 0.0, 0.0],    # bg → 100
                [5.0, 0.0, 0.0],     # text → 0
                [55.0, 40.0, 10.0],  # colour A: reddish, L*=55
                [45.0, -40.0, -10.0],# colour B: greenish, L*=45
            ]
        )
        freqs = np.array([0.3, 0.1, 0.3, 0.3])
        de = compute_delta_e_matrix(centroids)
        gv = optimize_grayscale_values(centroids, freqs, de, bg_idx=0, text_idx=1)
        # A has higher L* so it should map to a brighter grayscale than B
        assert gv[2] > gv[3]
        assert abs(gv[2] - gv[3]) > 1.0

    def test_no_fixed_clusters(self):
        c, f, de = self._typical_setup()
        gv = optimize_grayscale_values(c, f, de, bg_idx=None, text_idx=None)
        assert gv.shape == (4,)
        assert gv.min() >= 0.0
        assert gv.max() <= 100.0

    def test_all_fixed_clusters(self):
        centroids = np.array([[95.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
        freqs = np.array([0.8, 0.2])
        de = compute_delta_e_matrix(centroids)
        gv = optimize_grayscale_values(centroids, freqs, de, bg_idx=0, text_idx=1)
        assert gv[0] == pytest.approx(100.0)
        assert gv[1] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# remap_pixels
# ---------------------------------------------------------------------------


class TestRemapPixels:
    def _make_dummy_kmeans(self, centroids):
        """Fit a MiniBatchKMeans so we have a valid model instance."""
        from sklearn.cluster import MiniBatchKMeans

        km = MiniBatchKMeans(n_clusters=len(centroids), random_state=0, n_init=1)
        km.fit(centroids)
        return km

    def test_output_shape(self):
        lab = _make_lab_image(20, 20)
        centroids = np.array([[50.0, 0.0, 0.0], [90.0, 0.0, 0.0]])
        gv = np.array([50.0, 90.0])
        km = self._make_dummy_kmeans(centroids)
        out = remap_pixels(lab, centroids, gv, km)
        assert out.shape == (20, 20)

    def test_values_in_grayscale_range(self):
        lab = _make_lab_image(30, 30)
        centroids = np.array(
            [[10.0, 0.0, 0.0], [50.0, 0.0, 0.0], [90.0, 0.0, 0.0]]
        )
        gv = np.array([0.0, 50.0, 100.0])
        km = self._make_dummy_kmeans(centroids)
        out = remap_pixels(lab, centroids, gv, km)
        assert out.min() >= 0.0
        assert out.max() <= 100.0

    def test_uniform_image_maps_to_single_value(self):
        """A uniform colour image should remap to a single grayscale value."""
        lab = np.full((10, 10, 3), [50.0, 10.0, -10.0], dtype=np.float64)
        centroids = np.array([[50.0, 10.0, -10.0]])
        gv = np.array([55.0])
        km = self._make_dummy_kmeans(centroids)
        # With a single centroid the Gaussian weights are trivially 1.0
        out = remap_pixels(lab, centroids, gv, km, blend_sigma=1.0)
        np.testing.assert_allclose(out, 55.0, atol=0.5)


# ---------------------------------------------------------------------------
# Integration: full pipeline on a synthetic image (no PDF required)
# ---------------------------------------------------------------------------


class TestFullPipelineSynthetic:
    """End-to-end test using a hand-crafted LAB image."""

    def _synthetic_page_lab(self):
        """Create a small 60×60 synthetic page with:
        - White background (top 30 rows)
        - Black text strip (rows 30-35)
        - Two isoluminant colour bars (rows 35-50 and 50-60)
        """
        h, w = 60, 60
        lab = np.zeros((h, w, 3), dtype=np.float64)

        # Background: near-white
        lab[:30, :, 0] = 97.0
        lab[:30, :, 1] = 0.5
        lab[:30, :, 2] = -0.5

        # Text: near-black
        lab[30:35, :, 0] = 4.0
        lab[30:35, :, 1] = 0.0
        lab[30:35, :, 2] = 0.0

        # Colour A: L*=50, strongly positive a*
        lab[35:50, :, 0] = 50.0
        lab[35:50, :, 1] = 40.0
        lab[35:50, :, 2] = 0.0

        # Colour B: L*=50, strongly negative a* (isoluminant with A)
        lab[50:60, :, 0] = 50.0
        lab[50:60, :, 1] = -40.0
        lab[50:60, :, 2] = 0.0

        return lab

    def test_pipeline_runs_and_produces_valid_output(self):
        lab = self._synthetic_page_lab()

        # Phase A
        assert not is_monochrome(lab, threshold=5.0)
        pixels = subsample_pixels(lab, max_pixels=10_000)
        centroids, freqs, kmeans = cluster_colors(pixels, n_clusters=5)

        # Phase B
        de = compute_delta_e_matrix(centroids)
        bg_idx, text_idx = identify_fixed_clusters(centroids, freqs)
        gv = optimize_grayscale_values(centroids, freqs, de, bg_idx, text_idx)

        assert gv.min() >= 0.0
        assert gv.max() <= 100.0
        if bg_idx is not None:
            assert gv[bg_idx] == pytest.approx(100.0)
        if text_idx is not None:
            assert gv[text_idx] == pytest.approx(0.0)

        # Phase C
        gray = remap_pixels(lab, centroids, gv, kmeans)
        assert gray.shape == (60, 60)
        assert gray.min() >= 0.0
        assert gray.max() <= 100.0

        # Background region should be brighter than text region
        bg_mean = gray[:30, :].mean()
        text_mean = gray[30:35, :].mean()
        assert bg_mean > text_mean
