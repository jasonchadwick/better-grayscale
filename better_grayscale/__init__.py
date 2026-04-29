"""better_grayscale – Perceptual Distance Aware PDF Grayscale Converter."""

from better_grayscale.converter import (
    cluster_colors,
    compute_delta_e_matrix,
    convert_page_to_grayscale,
    convert_pdf,
    identify_fixed_clusters,
    is_monochrome,
    optimize_grayscale_values,
    remap_pixels,
    rgb_to_lab,
    rasterize_page,
    subsample_pixels,
)

__all__ = [
    "cluster_colors",
    "compute_delta_e_matrix",
    "convert_page_to_grayscale",
    "convert_pdf",
    "identify_fixed_clusters",
    "is_monochrome",
    "optimize_grayscale_values",
    "remap_pixels",
    "rgb_to_lab",
    "rasterize_page",
    "subsample_pixels",
]
