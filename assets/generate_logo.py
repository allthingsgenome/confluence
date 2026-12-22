#!/usr/bin/env python3
"""
assets/generate_logo.py — Studio-grade 3D SDF-shaded brand assets for Confluence:
  - assets/logo.png       (1560x560 RGBA, light-mode GitHub wordmark lockup)
  - assets/logo-dark.png  (1560x560 RGBA, dark-mode GitHub wordmark lockup)
  - assets/icon.png       (1024x1024 RGBA, standalone square emblem)

Rendering engine:
  Vectorized analytic signed-distance + parametric (u, v) ribbon shading in NumPy with
  chamfered 3D prism/satin normals, studio 3-point Blinn-Phong lighting, polynomial smooth-min
  fluid confluence fusion (zero seams at the Y-merge), and alpha-masked Gaussian over/under
  ambient-occlusion contact shadows. Typography rendered via vector Nimbus Sans (Helvetica)
  glyph paths with supersampled Lanczos downsampling.
"""

from __future__ import annotations

import io
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
from PIL import Image


def _hex_to_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float32) / 255.0


def _sample_gradient(t: np.ndarray, hex_stops: list[str]) -> np.ndarray:
    """Evaluate a piecewise-linear RGB gradient at t in [0, 1]. Returns shape (..., 3)."""
    stops = np.stack([_hex_to_rgb(c) for c in hex_stops], axis=0)  # (K, 3)
    k = len(stops)
    t_clip = np.clip(t, 0.0, 1.0) * (k - 1)
    idx0 = np.floor(t_clip).astype(np.int32)
    idx1 = np.minimum(idx0 + 1, k - 1)
    frac = (t_clip - idx0)[..., None]
    return stops[idx0] * (1.0 - frac) + stops[idx1] * frac


def _cubic_bezier(p0, p1, p2, p3, n: int = 80, include_end: bool = True) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n, endpoint=include_end, dtype=np.float32)[:, None]
    u = 1.0 - t
    return (
        (u ** 3) * np.asarray(p0, dtype=np.float32)
        + 3.0 * (u ** 2) * t * np.asarray(p1, dtype=np.float32)
        + 3.0 * u * (t ** 2) * np.asarray(p2, dtype=np.float32)
        + (t ** 3) * np.asarray(p3, dtype=np.float32)
    )


def _resample_arclength(pts: np.ndarray, n_out: int) -> tuple[np.ndarray, np.ndarray]:
    """Uniformly resample a polyline by arc length; returns (pts, u in [0,1])."""
    seg = np.diff(pts, axis=0)
    ds = np.hypot(seg[:, 0], seg[:, 1])
    s = np.concatenate([[0.0], np.cumsum(ds)])
    total = float(s[-1])
    s_new = np.linspace(0.0, total, n_out, dtype=np.float32)
    x_new = np.interp(s_new, s, pts[:, 0]).astype(np.float32)
    y_new = np.interp(s_new, s, pts[:, 1]).astype(np.float32)
    u = (s_new / max(total, 1e-6)).astype(np.float32)
    return np.column_stack([x_new, y_new]), u


def _curve_field(
    gx: np.ndarray,
    gy: np.ndarray,
    pts: np.ndarray,
    half_widths: np.ndarray,
    margin: float = 0.06,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute exact per-pixel closest-point fields to a smooth variable-width ribbon polyline:
      - signed_sdf: dist - half_width (negative inside ribbon, 0 on boundary)
      - u_field:    arc-length parameter in [0, 1]
      - vx_field:   unit vector from centerline to pixel (x)
      - vy_field:   unit vector from centerline to pixel (y)
      - r_norm:     dist / half_width in [0, inf)
    Evaluated strictly inside the curve's bounding box for speed.
    """
    H, W = gx.shape
    sdf = np.full((H, W), 1e3, dtype=np.float32)
    u_out = np.zeros((H, W), dtype=np.float32)
    vx_out = np.zeros((H, W), dtype=np.float32)
    vy_out = np.zeros((H, W), dtype=np.float32)
    r_out = np.full((H, W), 1e3, dtype=np.float32)

    max_w = float(np.max(half_widths)) + margin
    xmin, xmax = float(np.min(pts[:, 0])) - max_w, float(np.max(pts[:, 0])) + max_w
    ymin, ymax = float(np.min(pts[:, 1])) - max_w, float(np.max(pts[:, 1])) + max_w

    xs = gx[0, :]
    ys = gy[:, 0]
    ix0 = max(0, int(np.searchsorted(xs, xmin)) - 1)
    ix1 = min(W, int(np.searchsorted(xs, xmax)) + 1)
    iy0 = max(0, int(np.searchsorted(ys, ymin)) - 1)
    iy1 = min(H, int(np.searchsorted(ys, ymax)) + 1)
    if ix1 <= ix0 or iy1 <= iy0:
        return sdf, u_out, vx_out, vy_out, r_out

    sub_x = gx[iy0:iy1, ix0:ix1]  # (h, w)
    sub_y = gy[iy0:iy1, ix0:ix1]
    h, w = sub_x.shape

    a = pts[:-1]  # (S, 2)
    b = pts[1:]   # (S, 2)
    ab = b - a    # (S, 2)
    ab_len2 = np.maximum(np.sum(ab * ab, axis=1), 1e-12)  # (S,)
    n_seg = len(a)
    u_nodes = np.linspace(0.0, 1.0, len(pts), dtype=np.float32)
    wa = half_widths[:-1]
    wb = half_widths[1:]

    best_sdf = np.full((h, w), 1e3, dtype=np.float32)
    best_u = np.zeros((h, w), dtype=np.float32)
    best_dx = np.zeros((h, w), dtype=np.float32)
    best_dy = np.zeros((h, w), dtype=np.float32)
    best_r = np.full((h, w), 1e3, dtype=np.float32)

    chunk = 24
    for s0 in range(0, n_seg, chunk):
        s1 = min(n_seg, s0 + chunk)
        ax_c = a[s0:s1, 0][:, None, None]
        ay_c = a[s0:s1, 1][:, None, None]
        abx_c = ab[s0:s1, 0][:, None, None]
        aby_c = ab[s0:s1, 1][:, None, None]
        len2_c = ab_len2[s0:s1][:, None, None]

        px = sub_x[None, :, :] - ax_c
        py = sub_y[None, :, :] - ay_c
        t = np.clip((px * abx_c + py * aby_c) / len2_c, 0.0, 1.0)

        dx = px - t * abx_c
        dy = py - t * aby_c
        dist = np.hypot(dx, dy)
        hw = wa[s0:s1][:, None, None] * (1.0 - t) + wb[s0:s1][:, None, None] * t
        seg_sdf = dist - hw

        idx = np.argmin(seg_sdf, axis=0)  # (h, w)
        yy, xx = np.ogrid[:h, :w]
        cand_sdf = seg_sdf[idx, yy, xx]
        better = cand_sdf < best_sdf
        if np.any(better):
            best_sdf[better] = cand_sdf[better]
            t_b = t[idx, yy, xx][better]
            s_idx = (s0 + idx)[better]
            best_u[better] = u_nodes[s_idx] * (1.0 - t_b) + u_nodes[s_idx + 1] * t_b
            dx_b = dx[idx, yy, xx][better]
            dy_b = dy[idx, yy, xx][better]
            dist_b = dist[idx, yy, xx][better]
            hw_b = hw[idx, yy, xx][better]
            inv_d = 1.0 / np.maximum(dist_b, 1e-6)
            best_dx[better] = dx_b * inv_d
            best_dy[better] = dy_b * inv_d
            best_r[better] = dist_b / np.maximum(hw_b, 1e-6)

    sdf[iy0:iy1, ix0:ix1] = best_sdf
    u_out[iy0:iy1, ix0:ix1] = best_u
    vx_out[iy0:iy1, ix0:ix1] = best_dx
    vy_out[iy0:iy1, ix0:ix1] = best_dy
    r_out[iy0:iy1, ix0:ix1] = best_r
    return sdf, u_out, vx_out, vy_out, r_out


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _shade_beveled_ribbon(
    sdf: np.ndarray,
    r_norm: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    base_rgb: np.ndarray,
    pixel_size: float,
    dark: bool = False,
    bevel_start: float = 0.56,
    spec_strength: float = 0.52,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Render a 3D sculptural chamfered-satin ribbon from its exact SDF and radial cross-section vector:
      - Smooth central dome (`r < bevel_start`) + crisp architectural bevel (`bevel_start <= r <= 1`)
      - Seamless 3D rounded dome caps (identical normal function works everywhere with zero seam!)
      - Studio 3-point lighting (key + glacial rim + subtle bounce) + dual-lobe specular + Fresnel
    Returns (rgb [H,W,3], alpha [H,W]).
    """
    aa = 1.35 * pixel_size
    alpha = 1.0 - _smoothstep(-aa, aa, sdf)

    # Smooth architectural chamfer cross-section slope m(r) in [0, 0.88]
    # Broad satin-matte central face (`r < bevel_start`) + crisp beveled architectural flanks (`r >= bevel_start`)
    r = np.clip(r_norm, 0.0, 1.0)
    bevel_t = _smoothstep(bevel_start - 0.08, bevel_start + 0.12, r)
    slope_center = 0.14 * r
    slope_bevel = 0.12 + 0.72 * np.clip((r - bevel_start * 0.75) / max(1e-4, 1.0 - bevel_start * 0.75), 0.0, 1.0)
    tilt = np.clip(slope_center * (1.0 - bevel_t) + slope_bevel * bevel_t, 0.0, 0.88)

    nx = vx * tilt
    ny = vy * tilt
    nz = np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 0.08))

    # Studio 3-point lighting vectors (soft editorial matte-satin key + cool rim)
    L1 = np.array([-0.40, 0.65, 0.64], dtype=np.float32)
    L1 /= np.linalg.norm(L1)
    L2 = np.array([0.62, 0.42, 0.66], dtype=np.float32)
    L2 /= np.linalg.norm(L2)
    L3 = np.array([0.08, -0.72, 0.69], dtype=np.float32)
    L3 /= np.linalg.norm(L3)
    V = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    ndotl1 = np.maximum(0.0, nx * L1[0] + ny * L1[1] + nz * L1[2])
    ndotl2 = np.maximum(0.0, nx * L2[0] + ny * L2[1] + nz * L2[2])
    ndotl3 = np.maximum(0.0, nx * L3[0] + ny * L3[1] + nz * L3[2])

    # Restrained satin specular (anodized ceramic/metal sheen, zero glossy plastic streak)
    H1 = L1 + V
    H1 /= np.linalg.norm(H1)
    H2 = L2 + V
    H2 /= np.linalg.norm(H2)
    ndoth1 = np.maximum(0.0, nx * H1[0] + ny * H1[1] + nz * H1[2])
    ndoth2 = np.maximum(0.0, nx * H2[0] + ny * H2[1] + nz * H2[2])

    spec_broad = (ndoth1 ** 12.0) * 0.13 + (ndoth2 ** 10.0) * 0.06
    spec_sharp = (ndoth1 ** 44.0) * (spec_strength * 0.34) + (ndoth2 ** 36.0) * (spec_strength * 0.16)

    # Subtle edge Fresnel rim glint & recessed bevel darkening on shadowed underside
    fresnel = ((1.0 - nz) ** 2.6) * (0.16 if dark else 0.09)
    ambient = 0.56 if dark else 0.52
    diffuse = ambient + 0.46 * ndotl1 + 0.12 * ndotl2 + 0.08 * ndotl3

    # Crisp architectural chamfer ridge accent (light catches the mitered lip cleanly)
    ridge = np.exp(-((r - bevel_start) / 0.085) ** 2) * np.maximum(0.0, ndotl1 - 0.38) * 0.16

    # Clean architectural bevel darkening along bottom-right shadow flank
    under_shadow = np.clip(-(nx * L1[0] + ny * L1[1]), 0.0, 1.0) * (r ** 1.6) * (0.24 if dark else 0.32)

    cool_spec_tint = np.array([0.90, 0.96, 1.00], dtype=np.float32)
    rim_tint = np.array([0.58, 0.88, 1.00], dtype=np.float32)

    rgb = (
        base_rgb * (diffuse - under_shadow)[..., None]
        + (spec_broad + spec_sharp + ridge)[..., None] * cool_spec_tint
        + fresnel[..., None] * rim_tint
    )
    rgb = np.clip(rgb, 0.0, 1.0)
    return rgb, alpha


def _composite_layer(
    canvas_rgb: np.ndarray,
    canvas_a: np.ndarray,
    layer_rgb: np.ndarray,
    layer_a: np.ndarray,
    cast_shadow: bool = True,
    shadow_strength: float = 0.46,
    shadow_sigma: float = 7.5,
    shadow_shift: tuple[int, int] = (5, 7),
) -> tuple[np.ndarray, np.ndarray]:
    """
    Alpha-composite a 3D ribbon onto the canvas with realistic AO contact shadows
    cast STRICTLY onto existing underlying ribbons (leaving transparent background clean!).
    """
    out_rgb = canvas_rgb.copy()
    out_a = canvas_a.copy()

    if cast_shadow:
        dx, dy = shadow_shift
        # Shift layer alpha in pixel space (+dx right, +dy down in image rows)
        shifted = np.zeros_like(layer_a)
        H, W = layer_a.shape
        y_src0 = max(0, -dy)
        y_src1 = min(H, H - dy)
        y_dst0 = max(0, dy)
        y_dst1 = min(H, H + dy)
        x_src0 = max(0, -dx)
        x_src1 = min(W, W - dx)
        x_dst0 = max(0, dx)
        x_dst1 = min(W, W + dx)
        shifted[y_dst0:y_dst1, x_dst0:x_dst1] = layer_a[y_src0:y_src1, x_src0:x_src1]

        blurred = gaussian_filter(shifted, sigma=shadow_sigma)
        # Apply shadow ONLY where underlying geometry already exists (canvas_a > 0)!
        ao = 1.0 - shadow_strength * blurred * out_a
        out_rgb = out_rgb * ao[..., None]

    # Standard premultiplied-safe Porter-Duff "over" compositing
    a_out = layer_a + out_a * (1.0 - layer_a)
    safe_a = np.maximum(a_out, 1e-6)
    rgb_out = (
        layer_rgb * layer_a[..., None]
        + out_rgb * (out_a * (1.0 - layer_a))[..., None]
    ) / safe_a[..., None]
    rgb_out = np.where(a_out[..., None] > 1e-5, rgb_out, 0.0)
    return rgb_out, a_out


def _smin_cubic(a: np.ndarray, b: np.ndarray, k: float) -> tuple[np.ndarray, np.ndarray]:
    """Polynomial smooth-minimum (Inigo Quilez) returning (smin_val, blend_weight_for_b in [0,1])."""
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    m = h * h * 0.5
    s = m * k * 0.5
    res = np.minimum(a, b) - s
    # Smooth blend factor: 0 when a << b, 1 when b << a, 0.5 when a == b
    w_b = np.where(a < b, m, 1.0 - m)
    return res, w_b


def render_emblem_rgba(size: int = 1280, dark: bool = False) -> Image.Image:
    """
    Render the standalone 3D-sculpted Confluence emblem at `size x size` RGBA with
    100% clean transparent background and razor-sharp studio beveled gradients.
    """
    # Coordinate space: [-1.26, 1.38] x [-1.30, 1.30]
    x_min, x_max = -1.24, 1.38
    y_min, y_max = -1.31, 1.31
    xs = np.linspace(x_min, x_max, size, dtype=np.float32)
    # Row 0 = top (+y_max), row H-1 = bottom (y_min) so image matches math coordinates!
    ys = np.linspace(y_max, y_min, size, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    pixel_size = (x_max - x_min) / float(size)

    canvas_rgb = np.zeros((size, size, 3), dtype=np.float32)
    canvas_a = np.zeros((size, size), dtype=np.float32)

    # =========================================================================
    # LAYER 1: Continuous Sculpted Hexagonal C-Crest (bottom-teal -> navy -> top-azure)
    # =========================================================================
    hex_raw = np.vstack([
        _cubic_bezier((0.86, -0.34), (0.86, -0.52), (0.78, -0.60), (0.20, -0.92), n=55, include_end=False),
        _cubic_bezier((0.20, -0.92), (0.05, -1.00), (-0.05, -1.00), (-0.20, -0.92), n=35, include_end=False),
        _cubic_bezier((-0.20, -0.92), (-0.78, -0.60), (-0.88, -0.52), (-0.88, -0.22), n=55, include_end=False),
        _cubic_bezier((-0.88, -0.22), (-0.88, -0.06), (-0.88, 0.06), (-0.88, 0.22), n=30, include_end=False),
        _cubic_bezier((-0.88, 0.22), (-0.88, 0.52), (-0.78, 0.60), (-0.20, 0.92), n=55, include_end=False),
        _cubic_bezier((-0.20, 0.92), (-0.05, 1.00), (0.05, 1.00), (0.20, 0.92), n=35, include_end=False),
        _cubic_bezier((0.20, 0.92), (0.78, 0.60), (0.86, 0.52), (0.86, 0.34), n=55, include_end=True),
    ])
    hex_pts, _ = _resample_arclength(hex_raw, 170)
    hex_hw = np.full(len(hex_pts), 0.102, dtype=np.float32)

    sdf_h, u_h, vx_h, vy_h, r_h = _curve_field(gx, gy, hex_pts, hex_hw)
    hex_stops = (
        ["#22C7A4", "#128779", "#0D4778", "#186DC0", "#3CA3F0", "#72C8FA"]
        if dark
        else ["#179E80", "#0C6362", "#062B52", "#0D4F8B", "#227BC8", "#4DA8EE"]
    )
    rgb_h_base = _sample_gradient(u_h, hex_stops)
    rgb_h, a_h = _shade_beveled_ribbon(
        sdf_h, r_h, vx_h, vy_h, rgb_h_base, pixel_size,
        dark=dark, bevel_start=0.60, spec_strength=0.45,
    )
    canvas_rgb, canvas_a = _composite_layer(
        canvas_rgb, canvas_a, rgb_h, a_h, cast_shadow=False,
    )

    # =========================================================================
    # LAYER 2: Woven Splice-Junction Arch (anchored organically under BOTH streams!)
    # =========================================================================
    arch_raw = np.vstack([
        _cubic_bezier((-0.50, -0.37), (-0.48, 0.34), (-0.22, 0.56), (0.04, 0.45), n=60, include_end=False),
        _cubic_bezier((0.04, 0.45), (0.27, 0.35), (0.34, 0.11), (0.50, 0.02), n=50, include_end=True),
    ])
    arch_pts, _ = _resample_arclength(arch_raw, 100)
    arch_hw = np.linspace(0.064, 0.060, len(arch_pts), dtype=np.float32)

    sdf_a, u_a, vx_a, vy_a, r_a = _curve_field(gx, gy, arch_pts, arch_hw)
    arch_stops = (
        ["#145C9E", "#2888D8", "#5BBDF9", "#94DCFF"]
        if dark
        else ["#0A3B6E", "#1969B5", "#3A94E2", "#74C4FA"]
    )
    rgb_a_base = _sample_gradient(u_a, arch_stops)
    rgb_a, a_a = _shade_beveled_ribbon(
        sdf_a, r_a, vx_a, vy_a, rgb_a_base, pixel_size,
        dark=dark, bevel_start=0.60, spec_strength=0.40,
    )
    canvas_rgb, canvas_a = _composite_layer(
        canvas_rgb, canvas_a, rgb_a, a_a,
        cast_shadow=True, shadow_strength=0.38,
        shadow_sigma=max(3.0, size * 0.008),
        shadow_shift=(int(size * 0.004), int(size * 0.006)),
    )

    # =========================================================================
    # LAYER 3: Fluid Smooth-Min Unified Confluence Y-Streams (ZERO SEAM!)
    #   Upper branch (RNA-seq: sapphire -> vivid azure) +
    #   Lower branch (Nascent: emerald -> arctic teal) ->
    #   Fused tangentially via polynomial smin into ONE seamless luminous cyan-azure outflow!
    # =========================================================================
    up_raw = np.vstack([
        _cubic_bezier((-0.57, 0.38), (-0.30, 0.50), (-0.12, 0.28), (0.10, 0.09), n=60, include_end=False),
        _cubic_bezier((0.10, 0.09), (0.25, -0.02), (0.40, 0.00), (1.14, 0.00), n=65, include_end=True),
    ])
    lo_raw = np.vstack([
        _cubic_bezier((-0.57, -0.38), (-0.30, -0.50), (-0.12, -0.28), (0.10, -0.09), n=60, include_end=False),
        _cubic_bezier((0.10, -0.09), (0.25, 0.02), (0.40, 0.00), (1.14, 0.00), n=65, include_end=True),
    ])
    up_pts, _ = _resample_arclength(up_raw, 120)
    lo_pts, _ = _resample_arclength(lo_raw, 120)

    # Slight sleek taper into the unified outflow beam
    hw_stream = np.linspace(0.098, 0.096, 120, dtype=np.float32)

    sdf_u, u_u, vx_u, vy_u, r_u = _curve_field(gx, gy, up_pts, hw_stream, margin=0.14)
    sdf_l, u_l, vx_l, vy_l, r_l = _curve_field(gx, gy, lo_pts, hw_stream, margin=0.14)

    # Smooth-min fusion of the two streams into ONE continuous C2 sculptural surface!
    k_blend = 0.085
    sdf_y, w_lo = _smin_cubic(sdf_u, sdf_l, k=k_blend)

    # Compute exact smooth surface gradient of sdf_y for artifact-free 3D normals everywhere,
    # including across the smooth Y-cleft and right rounded tip!
    # Note: image row 0 is +y, so d/dy = -np.gradient(..., axis=0)!
    grad_x = np.gradient(sdf_y, axis=1) / pixel_size
    grad_y = -np.gradient(sdf_y, axis=0) / pixel_size
    g_norm = np.hypot(grad_x, grad_y)
    # Near the centerline where g_norm -> 0, fall back smoothly to blended analytic vectors
    vx_y = np.where(g_norm > 0.15, grad_x / np.maximum(g_norm, 1e-6), vx_u * (1.0 - w_lo) + vx_l * w_lo)
    vy_y = np.where(g_norm > 0.15, grad_y / np.maximum(g_norm, 1e-6), vy_u * (1.0 - w_lo) + vy_l * w_lo)
    v_len = np.hypot(vx_y, vy_y)
    vx_y = np.where(v_len > 1e-5, vx_y / np.maximum(v_len, 1e-5), 0.0)
    vy_y = np.where(v_len > 1e-5, vy_y / np.maximum(v_len, 1e-5), 1.0)

    # Normalized cross-section distance r_y in [0, 1] derived directly from exact merged sdf_y!
    local_hw = 0.094
    r_y = np.clip(1.0 + sdf_y / local_hw, 0.0, 1.0)

    # Longitudinal + vertical smooth two-tone confluence color field!
    # Upper arm: deep navy -> oceanic sapphire -> bright azure -> icy glacier cyan
    # Lower arm: deep forest emerald -> vivid glacial teal -> bright aqua -> icy glacier cyan
    # In the merged outflow (x > 0.35), smoothly retain a subtle upper-azure / lower-aqua
    # chromatic harmony that converges toward luminous arctic cyan at the tip!
    up_stops = (
        ["#0D447C", "#1668B8", "#3296EC", "#58BEFA", "#86DEFF"]
        if dark
        else ["#072F5C", "#0F559A", "#227FD2", "#42A5F2", "#75CFFF"]
    )
    lo_stops = (
        ["#0D6A58", "#169B7E", "#23C2A6", "#3BD4CA", "#70E2FA"]
        if dark
        else ["#085042", "#107E68", "#18A689", "#28C2B8", "#5AD1F5"]
    )
    col_u = _sample_gradient(u_u, up_stops)
    col_l = _sample_gradient(u_l, lo_stops)

    # In the shared outflow region (x > 0.25), give a soft smooth top-to-bottom vertical gradient
    # so azure glides seamlessly into aqua without any sharp line!
    outflow_t = _smoothstep(0.20, 0.55, gx)
    vert_blend = _smoothstep(0.085, -0.085, gy)  # 0 at top of outflow -> 1 at bottom of outflow
    # Keep pure branch colors before merge, and soft harmonic vertical blend through outflow
    mix_w = w_lo * (1.0 - outflow_t) + vert_blend * outflow_t
    rgb_y_base = col_u * (1.0 - mix_w)[..., None] + col_l * mix_w[..., None]

    # Extra luminous confluence energy pulse right where the two streams fuse & exit
    tip_glow = _smoothstep(0.45, 1.15, gx) * (1.0 - r_y * 0.6) * 0.10
    rgb_y_base = np.clip(rgb_y_base + tip_glow[..., None] * np.array([0.5, 0.85, 1.0], dtype=np.float32), 0.0, 1.0)

    rgb_y, a_y = _shade_beveled_ribbon(
        sdf_y, r_y, vx_y, vy_y, rgb_y_base, pixel_size,
        dark=dark, bevel_start=0.60, spec_strength=0.46,
    )

    canvas_rgb, canvas_a = _composite_layer(
        canvas_rgb, canvas_a, rgb_y, a_y,
        cast_shadow=True, shadow_strength=0.52,
        shadow_sigma=max(3.5, size * 0.009),
        shadow_shift=(int(size * 0.005), int(size * 0.008)),
    )

    rgba_u8 = np.zeros((size, size, 4), dtype=np.uint8)
    rgba_u8[..., :3] = np.clip(np.round(canvas_rgb * 255.0), 0, 255).astype(np.uint8)
    rgba_u8[..., 3] = np.clip(np.round(canvas_a * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(rgba_u8, mode="RGBA")


def _build_wordmark_paths(
    text: str,
    x0: float,
    y0: float,
    size: float,
    font_prop: FontProperties,
    letter_spacing: float = -0.008,
) -> tuple[list[MPath], float]:
    cursor_x = x0
    paths: list[MPath] = []
    kern_pairs = {
        ("C", "o"): -0.024,
        ("o", "n"): -0.006,
        ("n", "f"): -0.008,
        ("f", "l"): -0.028,
        ("l", "u"): -0.006,
        ("u", "e"): -0.006,
        ("e", "n"): -0.006,
        ("n", "c"): -0.006,
        ("c", "e"): -0.010,
    }
    for idx, ch in enumerate(text):
        tp = TextPath((0, 0), ch, size=size, prop=font_prop)
        verts = tp.vertices.copy()
        codes = tp.codes
        if len(verts) > 0:
            xmin = float(np.min(verts[:, 0]))
            xmax = float(np.max(verts[:, 0]))
            verts[:, 0] += cursor_x - xmin
            verts[:, 1] += y0
            paths.append(MPath(verts, codes))
            adv = (xmax - xmin) + size * (0.065 + letter_spacing)
            if idx + 1 < len(text):
                adv += size * kern_pairs.get((ch, text[idx + 1]), 0.0)
            cursor_x += adv
        else:
            cursor_x += size * 0.28
    return paths, cursor_x


def _render_wordmark_text(dark: bool, height_px: int = 520) -> Image.Image:
    """Render supersampled razor-sharp Nimbus Sans 'Confluence' wordmark RGBA."""
    fig_w, fig_h = 15.0, 4.2
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=220)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_facecolor("none")
    ax.patch.set_alpha(0.0)
    ax.set_xlim(0.0, fig_w)
    ax.set_ylim(0.0, fig_h)
    ax.set_aspect("equal")
    ax.axis("off")

    fp = FontProperties(
        family=["Helvetica", "Helvetica Neue", "Nimbus Sans", "Arial", "Liberation Sans", "DejaVu Sans"],
        weight="bold",
    )
    text_size = 2.65
    all_paths, _ = _build_wordmark_paths("Confluence", x0=0.30, y0=0.95, size=text_size, font_prop=fp)
    c_paths = all_paths[:1]
    rest_paths = all_paths[1:]

    def fill_grad(paths: list[MPath], colors: list[str], angle_deg: float) -> None:
        all_v = np.vstack([p.vertices for p in paths])
        x0, x1 = float(np.min(all_v[:, 0])) - 0.03, float(np.max(all_v[:, 0])) + 0.03
        y0, y1 = float(np.min(all_v[:, 1])) - 0.03, float(np.max(all_v[:, 1])) + 0.03
        comb_v = np.vstack([p.vertices for p in paths])
        comb_c = np.concatenate([p.codes for p in paths])
        clip_patch = PathPatch(MPath(comb_v, comb_c), facecolor="none", edgecolor="none", zorder=5)
        ax.add_patch(clip_patch)

        gx = np.linspace(0.0, 1.0, 480)[None, :]
        gy = np.linspace(0.0, 1.0, 180)[:, None]
        rad = np.deg2rad(angle_deg)
        proj = gx * np.cos(rad) + gy * np.sin(rad)
        proj = (proj - proj.min()) / max(1e-9, proj.max() - proj.min())
        rgba = LinearSegmentedColormap.from_list("tgrad", colors)(proj)
        im = ax.imshow(rgba, extent=[x0, x1, y0, y1], origin="lower", aspect="auto", interpolation="bilinear", zorder=5)
        im.set_clip_path(clip_patch)

    if dark:
        fill_grad(c_paths, ["#24D8B8", "#35A4EE", "#82D5FF"], angle_deg=48.0)
        fill_grad(rest_paths, ["#DDEBF8", "#F1F7FD", "#FFFFFF"], angle_deg=78.0)
    else:
        fill_grad(c_paths, ["#149A7E", "#0E5A9E", "#3394E8"], angle_deg=48.0)
        fill_grad(rest_paths, ["#081A2E", "#102A46", "#1C4064"], angle_deg=78.0)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, transparent=True, facecolor="none", edgecolor="none")
    plt.close(fig)
    buf.seek(0)

    im = Image.open(buf).convert("RGBA")
    bbox = im.getbbox()
    if bbox:
        im = im.crop(bbox)
    scale = height_px / float(im.height)
    return im.resize((int(round(im.width * scale)), height_px), Image.Resampling.LANCZOS)


def render_wordmark(out_path: Path, dark: bool) -> None:
    """Compose 1560x560 transparent RGBA horizontal lockup (3D emblem + wordmark)."""
    emblem_hi = render_emblem_rgba(size=1280, dark=dark)
    eb = emblem_hi.getbbox()
    if eb:
        emblem_hi = emblem_hi.crop(eb)

    # Target emblem height ~478 px, wordmark cap-height ~264 px (optically balanced!)
    emblem_h = 476
    emblem_w = int(round(emblem_hi.width * (emblem_h / emblem_hi.height)))
    emblem = emblem_hi.resize((emblem_w, emblem_h), Image.Resampling.LANCZOS)

    wordmark = _render_wordmark_text(dark=dark, height_px=212)

    gap = 46
    total_w = emblem.width + gap + wordmark.width
    target_w, target_h = 1560, 560

    # Fit cleanly inside target canvas with generous balanced margins
    pad_x = 34
    if total_w > target_w - 2 * pad_x:
        s = (target_w - 2 * pad_x) / float(total_w)
        emblem = emblem.resize((int(round(emblem.width * s)), int(round(emblem.height * s))), Image.Resampling.LANCZOS)
        wordmark = wordmark.resize((int(round(wordmark.width * s)), int(round(wordmark.height * s))), Image.Resampling.LANCZOS)
        gap = int(round(gap * s))
        total_w = emblem.width + gap + wordmark.width

    canvas = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
    x_start = (target_w - total_w) // 2
    y_emblem = (target_h - emblem.height) // 2
    # Optically align wordmark midline with emblem horizontal outflow stream!
    y_word = (target_h - wordmark.height) // 2 + 6

    canvas.alpha_composite(emblem, (x_start, y_emblem))
    canvas.alpha_composite(wordmark, (x_start + emblem.width + gap, y_word))
    canvas.save(out_path, optimize=True)
    print(f"[generate_logo] Wrote {out_path} ({canvas.size[0]}x{canvas.size[1]} RGBA)")


def render_icon(out_path: Path) -> None:
    """Render 1024x1024 transparent RGBA standalone 3D-sculpted Confluence emblem."""
    emblem_hi = render_emblem_rgba(size=1440, dark=False)
    eb = emblem_hi.getbbox()
    if eb:
        emblem_hi = emblem_hi.crop(eb)

    target = 1024
    pad = 54
    avail = target - 2 * pad
    scale = min(avail / emblem_hi.width, avail / emblem_hi.height)
    nw, nh = int(round(emblem_hi.width * scale)), int(round(emblem_hi.height * scale))
    resized = emblem_hi.resize((nw, nh), Image.Resampling.LANCZOS)

    canvas = Image.new("RGBA", (target, target), (0, 0, 0, 0))
    canvas.alpha_composite(resized, ((target - nw) // 2, (target - nh) // 2))
    canvas.save(out_path, optimize=True)
    print(f"[generate_logo] Wrote {out_path} ({canvas.size[0]}x{canvas.size[1]} RGBA)")


def main() -> int:
    out_dir = Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)
    render_wordmark(out_dir / "logo.png", dark=False)
    render_wordmark(out_dir / "logo-dark.png", dark=True)
    render_icon(out_dir / "icon.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
