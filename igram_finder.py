#!/usr/bin/env python3
"""
igram_finder.py

Automatically detects the circular mirror aperture in Bath interferogram
JPEG images and writes DFTFringe .oln files.

Detection pipeline:
  1. Outer envelope  — brightness threshold + largest contour.  Used to
     bound the search region and exclude bright artefacts outside the mirror.
  2. Variance mask   — local variance (fringes have high spatial-frequency
     content) + Otsu threshold + morphological closing.  Gives a binary mask
     roughly covering the mirror's fringe region.
  3. RANSAC circle fit — robust to the asymmetric fringe coverage that can
     bias a plain least-squares fit when some of the mirror's arc is dimmer.
     Gives a good center but radius typically ~10 px too large.
  4. Radial gradient refinement — for each of 720 angles, walks a short
     radial segment and finds the sharpest brightness drop (the mirror edge).
     A second RANSAC fit to those per-angle edge points converges to the
     circle that "splits the edge pixels" as DFTFringe expects.
  5. Sub-pixel refinement — at full resolution, rays crossing the edge are
     averaged over short arcs (cancelling the fringes) and a box-step
     brightness drop is located to sub-pixel precision; a robust circle (or,
     with --ellipse, axis-aligned ellipse) fit gives the final outline.
  6. Central hole (optional, --center-hole) — finds the fringe-free disc of a
     perforated mirror from the drop in fringe modulation and writes it as the
     .oln inside outline.
  7. Bright-spot detection — finds compact bright glows inside the mirror that
     come from internal reflections in the optical system.  These are written
     as polygon "regions" in the .oln so DFTFringe ignores those pixels.

Typical accuracy on test data: Δcenter ≤ 5 px, Δradius ≤ 5 px in
full-resolution (6000 × 4000) images.  Processing time: ~0.4 s/image.

Usage:
    python igram_finder.py <directory> [options]

Options:
    --force        Overwrite existing .oln files (default: skip)
    --dry-run      Detect and report without writing any files
    --compare      Compare detection against existing .oln files (testing)
    --threshold N  Brightness threshold for outer-envelope detection (default: 20)
    --scale N      Downsample factor — 4 means work at 1/4 resolution (default: 4)
    --jump-warn N  Warn if circle center moves > N px between frames (default: 50)
    --re-look      Second pass: use session consensus to re-anchor outlier detections
    --no-spots     Disable bright internal-reflection spot detection (on by default)
    --spot-threshold F  Brightness excess over local background to flag a spot (default: 0.35)
    --center-hole  Mirror has a central hole: detect it and write it as the inside outline
    --ellipse      Fit an axis-aligned ellipse instead of a circle
"""

import argparse
import json
import sys
from pathlib import Path
from typing import NamedTuple, Optional

import cv2
import numpy as np
from scipy.ndimage import uniform_filter


# ---------------------------------------------------------------------------
# Tuneable constants
# ---------------------------------------------------------------------------

# Fringe visibility score below which an image is flagged as "low-fringe"
# (near-zero tilt).  These images are not suitable for DFTFringe processing.
LOW_FRINGE_SCORE: float = 0.10

# Re-look second pass: re-anchor an outlier only when its centre differs
# from session consensus by at least _RELOOK_MIN_PX (otherwise it's already
# close) and at most _RELOOK_MAX_PX (otherwise the mirror may have moved).
_RELOOK_MIN_PX: float = 20.0
_RELOOK_MAX_PX: float = 80.0

# Bright-spot (internal-reflection) detection.  A spot is flagged where the
# fringe-suppressed brightness rises above the smooth local background by at
# least SPOT_THRESHOLD (a fraction of that background).  Ground-truth bright
# spots sit 45-76 % over background; subtle harmless ones 13-22 %, so a default
# of 0.35 catches the damaging spots while ignoring the subtle ones.
SPOT_THRESHOLD: float = 0.35

# Near a spot found in the previous frame, the threshold is relaxed by this
# factor (hysteresis) so a spot that dims slightly between frames is still
# caught.  The same physical reflection persists across a session.
_SPOT_PREV_RELAX: float = 0.6

# Minimum blob area (in detection-scale pixels) to accept as a spot, rejecting
# isolated noise.  A real spot is ~12-16 px across at scale 4.
_SPOT_MIN_AREA: int = 30

# Maximum spot radius as a fraction of the mirror radius.  Internal reflections
# are compact (~7 % of the mirror radius in the ground truth); blobs larger than
# this are the broad brightness undulations of a low-tilt image, not a spot.
# Scale-invariant because it is relative to the (also-scaled) mirror radius.
_SPOT_MAX_RADIUS_FRAC: float = 0.12

# A genuine reflection produces one or two spots.  If a single frame yields more
# than this many candidates it is a low-tilt fringe-undulation storm, not a set
# of real reflections, so all of its candidates are rejected.
_SPOT_MAX_COUNT: int = 3

# Outer-ring latch arbitration: the first-pass circle replaces the inner-mask
# retry only when its edge-modulation contrast is at least this many times
# better.  Measured: wrong first-pass circles score <= 0.98x the retry; a
# correct one (mirror filling the envelope) scored 1.20x.
_LATCH_KEEP_FIRST_RATIO: float = 1.10

# Stage 5 (sub-pixel refinement) safety limit.  The full-resolution edge fit
# may move the Stage 4 circle by at most this fraction of the radius; a bigger
# move means it locked onto some other edge, so the Stage 4 result is kept.
_SUBPIX_MAX_SHIFT_FRAC: float = 0.02

# Central-hole detection.  The hole is a fringe-free disc concentric with the
# mirror.  Its fringe modulation must be below _HOLE_MAX_MOD_RATIO times that
# of the outer annulus (measured holes: <= 0.21; un-holed mirrors: >= 0.83),
# and its radius must lie between these fractions of the mirror radius.
_HOLE_MAX_MOD_RATIO: float = 0.5
_HOLE_MIN_FRAC: float = 0.06
_HOLE_MAX_FRAC: float = 0.65


class Detection(NamedTuple):
    """
    Result of detect_mirror, in full-resolution pixels.

    radius / radius_y are the horizontal / vertical semi-axes of the mirror
    outline (equal unless an ellipse fit was requested).  hole is the central
    hole as (cx, cy, radius), or None.
    """
    cx: float
    cy: float
    radius: float
    fringe_score: float
    regions: list
    radius_y: float
    hole: Optional[tuple[float, float, float]] = None


# ---------------------------------------------------------------------------
# Circle fitting helpers
# ---------------------------------------------------------------------------

def fit_circle_lsq(points: np.ndarray) -> tuple[float, float, float]:
    """
    Algebraic least-squares circle fit (Kasa method).
    Fast and accurate when edge coverage is good.
    Returns (cx, cy, radius).
    """
    x = points[:, 0].astype(np.float64)
    y = points[:, 1].astype(np.float64)
    A = np.column_stack([2 * x, 2 * y, np.ones(len(x))])
    b = x ** 2 + y ** 2
    result, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, c = result
    radius = np.sqrt(max(0.0, c + cx ** 2 + cy ** 2))
    return float(cx), float(cy), float(radius)


def ransac_circle(
    points: np.ndarray,
    residual_threshold: float = 5.0,
    max_trials: int = 1000,
    rng_seed: int = 42,
) -> Optional[tuple[float, float, float]]:
    """
    RANSAC circle fit — robust to partial arc coverage and outliers.

    Repeatedly picks 3 random points, fits a circle, counts inliers
    (points within `residual_threshold` of the circle), keeps the best
    consensus set, then refits using all inliers.

    Returns (cx, cy, radius) or None if no good fit is found.
    """
    n = len(points)
    if n < 10:
        return None

    best_inlier_count = 0
    best_inliers: np.ndarray = np.empty(0, dtype=int)
    rng = np.random.default_rng(rng_seed)

    for _ in range(max_trials):
        idx = rng.choice(n, 3, replace=False)
        try:
            cx, cy, r = fit_circle_lsq(points[idx])
        except np.linalg.LinAlgError:
            continue
        if r < 5 or r > 1000:
            continue
        dists = np.abs(np.hypot(points[:, 0] - cx, points[:, 1] - cy) - r)
        inliers = np.where(dists < residual_threshold)[0]
        if len(inliers) > best_inlier_count:
            best_inlier_count = len(inliers)
            best_inliers = inliers

    if best_inlier_count < 5:
        return None

    # Refit with all inliers for maximum accuracy
    return fit_circle_lsq(points[best_inliers])




# ---------------------------------------------------------------------------
# Stage 4: radial gradient refinement
# ---------------------------------------------------------------------------

def refine_by_radial_gradient(
    small: np.ndarray,
    cx_s: float,
    cy_s: float,
    r_s: float,
    n_angles: int = 720,
    search_half: int = 20,
    blur_sigma: float = 4.0,
    grad_threshold: float = 0.2,
) -> tuple[float, float, float]:
    """
    Refine a circle estimate by sampling the brightness gradient along radial
    lines and snapping each sample to the sharpest inward drop — the mirror
    edge.  A second RANSAC fit to the per-angle edge points gives the refined
    circle.

    This is conceptually similar to DFTFringe's "auto-trace" but computed
    analytically rather than by exhaustive search.

    Parameters
    ----------
    small       : grayscale image at detection scale
    cx_s, cy_s  : initial circle centre (small-scale pixels)
    r_s         : initial radius (small-scale pixels)
    n_angles    : number of radial probes around the circle (default 720)
    search_half : half-width of the radial search band in pixels (default 20)
    blur_sigma  : Gaussian sigma to suppress fringe texture before gradient
                  computation.  sigma=4 suppresses fringes while preserving
                  the mirror-edge brightness step (default 4)
    grad_threshold : minimum negative gradient to accept an edge point;
                     rejects noisy/featureless directions (default 0.2)

    Returns (cx_s, cy_s, r_s) — possibly unchanged if refinement fails.
    """
    blurred = cv2.GaussianBlur(small.astype(np.float32), (0, 0), blur_sigma)
    sh, sw = small.shape
    angles = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    r_lo = max(5, int(r_s - search_half))
    r_hi = int(r_s + search_half)
    radii = np.arange(r_lo, r_hi + 1)

    edge_pts: list[tuple[float, float]] = []
    for ca, sa in zip(cos_a, sin_a):
        xs = np.clip((cx_s + radii * ca).astype(int), 0, sw - 1)
        ys = np.clip((cy_s + radii * sa).astype(int), 0, sh - 1)
        grad = np.gradient(blurred[ys, xs].astype(float))
        best_i = int(np.argmin(grad))
        if grad[best_i] < -grad_threshold:
            edge_r = radii[best_i]
            edge_pts.append((cx_s + edge_r * ca, cy_s + edge_r * sa))

    if len(edge_pts) < 20:
        return cx_s, cy_s, r_s  # not enough edges — keep original estimate

    pts = np.array(edge_pts)
    step = max(1, len(pts) // 400)
    model = ransac_circle(pts[::step], residual_threshold=3.0)
    if model is None:
        return cx_s, cy_s, r_s
    return model


# ---------------------------------------------------------------------------
# Stage 5: full-resolution sub-pixel refinement
# ---------------------------------------------------------------------------

def fit_ellipse_axis(points: np.ndarray) -> tuple[float, float, float, float]:
    """
    Algebraic least-squares fit of an axis-aligned ellipse
    x² + B·y² + C·x + D·y + E = 0.  Returns (cx, cy, rx, ry).
    DFTFringe outlines have independent radius_x / radius_y but no rotation,
    so an axis-aligned ellipse is the most the .oln format can express.
    """
    x = points[:, 0].astype(np.float64)
    y = points[:, 1].astype(np.float64)
    A = np.column_stack([y * y, x, y, np.ones(len(x))])
    (B, C, D, E), *_ = np.linalg.lstsq(A, -x * x, rcond=None)
    if B <= 0:
        raise np.linalg.LinAlgError("not an ellipse")
    cx = -C / 2
    cy = -D / (2 * B)
    k = cx * cx + B * cy * cy - E
    if k <= 0:
        raise np.linalg.LinAlgError("not an ellipse")
    return float(cx), float(cy), float(np.sqrt(k)), float(np.sqrt(k / B))


def robust_outline_fit(
    points: np.ndarray,
    ellipse: bool = False,
    iters: int = 5,
) -> Optional[tuple[float, float, float, float, float]]:
    """
    Fit a circle (or axis-aligned ellipse) to edge points, iteratively
    rejecting points more than 3 robust sigmas from the fit.

    Returns (cx, cy, rx, ry, rms) — rms is the residual scatter of the kept
    points in pixels — or None if there are too few points.
    """
    if len(points) < 12:
        return None
    keep = np.ones(len(points), bool)
    for _ in range(iters):
        if keep.sum() < 12:
            return None
        try:
            if ellipse:
                cx, cy, rx, ry = fit_ellipse_axis(points[keep])
            else:
                cx, cy, rx = fit_circle_lsq(points[keep])
                ry = rx
        except np.linalg.LinAlgError:
            return None
        r_mean = np.sqrt(rx * ry)
        res = (np.hypot((points[:, 0] - cx) / rx, (points[:, 1] - cy) / ry) - 1.0) * r_mean
        sigma = 1.4826 * np.median(np.abs(res[keep])) + 0.1
        keep = np.abs(res) < 3 * sigma
    return cx, cy, rx, ry, float(res[keep].std())


def _radial_samples(
    gray: np.ndarray,
    cx: float,
    cy: float,
    r: float,
    band: float,
    arc_px: float,
    rays_per_bin: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sample `gray` along radial rays crossing the circle (cx, cy, r).

    The circumference is split into angular bins about `arc_px` long, each
    holding `rays_per_bin` rays sampled every 0.5 px from r-band to r+band.
    Returns (samples[n_bins, rays_per_bin, n_radii], radii, bin_angles); rays
    that leave the image contain NaN.
    """
    n_bins = max(24, int(2 * np.pi * r / arc_px))
    n = n_bins * rays_per_bin
    ang = (np.arange(n) + 0.5) * 2 * np.pi / n
    radii = np.arange(r - band, r + band + 0.5, 0.5, dtype=np.float32)
    map_x = (cx + np.outer(np.cos(ang), radii)).astype(np.float32)
    map_y = (cy + np.outer(np.sin(ang), radii)).astype(np.float32)
    samples = cv2.remap(
        gray.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"),
    )
    bin_angles = (np.arange(n_bins) + 0.5) * 2 * np.pi / n_bins
    return samples.reshape(n_bins, rays_per_bin, -1), radii, bin_angles


def refine_subpixel(
    gray: np.ndarray,
    cx: float,
    cy: float,
    r: float,
    ellipse: bool = False,
) -> Optional[tuple[float, float, float, float, float]]:
    """
    Refine the mirror outline at full resolution to sub-pixel accuracy.

    Stage 4 works at detection scale, so its edge is quantised to `scale`
    full-resolution pixels.  Here rays are sampled across the edge at full
    resolution and averaged tangentially over ~96 px of arc — which averages
    out the fringes crossing the edge and leaves the brightness step.  In each
    bin the edge is where a box-step detector peaks: the mean brightness of
    the 6 px just inside minus that of the 6 px just outside.  A box step is
    less easily fooled than the raw gradient by a dark fringe running
    parallel to a weak edge.  The peak is located to sub-pixel precision by
    parabolic interpolation, and a robust circle (or axis-aligned ellipse) is
    fitted to the edge points.  Two passes are made: ±12 px around the Stage 4
    circle, then ±6 px around the first result.

    Returns (cx, cy, rx, ry, rms) in full-resolution pixels, or None if too
    few edges were found.
    """
    half = 6.0                      # box half-width (px)
    k = int(round(half / 0.5))      # samples are 0.5 px apart
    fit = None
    for band in (12.0, 6.0):
        samples, radii, angles = _radial_samples(gray, cx, cy, r, band + half, 96.0, 12)
        valid = ~np.isnan(samples).any(axis=(1, 2))
        prof = np.nan_to_num(samples).mean(axis=1)
        n = len(radii)

        # step[:, j] = mean(prof[j-k:j]) - mean(prof[j:j+k])  (inside - outside)
        csum = np.cumsum(np.pad(prof, ((0, 0), (1, 0))), axis=1)
        j = np.arange(k, n - k + 1)
        step = np.full(prof.shape, -np.inf, np.float32)
        step[:, j[:-1]] = ((csum[:, j] - csum[:, j - k]) - (csum[:, j + k] - csum[:, j]))[:, :-1] / k

        idx = np.argmax(step, axis=1)
        rows = np.arange(len(idx))
        jj = np.clip(idx, 1, n - 2)
        sm, s0, sp = step[rows, jj - 1], step[rows, jj], step[rows, jj + 1]
        ok = valid & np.isfinite(sm) & np.isfinite(sp) & (s0 > 0)
        den = np.where(ok, sm - 2 * s0 + sp, 1.0)
        off = np.where(ok & (np.abs(den) > 1e-9), 0.5 * (sm - sp) / np.where(den == 0, 1, den), 0.0)
        # sample j is the first "outside" sample, so the boundary is half a
        # sample (0.25 px) before it
        edge_r = radii[jj] + np.clip(off, -1, 1) * 0.5 - 0.25
        ok &= np.abs(edge_r - r) <= band

        if ok.sum() < 12:
            return None
        # drop bins whose edge is weak compared with the typical edge
        ok &= s0 > 0.25 * np.median(s0[ok])

        pts = np.column_stack([
            cx + edge_r * np.cos(angles), cy + edge_r * np.sin(angles),
        ])[ok]
        fit = robust_outline_fit(pts, ellipse=ellipse)
        if fit is None:
            return None
        cx, cy, rx, ry, _ = fit
        r = float(np.sqrt(rx * ry))
    return fit


def _modulation_map(small: np.ndarray, r_s: float) -> np.ndarray:
    """
    Local fringe modulation: RMS of the high-pass-filtered image.  High where
    there are fringes, low in fringe-free areas such as a central hole —
    independent of how bright that area is.
    """
    sf = small.astype(np.float32)
    hp = sf - cv2.GaussianBlur(sf, (0, 0), max(3.0, r_s * 0.03))
    return np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), max(2.0, r_s * 0.015)))


def _edge_modulation_ratio(small: np.ndarray, cx_s: float, cy_s: float, r_s: float) -> float:
    """
    Fringe modulation just inside the circle divided by that just outside.
    High for the true mirror edge (fringes stop there); lower for a circle
    drawn around the illumination envelope.
    """
    mod = _modulation_map(small, r_s)
    h, w = mod.shape
    yy, xx = np.ogrid[:h, :w]
    dist = np.hypot(xx - cx_s, yy - cy_s)
    inner = mod[(dist > 0.85 * r_s) & (dist < 0.97 * r_s)]
    outer = mod[(dist > 1.03 * r_s) & (dist < 1.15 * r_s)]
    if inner.size == 0 or outer.size == 0:
        return 0.0
    return float(np.median(inner) / (np.median(outer) + 1e-6))


def detect_center_hole(
    small: np.ndarray,
    gray: np.ndarray,
    cx_s: float,
    cy_s: float,
    r_s: float,
    scale: int,
) -> Optional[tuple[float, float, float]]:
    """
    Find a fringe-free central hole (perforated mirror) inside the aperture.

    Coarse: on the detection-scale modulation map, walk outward from the
    mirror centre along 360 rays and take the steepest rise in modulation
    where the inside is fringe-free and the outside has fringes; RANSAC-fit a
    circle to those points.  The hole is accepted only when its interior
    modulation is well below that of the outer annulus.

    Fine: at full resolution, rays in each ~64 px angular bin are compared
    with each other at every radius.  Fringes make neighbouring rays differ
    (high tangential spread); the hole does not.  The radius where that spread
    first rises halfway from the hole level to the fringe level is the edge,
    interpolated to sub-pixel.  A robust circle fit gives the hole.

    Returns (cx, cy, radius) in full-resolution pixels, or None.
    """
    mod = _modulation_map(small, r_s)
    h, w = mod.shape
    yy, xx = np.ogrid[:h, :w]
    dist = np.hypot(xx - cx_s, yy - cy_s)
    annulus_mod = float(np.median(mod[(dist > 0.7 * r_s) & (dist < 0.9 * r_s)]))
    core_mod = float(np.median(mod[dist < _HOLE_MIN_FRAC * r_s * 1.5]))
    if annulus_mod <= 0 or core_mod > _HOLE_MAX_MOD_RATIO * annulus_mod:
        return None

    # --- coarse ---
    n_ang = 360
    ang = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
    radii = np.arange(_HOLE_MIN_FRAC * r_s, _HOLE_MAX_FRAC * r_s, 0.5, dtype=np.float32)
    map_x = (cx_s + np.outer(np.cos(ang), radii)).astype(np.float32)
    map_y = (cy_s + np.outer(np.sin(ang), radii)).astype(np.float32)
    prof = cv2.remap(mod, map_x, map_y, cv2.INTER_LINEAR)
    grad = np.gradient(prof, axis=1)
    look = max(3, int(0.08 * r_s / 0.5))
    pts = []
    for k in range(n_ang):
        j = int(np.argmax(grad[k]))
        if grad[k, j] <= 0 or j + 3 >= len(radii):
            continue
        inner = prof[k, :max(1, j - 2)].mean()
        outer = prof[k, j + 2:j + 2 + look].mean()
        if inner < 0.6 * annulus_mod and outer > 1.5 * inner:
            pts.append((cx_s + radii[j] * np.cos(ang[k]), cy_s + radii[j] * np.sin(ang[k])))
    if len(pts) < 0.3 * n_ang:
        return None
    coarse = ransac_circle(np.array(pts), residual_threshold=max(2.0, 0.01 * r_s), max_trials=500)
    if coarse is None:
        return None
    hx, hy, hr = (v * scale for v in coarse)

    # --- fine (full resolution) ---
    for band in (0.15 * hr + 10, 0.05 * hr + 6):
        samples, radii_f, angles = _radial_samples(gray, hx, hy, hr, band, 64.0, 16)
        spread = np.nan_to_num(samples).std(axis=1)
        spread = cv2.GaussianBlur(spread, (0, 0), sigmaX=2.0, sigmaY=0.01)
        q = max(1, len(radii_f) // 4)
        edge_pts = []
        for k in range(len(angles)):
            lo = np.median(spread[k, :q])
            hi = np.median(spread[k, -q:])
            if hi < 1.5 * lo:
                continue
            t = lo + 0.5 * (hi - lo)
            # first outward crossing that stays above threshold for 4 px
            for c in np.nonzero(spread[k] > t)[0]:
                if c > 0 and (spread[k, c:c + 8] > t).all():
                    x0, x1 = spread[k, c - 1], spread[k, c]
                    re = radii_f[c - 1] + 0.5 * (t - x0) / (x1 - x0 + 1e-9)
                    edge_pts.append((hx + re * np.cos(angles[k]), hy + re * np.sin(angles[k])))
                    break
        fit = robust_outline_fit(np.array(edge_pts)) if edge_pts else None
        if fit is None:
            break  # keep the best estimate so far
        hx, hy, hr = fit[0], fit[1], fit[2]

    if not (_HOLE_MIN_FRAC * r_s * scale <= hr <= _HOLE_MAX_FRAC * r_s * scale):
        return None
    return float(hx), float(hy), float(hr)


# ---------------------------------------------------------------------------
# Bright-spot (internal-reflection) detection
# ---------------------------------------------------------------------------

def detect_spots(
    small: np.ndarray,
    cx_s: float,
    cy_s: float,
    r_s: float,
    scale: int = 4,
    threshold: float = SPOT_THRESHOLD,
    prev_spots: Optional[list] = None,
    blur_sigma: float = 6.0,
    rim_frac: float = 0.07,
    hole: Optional[tuple[float, float, float]] = None,
) -> list:
    """
    Find bright internal-reflection spots inside the mirror aperture.

    An internal reflection adds a compact, smooth bright glow on top of the
    fringes.  It is detected as a "top-hat": the fringe-suppressed brightness
    (`small` blurred to remove fringes) minus a smooth background estimate (a
    large morphological opening that erases compact spots but preserves the
    mirror's slow brightness gradient).  A pixel is flagged when that excess
    exceeds `threshold` times the local background — a relative measure that is
    independent of exposure and of the mirror's overall brightness gradient.

    Parameters
    ----------
    small       : grayscale image at detection scale
    cx_s, cy_s  : mirror centre (small-scale pixels)
    r_s         : mirror radius (small-scale pixels)
    scale       : downsample factor, used to convert polygons back to full res
    threshold   : minimum brightness excess over local background, as a
                  fraction of that background (default SPOT_THRESHOLD)
    prev_spots  : spots found in the previous frame (full-resolution polygons);
                  near these locations the threshold is relaxed (hysteresis)
    blur_sigma  : Gaussian sigma to suppress fringe texture (default 6)
    rim_frac    : fraction of the radius excluded at the mirror edge, where the
                  brightness step would otherwise create false top-hat (0.07)
    hole        : central hole (cx, cy, radius) in full-resolution pixels, or
                  None; the hole and its rim are excluded from the search

    Returns a list of polygons (each a list of ``{"x", "y"}`` dicts in
    full-resolution pixels), one per detected spot.  Empty if none found.
    """
    h, w = small.shape
    lp = cv2.GaussianBlur(small.astype(np.float32), (0, 0), blur_sigma)

    # Smooth background: morphological opening with a kernel larger than any
    # spot removes the spots but follows the mirror's broad brightness field.
    # The background is smooth, so the opening is computed on a 2x-downsampled
    # copy (kernel and image both shrink) and resized back — ~16x faster than
    # opening at full detection scale, with no meaningful accuracy loss.
    ds = 2
    lp_ds = cv2.resize(lp, (w // ds, h // ds), interpolation=cv2.INTER_AREA)
    ksz = max(3, int(r_s / ds * 0.35)) | 1
    bg_ds = cv2.morphologyEx(
        lp_ds, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz)),
    )
    bg = cv2.resize(bg_ds, (w, h), interpolation=cv2.INTER_LINEAR)
    tophat = lp - bg

    # Search only inside the mirror, minus a thin rim.
    yy, xx = np.ogrid[:h, :w]
    search_r = r_s * (1.0 - rim_frac)
    mirror = (xx - cx_s) ** 2 + (yy - cy_s) ** 2 <= search_r ** 2
    if hole is not None:
        hx, hy, hr = (v / scale for v in hole)
        hole_r = hr + rim_frac * r_s
        mirror &= (xx - hx) ** 2 + (yy - hy) ** 2 > hole_r ** 2

    hot = (tophat > threshold * bg) & mirror

    # Hysteresis: relax the threshold near spots seen in the previous frame.
    if prev_spots:
        prev_mask = np.zeros((h, w), np.uint8)
        for poly in prev_spots:
            try:
                p = np.array(
                    [[pt["x"] / scale, pt["y"] / scale] for pt in poly],
                    dtype=np.int32,
                )
            except (KeyError, TypeError):
                continue
            if len(p) >= 3:
                cv2.fillPoly(prev_mask, [p], 1)
        if prev_mask.any():
            prev_mask = cv2.dilate(
                prev_mask,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)),
            )
            relaxed = (tophat > _SPOT_PREV_RELAX * threshold * bg) & mirror
            hot = hot | (relaxed & (prev_mask > 0))

    hot_u8 = hot.astype(np.uint8)
    # Close small gaps, then dilate slightly so the polygon generously covers
    # the spot halo (DFTFringe ignores the region, so erring large is safe).
    hot_u8 = cv2.morphologyEx(
        hot_u8, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    hot_u8 = cv2.dilate(
        hot_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )

    # Reject blobs larger than a plausible reflection (low-tilt undulations).
    max_area = np.pi * (_SPOT_MAX_RADIUS_FRAC * r_s) ** 2

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(hot_u8, connectivity=8)
    regions: list = []
    for i in range(1, n_lbl):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < _SPOT_MIN_AREA or area > max_area:
            continue
        comp = (labels == i).astype(np.uint8)
        conts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not conts:
            continue
        c = max(conts, key=cv2.contourArea)
        eps = 0.01 * cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, eps, True)
        poly = [
            {"x": int(round(pt[0][0] * scale)), "y": int(round(pt[0][1] * scale))}
            for pt in approx
        ]
        if len(poly) >= 3:
            regions.append(poly)

    # A frame with too many candidates is a low-tilt fringe storm, not a set of
    # real reflections — reject them all.
    if len(regions) > _SPOT_MAX_COUNT:
        return []

    return regions


# ---------------------------------------------------------------------------
# Core detection
# ---------------------------------------------------------------------------

def detect_mirror(
    image_path: Path,
    scale: int = 4,
    threshold: int = 20,
    prev_circle: Optional[tuple[float, float, float]] = None,
    jump_warn: float = 50.0,
    find_spots: bool = True,
    spot_threshold: float = SPOT_THRESHOLD,
    prev_spots: Optional[list] = None,
    center_hole: bool = False,
    ellipse: bool = False,
) -> Optional[Detection]:
    """
    Detect the mirror aperture circle in an interferogram image.

    Bath interferograms have two distinct regions:
      - A large outer illumination envelope (easy to threshold).
      - The actual mirror aperture inside it, filled with interference
        fringes.  High local variance marks the fringe region.

    The outer envelope provides a spatial bound; RANSAC on the fringe-region
    contour finds the mirror circle even when fringe brightness is uneven.

    Returns a Detection in full-image pixels, or None.  fringe_score is a
    normalised measure of fringe visibility; values below LOW_FRINGE_SCORE
    indicate a near-zero-tilt (low-fringe) image that is not suitable for
    DFTFringe processing.  regions is a list of bright internal-reflection spot
    polygons (empty when find_spots is False or none are found); see
    detect_spots.

    center_hole : look for a fringe-free central hole (perforated mirror) and
                  return it as Detection.hole; a warning is printed if none
                  is found
    ellipse     : fit an axis-aligned ellipse instead of a circle in Stage 5,
                  so radius and radius_y may differ
    """
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        print(f"    ERROR: could not read {image_path.name}")
        return None

    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = img_gray.shape
    small_w, small_h = w // scale, h // scale
    small = cv2.resize(img_gray, (small_w, small_h), interpolation=cv2.INTER_AREA)

    # ------------------------------------------------------------------
    # Stage 1: outer illumination envelope
    # ------------------------------------------------------------------
    _, binary = cv2.threshold(small, threshold, 255, cv2.THRESH_BINARY)
    kernel_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_c)
    kernel_o = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_o)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        print(f"    ERROR: no contours found in {image_path.name}")
        return None

    largest_env = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest_env) < 0.01 * small_w * small_h:
        print(f"    WARNING: illuminated area too small in {image_path.name}")
        return None

    # Filled envelope mask — used to exclude artefacts outside the mirror
    envelope_mask = np.zeros((small_h, small_w), np.uint8)
    cv2.drawContours(envelope_mask, [largest_env], -1, 255, cv2.FILLED)

    # Estimate the envelope radius for the outer-ring fallback below.
    _, r_env_s = cv2.minEnclosingCircle(largest_env)

    # ------------------------------------------------------------------
    # Stage 2: local variance mask (fringe region)
    # ------------------------------------------------------------------
    sf = small.astype(np.float32)
    mean_f = uniform_filter(sf, 21)
    var_map = np.clip(uniform_filter(sf ** 2, 21) - mean_f ** 2, 0, None)

    # Fringe visibility score: normalised high-spatial-frequency variance
    # inside the envelope.  A 5×5 filter captures fringe texture (higher
    # frequency than the 21×21 filter) without slow brightness gradients.
    # Low score → few fringes → near-zero tilt image.
    _sf5 = uniform_filter(sf, 5)
    _var5 = np.clip(uniform_filter(sf ** 2, 5) - _sf5 ** 2, 0, None)
    _env_pixels = sf[envelope_mask > 0]
    _env_mean = float(_env_pixels.mean()) + 1e-6
    fringe_score = float(np.sqrt(_var5[envelope_mask > 0]).mean()) / _env_mean

    def _fringe_ransac(mask: np.ndarray) -> Optional[tuple[float, float, float]]:
        """
        Run Stage 2 (variance mask) + Stage 3 (RANSAC) with the given mask.
        Returns (cx_s, cy_s, r_s) in small-scale pixels, or None.
        """
        var_in = var_map.copy()
        var_in[mask == 0] = 0.0

        var_sqrt = np.sqrt(var_in)
        v_max = var_sqrt.max()
        if v_max < 1e-6:
            return None
        v_u8 = np.clip(var_sqrt / v_max * 255, 0, 255).astype(np.uint8)
        otsu_val, _ = cv2.threshold(v_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        vt = (otsu_val / 255.0 * v_max) ** 2

        vbin = (var_in > vt).astype(np.uint8) * 255
        vbin = cv2.morphologyEx(
            vbin, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        )
        vbin = cv2.morphologyEx(
            vbin, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        conts, _ = cv2.findContours(vbin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not conts:
            return None
        fc = max(conts, key=cv2.contourArea)
        pts_fc = fc.squeeze(axis=1).astype(float)
        if len(pts_fc) < 20:
            return None
        step = max(1, len(pts_fc) // 400)
        return ransac_circle(pts_fc[::step], residual_threshold=5.0, max_trials=1000)

    # ------------------------------------------------------------------
    # Stage 2+3: first pass with the full envelope mask
    # ------------------------------------------------------------------
    model = _fringe_ransac(envelope_mask)
    if model is None:
        print(f"    ERROR: RANSAC failed on {image_path.name}")
        return None

    cx_s, cy_s, r_s = model

    # ------------------------------------------------------------------
    # Outer-ring fallback: sometimes the variance mask latches onto a
    # high-variance ring at the outer envelope boundary instead of the
    # mirror aperture inside it (e.g. dense-fringe ZeroDeg sessions).
    # Detected when Stage 3 returns a circle nearly as large as the
    # envelope.  Fix: erode the mask by ~5 % of r_env to exclude the
    # outermost ring, then redo Stage 2+3.  This is only applied when
    # Stage 3 clearly grabbed the envelope (r_s > 90 % of r_env_s), so
    # it does not affect datasets where Stage 3 already finds the mirror.
    # ------------------------------------------------------------------
    latched_first: Optional[tuple[float, float, float]] = None
    if r_s > r_env_s * 0.90:
        erode_r = max(3, int(r_env_s * 0.05))
        erode_k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * erode_r + 1, 2 * erode_r + 1)
        )
        inner_mask = cv2.erode(envelope_mask, erode_k)
        retry = _fringe_ransac(inner_mask)
        if retry is not None and retry[2] < r_env_s * 0.90:
            print(
                f"\n    outer-ring latch detected (r={r_s*scale:.0f} px ≈ r_env={r_env_s*scale:.0f} px)"
                f" — retrying with inner mask...",
                end="", flush=True,
            )
            latched_first = (cx_s, cy_s, r_s)
            cx_s, cy_s, r_s = retry

    # ------------------------------------------------------------------
    # Stage 4: radial gradient refinement
    # Snaps the circle to the actual mirror edge by sampling the brightness
    # gradient at each angle.  Converts the ~10 px radius over-estimate from
    # the variance contour into sub-pixel accuracy.
    # ------------------------------------------------------------------
    cx_s, cy_s, r_s = refine_by_radial_gradient(small, cx_s, cy_s, r_s)

    # The outer-ring test above also fires when the mirror itself nearly
    # fills the illuminated envelope (dim halo just outside the mirror), and
    # then the inner-mask retry is the wrong answer.  Refine the first-pass
    # circle too and keep it only if it is clearly the better fringe boundary:
    # fringes inside, none outside.
    if latched_first is not None:
        first = refine_by_radial_gradient(small, *latched_first)
        if _edge_modulation_ratio(small, *first) > (
            _LATCH_KEEP_FIRST_RATIO * _edge_modulation_ratio(small, cx_s, cy_s, r_s)
        ):
            print(" first pass kept (mirror fills envelope)...", end="", flush=True)
            cx_s, cy_s, r_s = first

    # ------------------------------------------------------------------
    # Fallback: if we have a previous frame's circle and the radius has
    # changed by more than 10 % (same physical mirror = same radius),
    # the variance stage probably latched onto the outer envelope instead
    # of the mirror.  Re-run Stage 4 directly from prev_circle — since
    # the mirror is the same physical object, the radius and often the
    # position are similar enough for the gradient search to snap to it.
    # ------------------------------------------------------------------
    if prev_circle is not None:
        prev_r_s = prev_circle[2] / scale
        if abs(r_s - prev_r_s) > prev_r_s * 0.10:
            print(
                f"\n    radius mismatch (got {r_s*scale:.1f} px, expected ~{prev_r_s*scale:.1f} px)"
                f" — retrying from previous frame...",
                end="", flush=True,
            )
            prev_cx_s = prev_circle[0] / scale
            prev_cy_s = prev_circle[1] / scale
            fallback = refine_by_radial_gradient(small, prev_cx_s, prev_cy_s, prev_r_s)
            # Accept the fallback only if it converged to a plausible radius
            # and lies (nearly) inside the image — a previous frame that was
            # itself a bad detection must not be propagated.
            fx, fy, fr = fallback
            margin = 0.1 * fr
            inside_image = (fx - fr >= -margin and fy - fr >= -margin
                            and fx + fr <= small_w + margin
                            and fy + fr <= small_h + margin)
            if abs(fr - prev_r_s) < prev_r_s * 0.10 and inside_image:
                cx_s, cy_s, r_s = fallback
            else:
                print(
                    f"\n    WARNING: fallback also returned implausible radius "
                    f"({fallback[2]*scale:.1f} px); detection may be unreliable"
                )

    cx = cx_s * scale
    cy = cy_s * scale
    radius = radius_y = r_s * scale

    # ------------------------------------------------------------------
    # Stage 5: full-resolution sub-pixel refinement (circle or ellipse).
    # Rejected if it strays too far from Stage 4 — then it has locked onto
    # some other edge.
    # ------------------------------------------------------------------
    fine = refine_subpixel(img_gray, cx, cy, radius, ellipse=ellipse)
    if fine is not None:
        fcx, fcy, frx, fry, _rms = fine
        max_shift = _SUBPIX_MAX_SHIFT_FRAC * radius
        if (np.hypot(fcx - cx, fcy - cy) <= max_shift
                and abs(np.sqrt(frx * fry) - radius) <= max_shift):
            cx, cy, radius, radius_y = fcx, fcy, frx, fry

    # Warn if the result jumps a lot from the previous frame
    if prev_circle is not None:
        px, py, pr = prev_circle
        dist = np.hypot(cx - px, cy - py)
        r_diff = abs(radius - pr)
        if dist > jump_warn or r_diff > jump_warn:
            print(
                f"    NOTE: large change from previous — "
                f"center moved {dist:.1f}px, radius Δ{r_diff:.1f}px"
            )

    hole = None
    if center_hole:
        hole = detect_center_hole(
            small, img_gray, cx / scale, cy / scale,
            np.sqrt(radius * radius_y) / scale, scale,
        )
        if hole is None:
            print(f"\n    WARNING: no central hole found in {image_path.name}", end="", flush=True)

    # Bright internal-reflection spots inside the (now refined) mirror circle.
    regions: list = []
    if find_spots:
        regions = detect_spots(
            small, cx / scale, cy / scale, np.sqrt(radius * radius_y) / scale,
            scale=scale, threshold=spot_threshold, prev_spots=prev_spots,
            hole=hole,
        )

    return Detection(cx, cy, radius, fringe_score, regions, radius_y, hole)


# ---------------------------------------------------------------------------
# .oln I/O
# ---------------------------------------------------------------------------

def load_oln_circle(oln_path: Path) -> Optional[tuple[float, float, float]]:
    """Read (cx, cy, radius) from an existing .oln file."""
    try:
        with open(oln_path) as f:
            d = json.load(f)
        o = d["outside_outline"]
        return float(o["center_x"]), float(o["center_y"]), float(o["radius_x"])
    except (OSError, KeyError, ValueError, json.JSONDecodeError):
        return None


def load_oln_hole(path: Path) -> Optional[tuple]:
    """
    Return the ground-truth central hole (cx, cy, r), or None.

    DFTFringe keeps the last inside outline it was given, so many .oln files
    carry a stale one (often centred at (0, 0) or off the image).  Only a hole
    with positive radius centred near the mirror centre counts as real.
    """
    try:
        with open(path) as f:
            d = json.load(f)
        i, o = d["inside_outline"], d["outside_outline"]
        hx, hy, hr = float(i["center_x"]), float(i["center_y"]), float(i["radius_x"])
        ox, oy, orad = float(o["center_x"]), float(o["center_y"]), float(o["radius_x"])
    except (OSError, KeyError, TypeError, ValueError):
        return None
    if hr <= 0 or np.hypot(hx - ox, hy - oy) > 0.3 * orad:
        return None
    return hx, hy, hr


def load_oln_regions(oln_path: Path) -> list:
    """
    Read the `regions` polygon list from an existing .oln file.

    Returns a list of polygons (each a list of ``{"x", "y"}`` dicts), or an
    empty list if the file is missing, unparseable, or has no regions.  Used to
    seed the previous-frame spot search when an image is skipped.
    """
    try:
        with open(oln_path) as f:
            d = json.load(f)
        regions = d.get("regions", [])
        return regions if isinstance(regions, list) else []
    except (OSError, ValueError, json.JSONDecodeError):
        return []


def write_oln(
    oln_path: Path,
    cx: float,
    cy: float,
    radius: float,
    regions: Optional[list] = None,
    dft_filter_radius: int = 25,
    radius_y: Optional[float] = None,
    hole: Optional[tuple[float, float, float]] = None,
) -> None:
    """
    Write a DFTFringe .oln file.

    `radius_y` is the vertical semi-axis for an elliptical outline (defaults
    to `radius`).  `hole` is a central hole (cx, cy, radius) written as the
    inside outline; when omitted the inside outline is left empty.

    `regions` is an optional list of polygons marking bright internal-reflection
    spots that DFTFringe should ignore.  Each polygon is a list of
    ``{"x": int, "y": int}`` vertices in full-resolution pixels.  When omitted,
    an empty list is written (no regions).
    """
    def _r(v: float) -> float:
        # sub-pixel precision; more decimals would only be noise
        return round(float(v), 2)

    data = {
        "dft_filter_radius": dft_filter_radius,
        "inside_outline": {
            "center_x": _r(hole[0]) if hole else -1,
            "center_y": _r(hole[1]) if hole else -1,
            "radius_x": _r(hole[2]) if hole else 0,
            "radius_y": _r(hole[2]) if hole else 0,
        },
        "outside_outline": {
            "center_x": _r(cx),
            "center_y": _r(cy),
            "radius_x": _r(radius),
            "radius_y": _r(radius if radius_y is None else radius_y),
        },
        "regions": regions if regions is not None else [],
    }
    with open(oln_path, "w") as f:
        json.dump(data, f, indent=4)


# ---------------------------------------------------------------------------
# Second-pass re-look
# ---------------------------------------------------------------------------

def _second_pass(
    results: list[tuple[Path, Detection]],
    scale: int,
    dry_run: bool,
    ellipse: bool = False,
) -> list[tuple[Path, Detection]]:
    """
    Use session consensus from high-fringe images to re-anchor outlier
    detections.

    For each high-fringe image whose centre differs from the session median
    by 20–80 px, re-run Stage 4 (radial gradient refinement) anchored on
    the consensus circle, then Stage 5 (sub-pixel refinement).  Accept the new
    result only if it reduces the combined distance from consensus by ≥ 10 %.
    Images outside the 20–80 px window are either already correct (< 20) or
    the mirror has genuinely moved (> 80) and must not be overridden.

    `results` is a list of (img_path, Detection) pairs.  Returns an updated
    list with the same structure; .oln files are rewritten for any accepted
    re-looks (unless dry_run is True).  The re-look only re-anchors the mirror
    outline; spot regions and any central hole found in the first pass are
    preserved unchanged.
    """
    high_fringe = [
        (d.cx, d.cy, d.radius)
        for _, d in results
        if d.fringe_score >= LOW_FRINGE_SCORE
    ]
    if len(high_fringe) < 3:
        return results  # not enough data for a reliable consensus

    cx_c = float(np.median([c[0] for c in high_fringe]))
    cy_c = float(np.median([c[1] for c in high_fringe]))
    r_c  = float(np.median([c[2] for c in high_fringe]))

    updated = []
    for img_path, det in results:
        if det.fringe_score < LOW_FRINGE_SCORE:
            updated.append((img_path, det))
            continue

        d_old = float(np.hypot(det.cx - cx_c, det.cy - cy_c))
        dr_old = abs(det.radius - r_c)

        if d_old < _RELOOK_MIN_PX or d_old > _RELOOK_MAX_PX:
            # Too close (already good) or too far (mirror repositioned)
            updated.append((img_path, det))
            continue

        # Reload image and re-run Stage 4 + 5 from consensus seed
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            updated.append((img_path, det))
            continue
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        h, w = img_gray.shape
        small = cv2.resize(img_gray, (w // scale, h // scale),
                           interpolation=cv2.INTER_AREA)

        new_cx_s, new_cy_s, new_r_s = refine_by_radial_gradient(
            small, cx_c / scale, cy_c / scale, r_c / scale
        )
        new_cx = new_cx_s * scale
        new_cy = new_cy_s * scale
        new_r = new_ry = new_r_s * scale
        fine = refine_subpixel(img_gray, new_cx, new_cy, new_r, ellipse=ellipse)
        if fine is not None:
            max_shift = _SUBPIX_MAX_SHIFT_FRAC * new_r
            if (np.hypot(fine[0] - new_cx, fine[1] - new_cy) <= max_shift
                    and abs(np.sqrt(fine[2] * fine[3]) - new_r) <= max_shift):
                new_cx, new_cy, new_r, new_ry = fine[:4]

        d_new  = float(np.hypot(new_cx - cx_c, new_cy - cy_c))
        dr_new = abs(new_r - r_c)

        if (d_new + dr_new) < (d_old + dr_old) * 0.9:
            tag = " [dry-run]" if dry_run else ""
            print(
                f"    [re-look] {img_path.name}:"
                f" cx={det.cx:.1f} cy={det.cy:.1f} r={det.radius:.1f}"
                f" → cx={new_cx:.1f} cy={new_cy:.1f} r={new_r:.1f}{tag}"
            )
            new_det = det._replace(cx=new_cx, cy=new_cy, radius=new_r, radius_y=new_ry)
            if not dry_run:
                write_detection(img_path.with_suffix(".oln"), new_det)
            updated.append((img_path, new_det))
        else:
            updated.append((img_path, det))

    return updated


def write_detection(oln_path: Path, det: Detection) -> None:
    """Write a Detection to a DFTFringe .oln file."""
    write_oln(oln_path, det.cx, det.cy, det.radius, det.regions,
              radius_y=det.radius_y, hole=det.hole)


def format_detection(det: Detection) -> str:
    """One-line summary of a Detection for the log."""
    if abs(det.radius - det.radius_y) >= 0.05:
        r_str = f"rx={det.radius:.1f} ry={det.radius_y:.1f}"
    else:
        r_str = f"r={det.radius:.1f}"
    s = f" cx={det.cx:.1f} cy={det.cy:.1f} {r_str}  fringe={det.fringe_score:.2f}"
    if det.hole:
        s += f" hole=({det.hole[0]:.1f},{det.hole[1]:.1f},r={det.hole[2]:.1f})"
    if det.fringe_score < LOW_FRINGE_SCORE:
        s += " [low-fringe]"
    if det.regions:
        s += f" [{len(det.regions)} spot(s)]"
    return s


# ---------------------------------------------------------------------------
# Directory processing
# ---------------------------------------------------------------------------

def process_directory(
    directory: Path,
    force: bool = False,
    dry_run: bool = False,
    compare: bool = False,
    scale: int = 4,
    threshold: int = 20,
    jump_warn: float = 50.0,
    re_look: bool = False,
    find_spots: bool = True,
    spot_threshold: float = SPOT_THRESHOLD,
    center_hole: bool = False,
    ellipse: bool = False,
) -> None:
    """
    Process all JPEG images in `directory`.

    --compare mode: only process images that already have a .oln, and print
    detected values alongside existing values for accuracy checking.
    """
    images = sorted(
        p for p in directory.iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg") and p.is_file()
    )

    if not images:
        print(f"No JPEG images found in {directory}")
        return

    if compare:
        images = [p for p in images if p.with_suffix(".oln").exists()]
        if not images:
            print(f"No images with matching .oln files found in {directory}")
            return
        print(f"Comparing detection against {len(images)} existing .oln file(s)")
    else:
        print(f"Found {len(images)} image(s) in {directory}")

    prev_circle: Optional[tuple[float, float, float]] = None
    prev_spots: list = []
    processed = skipped = failed = 0
    all_results: list[tuple[Path, Detection]] = []

    for img_path in images:
        oln_path = img_path.with_suffix(".oln")

        if oln_path.exists() and not force and not compare:
            existing = load_oln_circle(oln_path)
            if existing:
                prev_circle = existing
            prev_spots = load_oln_regions(oln_path)
            print(f"  {img_path.name}: skipped (already has .oln)")
            skipped += 1
            continue

        print(f"  {img_path.name}: detecting...", end="", flush=True)

        result = detect_mirror(
            img_path,
            scale=scale,
            threshold=threshold,
            prev_circle=prev_circle,
            jump_warn=jump_warn,
            find_spots=find_spots,
            spot_threshold=spot_threshold,
            prev_spots=prev_spots,
            center_hole=center_hole,
            ellipse=ellipse,
        )

        if result is None:
            print(" FAILED")
            failed += 1
            continue

        det = result

        if compare:
            existing = load_oln_circle(oln_path)
            if existing:
                ex, ey, er = existing
                d_center = np.hypot(det.cx - ex, det.cy - ey)
                d_radius = abs(det.radius - er)
                existing_regions = load_oln_regions(oln_path)
                print(
                    f"{format_detection(det)} | "
                    f"existing cx={ex:.1f} cy={ey:.1f} r={er:.1f} | "
                    f"Δcenter={d_center:.1f}px Δr={d_radius:.1f}px"
                    f" | spots {len(det.regions)} vs {len(existing_regions)} curated"
                )
            else:
                print(format_detection(det))
            prev_circle = (det.cx, det.cy, det.radius)
            prev_spots = det.regions
            processed += 1
            continue

        tag = " [dry-run]" if dry_run else ""
        print(f"{format_detection(det)}{tag}")

        if not dry_run:
            write_detection(oln_path, det)

        prev_circle = (det.cx, det.cy, det.radius)
        prev_spots = det.regions
        all_results.append((img_path, det))
        processed += 1

    if re_look and all_results:
        print("\n--- Re-look (second pass) ---")
        _second_pass(all_results, scale=scale, dry_run=dry_run, ellipse=ellipse)

    if compare:
        print(f"\nCompared: {processed} image(s), {failed} failed")
    else:
        print(
            f"\nDone: {processed} written, {skipped} skipped, {failed} failed"
            + (" (dry-run — nothing written)" if dry_run else "")
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Auto-detect mirror aperture in Bath interferogram images "
            "and write DFTFringe .oln files."
        )
    )
    parser.add_argument(
        "directory",
        help="Directory containing JPEG interferogram images",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing .oln files",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Detect without writing files",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare detection against existing .oln files (for testing/tuning)",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=20,
        metavar="N",
        help="Brightness threshold for outer-envelope detection 0-255 (default: 20)",
    )
    parser.add_argument(
        "--scale",
        type=int,
        default=4,
        metavar="N",
        help="Downsample factor for detection (default: 4 = quarter resolution)",
    )
    parser.add_argument(
        "--jump-warn",
        type=float,
        default=50.0,
        metavar="N",
        help="Warn if circle moves > N pixels between frames (default: 50)",
    )
    parser.add_argument(
        "--re-look",
        action="store_true",
        help=(
            "Second pass: use session consensus from high-fringe images to "
            "re-anchor detections that differ from consensus by 20–80 px"
        ),
    )
    parser.add_argument(
        "--no-spots",
        action="store_true",
        help=(
            "Disable detection of bright internal-reflection spots "
            "(spot detection is on by default)"
        ),
    )
    parser.add_argument(
        "--spot-threshold",
        type=float,
        default=SPOT_THRESHOLD,
        metavar="F",
        help=(
            "Brightness excess over local background, as a fraction, to flag a "
            f"bright spot (default: {SPOT_THRESHOLD}; lower = more sensitive)"
        ),
    )
    parser.add_argument(
        "--center-hole",
        action="store_true",
        help=(
            "Mirror has a central hole: detect it and write it as the .oln "
            "inside outline"
        ),
    )
    parser.add_argument(
        "--ellipse",
        action="store_true",
        help=(
            "Fit an axis-aligned ellipse instead of a circle "
            "(radius_x and radius_y may differ)"
        ),
    )
    args = parser.parse_args()

    directory = Path(args.directory)
    if not directory.is_dir():
        print(f"ERROR: {directory} is not a directory", file=sys.stderr)
        sys.exit(1)

    process_directory(
        directory,
        force=args.force,
        dry_run=args.dry_run,
        compare=args.compare,
        scale=args.scale,
        threshold=args.threshold,
        jump_warn=args.jump_warn,
        re_look=args.re_look,
        find_spots=not args.no_spots,
        spot_threshold=args.spot_threshold,
        center_hole=args.center_hole,
        ellipse=args.ellipse,
    )


if __name__ == "__main__":
    main()
