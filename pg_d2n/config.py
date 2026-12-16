"""Scene presets, training targets and renderer parameters."""

PRESETS = {
    "shared": {
        "scene_mode": 1, "g": 2,
        "dark": "weights/shared/dark.pth",
        "halo": "weights/shared/halo.pth",
    },
    "city": {
        "scene_mode": 2, "g": 3,
        "dark": "weights/city/dark.pth",
        "halo": "weights/city/halo.pth",
    },
    "highway": {
        "scene_mode": 3, "g": 2,
        "dark": "weights/highway/dark.pth",
        "halo": "weights/highway/halo.pth",
    },
    "residential": {
        "scene_mode": 4, "g": 1,
        "dark": "weights/residential/dark.pth",
        "halo": "weights/residential/halo.pth",
    },
}

SCENE_MODE_DICT = {
    1: "ALL",
    2: "City Street",
    3: "Highway",
    4: "Residential"
}

# Frozen 2026-10-21 shared generator (v2). Only g=2 was defined.
SHARED_RENDER = {
    "dark": {
        "kappa": 2.433333333333333,
        "g_max": 2.1,
        "e_target": 0.4066666666666667,
        "gamma_ceil": 3.5,
        "g_clamp_max": 3.0,
        "g_phy_scale": 1.6666666666666667,
        "gamma_divisor": 6.0,
        "s_suppress_scale": 0.6,
        "s_boost_scale": 0.3,
        "k_env_ranges": [None, [0.54, 0.6233333333333333], None, None],
    },
    "halo": {
        "energy_scale_coef": 0.02,
        "energy_threshold": 0.45,
        "flare_count_max": 3,
        "burst_threshold": 0.6833333333333332,
        "glow_radius_scale": 53.333333333333336,
        "flare_intensity_scale": 0.3,
        "light_compensation_ratio": 0.6333333333333333,
    },
}

# ALL supplies the original training losses. Shared inference uses SHARED_RENDER.
# dark: training targets (theta) and rendering. halo: loss weights (w_) and rendering.
SCENE_CONFIGS = {
    "ALL": {
        "dark": {

            "theta_flat_range":   (0.55, 0.70),
            "theta_nature_range": (0.75, 0.90),
            "theta_dist_range":   (0.10, 0.25),

            "k_env_ranges": [
                (0.65, 0.75),
                (0.52, 0.62),
                (0.40, 0.50),
                (0.27, 0.37),
            ],

            "kappa":           2.5,
            "g_max":           2.0,
            "e_target":        0.4,
            "gamma_ceil":      3.5,
            "g_clamp_max":     3.0,
            "g_phy_scale":     5.0 / 3.0,
            "gamma_divisor":   6.0,

            "s_suppress_scale": 0.6,
            "s_boost_scale":    0.3,
        },
        "halo": {
            "w_emit": 25.0,
            "w_suppress": 20.0,
            "w_compact": 50.0,
            "w_sparse": 8.0,
            "energy_scale_coef": 0.02,
            "energy_threshold": 0.45,
            "flare_count_max": 3,
            "burst_threshold": 0.70,
            "glow_radius_scale": 50,
            "flare_intensity_scale": 0.3,
            "light_compensation_ratio": 0.6,
        },
    },
    "City Street": {
        "dark": {

            "theta_flat_range":   (0.55, 0.70),
            "theta_nature_range": (0.72, 0.87),
            "theta_dist_range":   (0.10, 0.20),

            "k_env_ranges": [
                (0.75, 0.85),
                (0.65, 0.70),
                (0.55, 0.60),
                (0.45, 0.50),
            ],

            "kappa":           2.0,
            "g_max":           1.8,
            "e_target":        0.45,
            "gamma_ceil":      3.0,
            "g_clamp_max":     3.0,
            "g_phy_scale":     5.0 / 3.0,
            "gamma_divisor":   6.0,

            "s_suppress_scale": 0.5,
            "s_boost_scale":    0.35,
        },
        "halo": {
            "w_emit": 25.0,
            "w_suppress": 20.0,
            "w_compact": 50.0,
            "w_sparse": 3.0,
            "energy_scale_coef": 0.025,
            "energy_threshold": 0.35,
            "flare_count_max": 5,
            "burst_threshold": 0.60,
            "glow_radius_scale": 30,
            "flare_intensity_scale": 0.3,
            "light_compensation_ratio": 0.8,
        },
    },
    "Highway": {
        "dark": {

            "theta_flat_range":   (0.65, 0.80),
            "theta_nature_range": (0.80, 0.95),
            "theta_dist_range":   (0.15, 0.30),

            "k_env_ranges": [
                (0.58, 0.68),
                (0.47, 0.57),
                (0.36, 0.46),
                (0.32, 0.42),
            ],

            "kappa":           3.0,
            "g_max":           2.5,
            "e_target":        0.35,
            "gamma_ceil":      4.0,
            "g_clamp_max":     3.0,
            "g_phy_scale":     5.0 / 3.0,
            "gamma_divisor":   6.0,

            "s_suppress_scale": 0.7,
            "s_boost_scale":    0.25,
        },
        "halo": {
            "w_emit": 25.0,
            "w_suppress": 20.0,
            "w_compact": 50.0,
            "w_sparse": 12.0,
            "energy_scale_coef": 0.015,
            "energy_threshold": 0.55,
            "flare_count_max": 3,
            "burst_threshold": 0.75,
            "glow_radius_scale": 80,
            "flare_intensity_scale": 0.3,
            "light_compensation_ratio": 0.4,
        },
    },
    "Residential": {
        "dark": {

            "theta_flat_range":   (0.55, 0.70),
            "theta_nature_range": (0.75, 0.90),
            "theta_dist_range":   (0.10, 0.25),

            "k_env_ranges": [
                (0.63, 0.73),
                (0.50, 0.60),
                (0.44, 0.54),
                (0.37, 0.47),
            ],

            "kappa":           2.3,
            "g_max":           2.0,
            "e_target":        0.42,
            "gamma_ceil":      3.5,
            "g_clamp_max":     3.0,
            "g_phy_scale":     5.0 / 3.0,
            "gamma_divisor":   6.0,

            "s_suppress_scale": 0.6,
            "s_boost_scale":    0.3,
        },
        "halo": {
            "w_emit": 25.0,
            "w_suppress": 20.0,
            "w_compact": 50.0,
            "w_sparse": 6.0,
            "energy_scale_coef": 0.02,
            "energy_threshold": 0.45,
            "flare_count_max": 3,
            "burst_threshold": 0.70,
            "glow_radius_scale": 50,
            "flare_intensity_scale": 0.3,
            "light_compensation_ratio": 0.7,
        },
    },
}
