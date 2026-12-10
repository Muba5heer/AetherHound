// dsp_fast.cpp - High-performance C++17 DSP matrix math for AetherHound.
//
// Accelerates hot-path spectrogram operations:
//   1. Log-power dB conversion & [0, 1] normalization
//   2. 2D waterfall bin-wise max-pooling
//   3. Complex magnitude-squared computation
//   4. Spectral noise-floor suppression

#include <algorithm>
#include <cmath>
#include <cstdint>

#if defined(_WIN32)
  #define AETHER_API extern "C" __declspec(dllexport)
#else
  #define AETHER_API extern "C" __attribute__((visibility("default")))
#endif

AETHER_API void aether_log_db_normalize(
    const float* mag_sq,
    float* out_norm,
    int32_t n_vecs,
    int32_t n_fft,
    float db_min,
    float db_inv_span
) {
    if (!mag_sq || !out_norm || n_vecs <= 0 || n_fft <= 0) {
        return;
    }
    const int64_t total = static_cast<int64_t>(n_vecs) * static_cast<int64_t>(n_fft);
    constexpr float kMinPower = 1e-12f;
    for (int64_t i = 0; i < total; ++i) {
        const float p = mag_sq[i] > kMinPower ? mag_sq[i] : kMinPower;
        const float db = 10.0f * std::log10(p);
        const float v = (db - db_min) * db_inv_span;
        out_norm[i] = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
    }
}

AETHER_API void aether_downsample_max_2d(
    const float* matrix,
    float* out,
    int32_t rows,
    int32_t n_bins,
    int32_t target_cols
) {
    if (!matrix || !out || rows <= 0 || n_bins <= 0 || target_cols <= 0) {
        return;
    }
    for (int32_t c = 0; c < target_cols; ++c) {
        int32_t lo = static_cast<int32_t>(
            (static_cast<int64_t>(c) * n_bins) / target_cols
        );
        int32_t hi = static_cast<int32_t>(
            (static_cast<int64_t>(c + 1) * n_bins) / target_cols
        );
        if (hi <= lo) {
            hi = std::min(n_bins, lo + 1);
        }
        for (int32_t r = 0; r < rows; ++r) {
            const float* row_ptr = matrix + static_cast<int64_t>(r) * n_bins;
            float best = row_ptr[lo];
            for (int32_t b = lo + 1; b < hi; ++b) {
                if (row_ptr[b] > best) {
                    best = row_ptr[b];
                }
            }
            out[static_cast<int64_t>(r) * target_cols + c] = best;
        }
    }
}

AETHER_API void aether_compute_psd_mag2(
    const float* re,
    const float* im,
    float* out_mag2,
    int32_t n
) {
    if (!re || !im || !out_mag2 || n <= 0) {
        return;
    }
    for (int32_t i = 0; i < n; ++i) {
        out_mag2[i] = re[i] * re[i] + im[i] * im[i];
    }
}

AETHER_API void aether_subtract_noise_floor(
    const float* frame,
    const float* floor_ema,
    float* out,
    int32_t n,
    float floor_weight
) {
    if (!frame || !floor_ema || !out || n <= 0) {
        return;
    }
    for (int32_t i = 0; i < n; ++i) {
        const float diff = frame[i] - floor_weight * floor_ema[i];
        out[i] = diff > 0.0f ? diff : 0.0f;
    }
}
