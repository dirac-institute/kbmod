#ifndef IMAGE_UTILS_CPP_H_
#define IMAGE_UTILS_CPP_H_

#include <Eigen/Core>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "common.h"

namespace search {

using Image = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using ImageI = Eigen::Matrix<int, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using ImageRef = Eigen::Ref<Image>;
using ImageIRef = Eigen::Ref<Image>;

// Counters and stage timings for the CPU psi/phi preparation. The clock is read only at stage
// boundaries (never inside a pixel or PSF-tap loop). The per-stage totals are summed over the
// worker threads of the most recent build, so with N workers they can exceed the wall time.
struct PsiPhiBuildStats {
    std::atomic<uint64_t> builds{0};       // Completed calls of fill_psi_phi_array_from_image_arrays.
    std::atomic<int64_t> pointwise_ns{0};  // sci/var and 1/var construction (most recent build).
    std::atomic<int64_t> convolve_ns{0};   // PSF convolution (most recent build).
    double last_generate_wall_s = 0.0;     // Wall time to generate every psi and phi image.
    double last_pack_wall_s = 0.0;         // Wall time to pack (and encode) them into one array.
    int last_threads = 1;                  // Workers used by the most recent build.
    std::atomic<int> build_threads{0};     // Requested workers; 0 = not set (see psi_phi_build_threads).
};
inline PsiPhiBuildStats& psi_phi_build_stats() {
    static PsiPhiBuildStats stats;
    return stats;
}
// The number of CPU workers used to prepare psi/phi. The default is 1 (the serial path).
// It can be set with set_psi_phi_build_threads() or the KBMOD_PSI_PHI_THREADS environment variable.
int psi_phi_build_threads();
void set_psi_phi_build_threads(int num_threads);

inline int64_t psi_phi_clock_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
}

// Functions for convolution.
Image convolve_image_cpu(Image& img, Image& psf);
Image convolve_image_gpu(Image& img, Image& psf);
// allow_gpu=false forces the CPU kernel even when a GPU is present. The GPU path costs a
// full round trip (alloc, H2D, launch, D2H, free) per call, which dominates for small
// images: measured ~11 ms vs ~1.2 us at 5x17. Defaults preserve existing behaviour.
Image convolve_image(Image& img, Image& psf, bool allow_gpu = true);
Image square_psf_values(Image& given_psf);

// Functions for psi and phi generation.
Image generate_psi(Image& sci, Image& var, Image& psf, bool allow_gpu = true);
Image generate_phi(Image& var, Image& psf, bool allow_gpu = true);

} /* namespace search */

#endif /* IMAGE_UTILS_CPP_H_ */
