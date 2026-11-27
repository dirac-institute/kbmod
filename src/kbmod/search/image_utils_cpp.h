#ifndef IMAGE_UTILS_CPP_H_
#define IMAGE_UTILS_CPP_H_

#include <Eigen/Core>
#include <stdexcept>
#include <vector>

#include "common.h"

namespace search {

using Image = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using ImageI = Eigen::Matrix<int, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using ImageRef = Eigen::Ref<Image>;
using ImageIRef = Eigen::Ref<Image>;

// Functions for convolution.
Image convolve_image_cpu(Image& img, Image& psf);
Image convolve_image_gpu(Image& img, Image& psf);
// allow_gpu=false forces the CPU kernel even when a GPU is present. The GPU path costs a
// full round trip (alloc, H2D, launch, D2H, free) per call, which dominates for small
// images: measured ~11 ms vs ~1.2 us at 5x17. Defaults preserve existing behaviour.
Image convolve_image(Image& img, Image& psf, bool allow_gpu = true);
Image square_psf_values(Image& given_psf);

// Which implementation convolve_image_cpu uses for interior pixels. "auto" picks the widest
// kernel the running CPU supports (AVX-512, then AVX2) and falls back to the scalar loop.
// Border pixels, row tails and non-square PSFs always use the scalar reference loop.
// Set with set_convolve_simd() or the KBMOD_CONVOLVE_SIMD environment variable
// ("auto", "scalar", "avx2", "avx512"). Every kernel produces the same bits as the scalar loop.
void set_convolve_simd(const std::string& mode);
std::string get_convolve_simd();  // The kernel in use: "scalar", "avx2" or "avx512".
int get_convolve_simd_lanes();    // Output pixels per SIMD register for that kernel (1, 8 or 16).

// Functions for psi and phi generation.
Image generate_psi(Image& sci, Image& var, Image& psf, bool allow_gpu = true);
Image generate_phi(Image& var, Image& psf, bool allow_gpu = true);

} /* namespace search */

#endif /* IMAGE_UTILS_CPP_H_ */
