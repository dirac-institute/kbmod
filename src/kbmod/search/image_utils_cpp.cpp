/* Helper functions for testing functions in the .cu files from Python. */

#include "image_utils_cpp.h"
#include "kernel_helpers.h"
#include "pydocs/image_utils_cpp_docs.h"

#include <atomic>
#include <cstdlib>
#include <limits>
#include <string>
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif

namespace search {

// -------------------------------------------------------
// --- Convolution Functions -----------------------------
// -------------------------------------------------------

#ifdef HAVE_CUDA
// Performs convolution between an image represented as an array of floats
// and a PSF on a GPU device.
extern "C" void deviceConvolve(float* source_img, float* result_img, int width, int height, float* psf_kernel,
                               int psf_radius);
#endif

// The convolution of one output pixel, exactly as the original nested loop computes it.
// Used for every pixel when no SIMD kernel is selected, and otherwise for the pixels the
// SIMD kernels do not cover (image borders, row tails).
static inline float convolve_pixel_reference(const Image& img, const Image& psf, const int psf_rad,
                                             const float psf_total, const int y, const int x,
                                             const uint64_t img_height, const uint64_t img_width) {
    // Pixels with invalid data (e.g. NO_DATA or NaN) do not change.
    if (!pixel_value_valid(img(y, x))) {
        return img(y, x);
    }

    float sum = 0.0;
    float psf_portion = 0.0;
    for (int j = -psf_rad; j <= psf_rad; j++) {
        for (int i = -psf_rad; i <= psf_rad; i++) {
            if ((x + i >= 0) && (x + i < img_width) && (y + j >= 0) && (y + j < img_height)) {
                float current_pixel = img(y + j, x + i);
                if (pixel_value_valid(current_pixel)) {
                    float current_psf = psf(j + psf_rad, i + psf_rad);
                    psf_portion += current_psf;
                    sum += current_pixel * current_psf;
                }
            }
        }  // for i
    }  // for j
    if (psf_portion == 0) {
        return NO_DATA;
    }
    return (sum * psf_total) / psf_portion;
}

// ---------------------------------------------------------------------------------------
// SIMD kernels for interior pixels (x86-64 only).
//
// Adjacent output pixels of one row are independent, so each SIMD lane holds one output
// pixel. Every lane visits the PSF taps in the original order (rows of the PSF, then
// columns) and keeps its own running sum and its own sum of valid PSF weights. A tap is
// added to a lane only if that lane's input pixel is finite, by selecting between the
// old and the new accumulator, so a skipped tap leaves the accumulator bits untouched
// exactly as the scalar "if" does. The multiply and the add are separate operations (the
// extension is built with -ffp-contract=off). The result is therefore bit-for-bit the
// scalar result, including the unchanged invalid centre pixels and NO_DATA where no
// valid weight was found.
//
// Several register-wide blocks are processed per iteration so that the adds of different
// blocks overlap in time; that changes nothing about the order of operations in a lane.
//
// Each kernel handles the pixels [x_begin, x) of row y in whole blocks and returns x, the
// first pixel it did not process. All taps of those pixels must be inside the image.
// ---------------------------------------------------------------------------------------
#if defined(__x86_64__) && defined(__GNUC__)
#define KBMOD_HAVE_X86_SIMD 1

#define KBMOD_AVX2_BLOCK(BLOCKS)                                                                           \
    {                                                                                                      \
        __m256 sum[BLOCKS];                                                                                \
        __m256 portion[BLOCKS];                                                                            \
        for (int u = 0; u < BLOCKS; ++u) {                                                                 \
            sum[u] = _mm256_setzero_ps();                                                                  \
            portion[u] = _mm256_setzero_ps();                                                              \
        }                                                                                                  \
        for (int j = 0; j < psf_dim; ++j) {                                                                \
            const float* in_row = img + (y - psf_rad + j) * width + (x - psf_rad);                         \
            const float* psf_row = psf + j * psf_cols;                                                     \
            for (int i = 0; i < psf_dim; ++i) {                                                            \
                const __m256 weight = _mm256_broadcast_ss(psf_row + i);                                    \
                for (int u = 0; u < BLOCKS; ++u) {                                                         \
                    const __m256 pixel = _mm256_loadu_ps(in_row + i + 8 * u);                              \
                    const __m256 valid = _mm256_cmp_ps(_mm256_and_ps(pixel, abs_mask), inf, _CMP_LT_OQ);   \
                    portion[u] = _mm256_blendv_ps(portion[u], _mm256_add_ps(portion[u], weight), valid);   \
                    sum[u] = _mm256_blendv_ps(sum[u], _mm256_add_ps(sum[u], _mm256_mul_ps(pixel, weight)), \
                                              valid);                                                      \
                }                                                                                          \
            }                                                                                              \
        }                                                                                                  \
        for (int u = 0; u < BLOCKS; ++u) {                                                                 \
            const __m256 centre = _mm256_loadu_ps(img + y * width + x + 8 * u);                            \
            const __m256 centre_valid = _mm256_cmp_ps(_mm256_and_ps(centre, abs_mask), inf, _CMP_LT_OQ);   \
            __m256 value = _mm256_div_ps(_mm256_mul_ps(sum[u], total), portion[u]);                        \
            value = _mm256_blendv_ps(value, no_data, _mm256_cmp_ps(portion[u], zero, _CMP_EQ_OQ));         \
            value = _mm256_blendv_ps(centre, value, centre_valid);                                         \
            _mm256_storeu_ps(out + y * width + x + 8 * u, value);                                          \
        }                                                                                                  \
    }

__attribute__((target("avx2"))) static int64_t convolve_row_avx2(const float* img, float* out,
                                                                 const int64_t width, const int64_t y,
                                                                 const float* psf, const int64_t psf_cols,
                                                                 const int psf_rad, const float psf_total,
                                                                 const int64_t x_begin, const int64_t x_end) {
    const int psf_dim = 2 * psf_rad + 1;
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 inf = _mm256_set1_ps(std::numeric_limits<float>::infinity());
    const __m256 total = _mm256_set1_ps(psf_total);
    const __m256 no_data = _mm256_set1_ps(NO_DATA);
    const __m256 zero = _mm256_setzero_ps();

    int64_t x = x_begin;
    for (; x + 32 <= x_end; x += 32) KBMOD_AVX2_BLOCK(4)
    for (; x + 8 <= x_end; x += 8) KBMOD_AVX2_BLOCK(1)
    return x;
}

#define KBMOD_AVX512_BLOCK(BLOCKS)                                                                        \
    {                                                                                                     \
        __m512 sum[BLOCKS];                                                                               \
        __m512 portion[BLOCKS];                                                                           \
        for (int u = 0; u < BLOCKS; ++u) {                                                                \
            sum[u] = _mm512_setzero_ps();                                                                 \
            portion[u] = _mm512_setzero_ps();                                                             \
        }                                                                                                 \
        for (int j = 0; j < psf_dim; ++j) {                                                               \
            const float* in_row = img + (y - psf_rad + j) * width + (x - psf_rad);                        \
            const float* psf_row = psf + j * psf_cols;                                                    \
            for (int i = 0; i < psf_dim; ++i) {                                                           \
                const __m512 weight = _mm512_set1_ps(psf_row[i]);                                         \
                for (int u = 0; u < BLOCKS; ++u) {                                                        \
                    const __m512 pixel = _mm512_loadu_ps(in_row + i + 16 * u);                            \
                    const __mmask16 valid = _mm512_cmp_ps_mask(_mm512_abs_ps(pixel), inf, _CMP_LT_OQ);    \
                    portion[u] = _mm512_mask_add_ps(portion[u], valid, portion[u], weight);               \
                    sum[u] = _mm512_mask_add_ps(sum[u], valid, sum[u], _mm512_mul_ps(pixel, weight));     \
                }                                                                                         \
            }                                                                                             \
        }                                                                                                 \
        for (int u = 0; u < BLOCKS; ++u) {                                                                \
            const __m512 centre = _mm512_loadu_ps(img + y * width + x + 16 * u);                          \
            const __mmask16 centre_valid = _mm512_cmp_ps_mask(_mm512_abs_ps(centre), inf, _CMP_LT_OQ);    \
            __m512 value = _mm512_div_ps(_mm512_mul_ps(sum[u], total), portion[u]);                       \
            value = _mm512_mask_mov_ps(value, _mm512_cmp_ps_mask(portion[u], zero, _CMP_EQ_OQ), no_data); \
            value = _mm512_mask_mov_ps(centre, centre_valid, value);                                      \
            _mm512_storeu_ps(out + y * width + x + 16 * u, value);                                        \
        }                                                                                                 \
    }

__attribute__((target("avx512f"))) static int64_t convolve_row_avx512(
        const float* img, float* out, const int64_t width, const int64_t y, const float* psf,
        const int64_t psf_cols, const int psf_rad, const float psf_total, const int64_t x_begin,
        const int64_t x_end) {
    const int psf_dim = 2 * psf_rad + 1;
    const __m512 inf = _mm512_set1_ps(std::numeric_limits<float>::infinity());
    const __m512 total = _mm512_set1_ps(psf_total);
    const __m512 no_data = _mm512_set1_ps(NO_DATA);
    const __m512 zero = _mm512_setzero_ps();

    int64_t x = x_begin;
    for (; x + 64 <= x_end; x += 64) KBMOD_AVX512_BLOCK(4)
    for (; x + 16 <= x_end; x += 16) KBMOD_AVX512_BLOCK(1)
    return x;
}
#undef KBMOD_AVX2_BLOCK
#undef KBMOD_AVX512_BLOCK
#endif /* x86-64 SIMD */

// The requested kernel: -1 = not set (use KBMOD_CONVOLVE_SIMD or "auto"), 0 = scalar,
// 1 = auto, 2 = avx2, 3 = avx512.
static std::atomic<int>& convolve_simd_request() {
    static std::atomic<int> request{-1};
    return request;
}

static int parse_convolve_simd_mode(const std::string& mode) {
    if (mode == "scalar" || mode == "off") return 0;
    if (mode == "auto") return 1;
    if (mode == "avx2") return 2;
    if (mode == "avx512") return 3;
    throw std::runtime_error("Unknown convolution SIMD mode '" + mode +
                             "'. Use auto, scalar, avx2 or avx512.");
}

static bool convolve_cpu_supports(const int kernel) {
#ifdef KBMOD_HAVE_X86_SIMD
    if (kernel == 2) return __builtin_cpu_supports("avx2");
    if (kernel == 3) return __builtin_cpu_supports("avx512f");
#endif
    return kernel == 0;
}

// The kernel to use now: 0 = scalar, 2 = avx2, 3 = avx512.
static int convolve_simd_kernel() {
    int request = convolve_simd_request().load();
    if (request < 0) {
        const char* env = std::getenv("KBMOD_CONVOLVE_SIMD");
        request = (env != nullptr) ? parse_convolve_simd_mode(env) : 1;
    }
    if (request == 1) {
        if (convolve_cpu_supports(3)) return 3;
        if (convolve_cpu_supports(2)) return 2;
        return 0;
    }
    if (!convolve_cpu_supports(request)) {
        throw std::runtime_error("The requested convolution SIMD kernel is not supported by this CPU.");
    }
    return request;
}

void set_convolve_simd(const std::string& mode) {
    const int request = parse_convolve_simd_mode(mode);
    if (request >= 2 && !convolve_cpu_supports(request)) {
        throw std::runtime_error("This CPU does not support the '" + mode + "' convolution kernel.");
    }
    convolve_simd_request() = request;
}

std::string get_convolve_simd() {
    const int kernel = convolve_simd_kernel();
    return (kernel == 3) ? "avx512" : ((kernel == 2) ? "avx2" : "scalar");
}

int get_convolve_simd_lanes() {
    const int kernel = convolve_simd_kernel();
    return (kernel == 3) ? 16 : ((kernel == 2) ? 8 : 1);
}

Image convolve_image_cpu(Image& img, Image& psf) {
    const uint64_t img_height = img.rows();
    const uint64_t img_width = img.cols();
    Image result = Image::Zero(img_height, img_width);

    const int psf_num_rows = psf.rows();
    const int psf_num_cols = psf.cols();
    const int psf_rad = (int)((psf_num_rows - 1) / 2);

    // Compute the sum of the PSF.
    float psf_total = 0.0;
    for (int r = 0; r < psf_num_rows; ++r) {
        for (int c = 0; c < psf_num_cols; ++c) {
            psf_total += psf(r, c);
        }
    }

    // The SIMD kernels cover interior pixels of a square, odd-sized PSF. Everything else
    // (and everything when the kernel is "scalar") goes through the reference loop.
    int kernel = convolve_simd_kernel();
    if (psf_num_rows != psf_num_cols || psf_num_rows != 2 * psf_rad + 1) kernel = 0;
    const int64_t height = static_cast<int64_t>(img_height);
    const int64_t width = static_cast<int64_t>(img_width);

    // Do the convolution using nested loops.
    for (int y = 0; y < img_height; ++y) {
        // [simd_begin, simd_end) is the part of this row done by a SIMD kernel.
        int64_t simd_begin = 0;
        int64_t simd_end = 0;
#ifdef KBMOD_HAVE_X86_SIMD
        if (kernel != 0 && y >= psf_rad && y < height - psf_rad && width > 2 * psf_rad) {
            simd_begin = psf_rad;
            if (kernel == 3) {
                simd_end = convolve_row_avx512(img.data(), result.data(), width, y, psf.data(), psf_num_cols,
                                               psf_rad, psf_total, psf_rad, width - psf_rad);
            } else {
                simd_end = convolve_row_avx2(img.data(), result.data(), width, y, psf.data(), psf_num_cols,
                                             psf_rad, psf_total, psf_rad, width - psf_rad);
            }
        }
#endif
        for (int x = 0; x < simd_begin; ++x) {
            result(y, x) =
                    convolve_pixel_reference(img, psf, psf_rad, psf_total, y, x, img_height, img_width);
        }
        for (int x = (int)simd_end; x < img_width; ++x) {
            result(y, x) =
                    convolve_pixel_reference(img, psf, psf_rad, psf_total, y, x, img_height, img_width);
        }
    }  // for y
    return result;
}

Image convolve_image_gpu(Image& img, Image& psf) {
    if (!has_gpu()) {
        throw std::runtime_error("Unable to perform convolve_image_gpu() without GPU.");
    }

    const uint64_t img_height = img.rows();
    const uint64_t img_width = img.cols();
    Image result = Image::Zero(img_height, img_width);

    // Extract the PSF kernel into a flat array. There is probably a better
    // way to do this via the Eigen library.
    int num_rows = psf.rows();
    int num_cols = psf.cols();
    int radius = (num_rows - 1) / 2;

    std::vector<float> psf_vals(num_rows * num_cols);
    int idx = 0;
    for (int r = 0; r < num_rows; ++r) {
        for (int c = 0; c < num_cols; ++c) {
            psf_vals[idx] = psf(r, c);
            ++idx;
        }
    }

    // We need to guard this will a flag during compilation since
    // it calls CUDA compiled code.
#ifdef HAVE_CUDA
    deviceConvolve(img.data(), result.data(), img_width, img_height, psf_vals.data(), radius);
#endif

    return result;
}

Image convolve_image(Image& image, Image& psf, bool allow_gpu) {
    if (allow_gpu && has_gpu()) {
        return convolve_image_gpu(image, psf);
    }
    return convolve_image_cpu(image, psf);
}

Image square_psf_values(Image& given_psf) {
    // Make a copy of the PSF.
    Image psf_sq = given_psf;

    for (int r = 0; r < given_psf.rows(); ++r) {
        for (int c = 0; c < given_psf.cols(); ++c) {
            psf_sq(r, c) = given_psf(r, c) * given_psf(r, c);
        }
    }
    return psf_sq;
}

// -------------------------------------------------------
// --- Functions for Psi and Phi Generation --------------
// -------------------------------------------------------

Image generate_psi(Image& sci, Image& var, Image& psf, bool allow_gpu) {
    const uint64_t height = sci.rows();
    const uint64_t width = sci.cols();
    const uint64_t num_pixels = height * width;
    if ((height != var.rows()) || (width != var.cols())) {
        throw std::runtime_error("Science and Variance images must be the same dimensions.  Sci = (" +
                                 std::to_string(sci.rows()) + "," + std::to_string(sci.cols()) + "), Var = (" +
                                 std::to_string(var.rows()) + "," + std::to_string(var.cols()) + ").");
    }

    Image result = Image::Zero(height, width);
    float* result_arr = result.data();
    float* sci_array = sci.data();
    float* var_array = var.data();

    // Set each of the result pixels.
    for (uint64_t p = 0; p < num_pixels; ++p) {
        float var_pix = var_array[p];
        if (std::isfinite(var_pix) && var_pix != 0.0 && std::isfinite(sci_array[p])) {
            result_arr[p] = sci_array[p] / var_pix;
        } else {
            result_arr[p] = NO_DATA;
        }
    }

    // Convolve with the PSF.
    return convolve_image(result, psf, allow_gpu);
}

Image generate_phi(Image& var, Image& psf, bool allow_gpu) {
    const uint64_t height = var.rows();
    const uint64_t width = var.cols();
    const uint64_t num_pixels = height * width;

    Image result = Image::Zero(height, width);
    float* result_arr = result.data();
    float* var_array = var.data();

    // Set each of the result pixels.
    for (uint64_t p = 0; p < num_pixels; ++p) {
        float var_pix = var_array[p];
        if (std::isfinite(var_pix) && var_pix != 0.0) {
            result_arr[p] = 1.0 / var_pix;
        } else {
            result_arr[p] = NO_DATA;
        }
    }

    // Convolve with the PSF squared.
    Image psfsq = square_psf_values(psf);  // Copy
    return convolve_image(result, psfsq, allow_gpu);
}

#ifdef Py_PYTHON_H
static void image_utils_cpp(py::module& m) {
    m.def("convolve_image_cpu", &search::convolve_image_cpu, py::arg("image").noconvert(true),
          py::arg("psf").noconvert(true), pydocs::DOC_image_utils_cpp_convolve_cpu);
    m.def("convolve_image_gpu", &search::convolve_image_gpu, py::arg("image").noconvert(true),
          py::arg("psf").noconvert(true), pydocs::DOC_image_utils_cpp_convolve_gpu);
    m.def("convolve_image", &search::convolve_image, py::arg("image").noconvert(true),
          py::arg("psf").noconvert(true), py::arg("allow_gpu") = true,
          pydocs::DOC_image_utils_cpp_convolve);
    m.def("square_psf_values", &search::square_psf_values, py::arg("given_psf").noconvert(true),
          pydocs::DOC_image_utils_square_psf_values);
    m.def("generate_psi", &search::generate_psi, py::arg("sci").noconvert(true),
          py::arg("var").noconvert(true), py::arg("psf").noconvert(true),
          py::arg("allow_gpu") = true, pydocs::DOC_image_utils_generate_psi);
    m.def("generate_phi", &search::generate_phi, py::arg("var").noconvert(true),
          py::arg("psf").noconvert(true), py::arg("allow_gpu") = true,
          pydocs::DOC_image_utils_generate_phi);
    m.def("set_convolve_simd", &search::set_convolve_simd, py::arg("mode"),
          pydocs::DOC_image_utils_set_convolve_simd);
    m.def("get_convolve_simd", &search::get_convolve_simd, pydocs::DOC_image_utils_get_convolve_simd);
    m.def("get_convolve_simd_lanes", &search::get_convolve_simd_lanes,
          pydocs::DOC_image_utils_get_convolve_simd_lanes);
}
#endif /* Py_PYTHON_H */

} /* namespace search */
