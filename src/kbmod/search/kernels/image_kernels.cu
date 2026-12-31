/*
 * image_kernels.cu
 *
 * Created on: October 10, 2022
 * (Split from kernels.cu)
 */

#ifndef IMAGE_KERNELS_CU_
#define IMAGE_KERNELS_CU_

#include <stdio.h>
#include <float.h>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "../common.h"
#include "../gpu_array.h"

namespace search {

// This is defined in kernels.cu.
__host__ __device__ bool device_pixel_valid(float value);

namespace {

constexpr int CONV_TILE_W = 32;
constexpr int CONV_TILE_H = 32;
constexpr int CONV_BLOCK_Y = 8;  // 32x8 = 256 threads/block; each thread computes 4 output rows.
constexpr int CONV_ROWS_PER_THREAD = CONV_TILE_H / CONV_BLOCK_Y;
constexpr int MAX_CONST_PSF_DIM = 2 * MAX_KERNEL_RADIUS + 1;
constexpr int MAX_CONST_PSF_SIZE = MAX_CONST_PSF_DIM * MAX_CONST_PSF_DIM;

// Constant-memory cache for PSF weights when psf_radius <= MAX_KERNEL_RADIUS.
__constant__ float c_psf[MAX_CONST_PSF_SIZE];

// Persistent per-process device workspace to avoid per-image cudaMalloc/cudaFree overhead
// across repeated convolution calls (e.g. psi/phi generation over an image stack).
// Intentionally allocated as a leaked singleton so CUDA teardown at process exit cannot
// race with a static destructor.
struct ConvolveWorkspace {
    std::mutex mu;
    int device_id = -1;
    cudaStream_t stream = nullptr;
    float *d_src = nullptr;
    float *d_dst = nullptr;
    float *d_psf = nullptr;
    uint64_t cap_pixels = 0;
    int cap_psf = 0;

    void reset_for_device(int new_device) {
        if (device_id >= 0 && device_id != new_device) {
            int saved = new_device;
            if (cudaSetDevice(device_id) == cudaSuccess) {
                if (d_src != nullptr) cudaFree(d_src);
                if (d_dst != nullptr) cudaFree(d_dst);
                if (d_psf != nullptr) cudaFree(d_psf);
                if (stream != nullptr) cudaStreamDestroy(stream);
                cudaSetDevice(saved);
            }
            d_src = nullptr;
            d_dst = nullptr;
            d_psf = nullptr;
            stream = nullptr;
            cap_pixels = 0;
            cap_psf = 0;
        }
        device_id = new_device;
    }

    void ensure_capacity(uint64_t n_pixels, int psf_size, bool need_global_psf) {
        int curr_dev = 0;
        cudaError_t err = cudaGetDevice(&curr_dev);
        if (err != cudaSuccess) {
            throw std::runtime_error("Unable to query active CUDA device in deviceConvolve. Error code = " +
                                     std::to_string(err));
        }
        reset_for_device(curr_dev);

        if (stream == nullptr) {
            err = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
            if (err != cudaSuccess) {
                stream = nullptr;
                throw std::runtime_error("Unable to create CUDA stream in deviceConvolve. Error code = " +
                                         std::to_string(err));
            }
        }

        if (n_pixels > cap_pixels) {
            if (d_src != nullptr) {
                cudaFree(d_src);
                d_src = nullptr;
            }
            if (d_dst != nullptr) {
                cudaFree(d_dst);
                d_dst = nullptr;
            }
            cap_pixels = 0;

            const size_t bytes = static_cast<size_t>(n_pixels) * sizeof(float);
            err = cudaMalloc(reinterpret_cast<void **>(&d_src), bytes);
            if (err != cudaSuccess || d_src == nullptr) {
                d_src = nullptr;
                throw std::runtime_error("Unable to allocate GPU source image memory (" +
                                         std::to_string(n_pixels) +
                                         " floats). Error code = " + std::to_string(err));
            }
            err = cudaMalloc(reinterpret_cast<void **>(&d_dst), bytes);
            if (err != cudaSuccess || d_dst == nullptr) {
                cudaFree(d_src);
                d_src = nullptr;
                d_dst = nullptr;
                throw std::runtime_error("Unable to allocate GPU result image memory (" +
                                         std::to_string(n_pixels) +
                                         " floats). Error code = " + std::to_string(err));
            }
            cap_pixels = n_pixels;
        }

        if (need_global_psf && psf_size > cap_psf) {
            if (d_psf != nullptr) {
                cudaFree(d_psf);
                d_psf = nullptr;
            }
            cap_psf = 0;

            err = cudaMalloc(reinterpret_cast<void **>(&d_psf), sizeof(float) * static_cast<size_t>(psf_size));
            if (err != cudaSuccess || d_psf == nullptr) {
                d_psf = nullptr;
                throw std::runtime_error("Unable to allocate GPU PSF memory (" + std::to_string(psf_size) +
                                         " floats). Error code = " + std::to_string(err));
            }
            cap_psf = psf_size;
        }
    }
};

ConvolveWorkspace &get_convolve_workspace() {
    static ConvolveWorkspace *ws = new ConvolveWorkspace();
    return *ws;
}

/*
 * Shared-memory halo-tiled PSF autocorrelation kernel using constant-memory PSF weights
 * (psf_radius <= MAX_KERNEL_RADIUS). Each 32x8 block computes a 32x32 output tile.
 */
__global__ void __launch_bounds__(CONV_TILE_W * CONV_BLOCK_Y)
convolve_psf_tiled(int width, int height, const float *__restrict__ source_img,
                   float *__restrict__ result_img, int psf_radius, int psf_dim, float psf_sum) {
    extern __shared__ float s_tile[];
    __shared__ int tile_has_invalid;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * CONV_TILE_W + tx;
    const int num_threads = CONV_TILE_W * CONV_BLOCK_Y;

    const int tile_x0 = blockIdx.x * CONV_TILE_W;
    const int tile_y0 = blockIdx.y * CONV_TILE_H;
    const int sh_w = CONV_TILE_W + 2 * psf_radius;
    const int sh_h = CONV_TILE_H + 2 * psf_radius;
    const int sh_total = sh_w * sh_h;

    if (tid == 0) {
        tile_has_invalid = 0;
    }
    __syncthreads();

    // Cooperatively load tile + halo into shared memory. Out-of-bounds pixels are set to
    // NO_DATA (NaN) so the inner convolution loops need no boundary checks.
    int local_invalid = 0;
    for (int idx = tid; idx < sh_total; idx += num_threads) {
        const int sy = idx / sh_w;
        const int sx = idx - sy * sh_w;
        const int gx = tile_x0 + sx - psf_radius;
        const int gy = tile_y0 + sy - psf_radius;
        float val = NO_DATA;
        if (gx >= 0 && gx < width && gy >= 0 && gy < height) {
            val = source_img[static_cast<uint64_t>(gy) * static_cast<uint64_t>(width) +
                             static_cast<uint64_t>(gx)];
            if (!device_pixel_valid(val)) {
                local_invalid = 1;
            }
        } else {
            local_invalid = 1;
        }
        s_tile[idx] = val;
    }
    if (local_invalid) {
        atomicExch(&tile_has_invalid, 1);
    }
    __syncthreads();

    const int x = tile_x0 + tx;
    if (x >= width) return;

    // Fast path: all pixels in tile + halo are in-bounds and finite, so psf_portion == psf_sum.
    if (!tile_has_invalid) {
        float sum[CONV_ROWS_PER_THREAD];
#pragma unroll
        for (int r = 0; r < CONV_ROWS_PER_THREAD; ++r) {
            sum[r] = 0.0f;
        }

        const int row_stride = CONV_BLOCK_Y * sh_w;
        for (int j = 0; j < psf_dim; ++j) {
            const int row_base = (ty + j) * sh_w + tx;
            const int psf_row = j * psf_dim;
            for (int i = 0; i < psf_dim; ++i) {
                const float w = c_psf[psf_row + i];
#pragma unroll
                for (int r = 0; r < CONV_ROWS_PER_THREAD; ++r) {
                    sum[r] = fmaf(s_tile[row_base + r * row_stride + i], w, sum[r]);
                }
            }
        }

#pragma unroll
        for (int r = 0; r < CONV_ROWS_PER_THREAD; ++r) {
            const int y = tile_y0 + ty + r * CONV_BLOCK_Y;
            if (y < height) {
                const uint64_t out_idx =
                        static_cast<uint64_t>(y) * static_cast<uint64_t>(width) + static_cast<uint64_t>(x);
                result_img[out_idx] = (psf_sum != 0.0f) ? sum[r] : NO_DATA;
            }
        }
        return;
    }

    // General path: tile or halo contains masked/NaN/out-of-bounds pixels.
    float center[CONV_ROWS_PER_THREAD];
    bool valid_center[CONV_ROWS_PER_THREAD];
    bool any_valid = false;
#pragma unroll
    for (int r = 0; r < CONV_ROWS_PER_THREAD; ++r) {
        const int y = tile_y0 + ty + r * CONV_BLOCK_Y;
        if (y < height) {
            const float c = s_tile[(ty + r * CONV_BLOCK_Y + psf_radius) * sh_w + (tx + psf_radius)];
            center[r] = c;
            valid_center[r] = device_pixel_valid(c);
            any_valid = any_valid || valid_center[r];
        } else {
            center[r] = NO_DATA;
            valid_center[r] = false;
        }
    }

    float sum[CONV_ROWS_PER_THREAD];
    float psf_portion[CONV_ROWS_PER_THREAD];
#pragma unroll
    for (int r = 0; r < CONV_ROWS_PER_THREAD; ++r) {
        sum[r] = 0.0f;
        psf_portion[r] = 0.0f;
    }

    if (any_valid) {
        const int row_stride = CONV_BLOCK_Y * sh_w;
        for (int j = 0; j < psf_dim; ++j) {
            const int row_base = (ty + j) * sh_w + tx;
            const int psf_row = j * psf_dim;
            for (int i = 0; i < psf_dim; ++i) {
                const float w = c_psf[psf_row + i];
#pragma unroll
                for (int r = 0; r < CONV_ROWS_PER_THREAD; ++r) {
                    const float pix = s_tile[row_base + r * row_stride + i];
                    if (device_pixel_valid(pix)) {
                        psf_portion[r] += w;
                        sum[r] = fmaf(pix, w, sum[r]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < CONV_ROWS_PER_THREAD; ++r) {
        const int y = tile_y0 + ty + r * CONV_BLOCK_Y;
        if (y < height) {
            const uint64_t out_idx =
                    static_cast<uint64_t>(y) * static_cast<uint64_t>(width) + static_cast<uint64_t>(x);
            if (valid_center[r]) {
                result_img[out_idx] =
                        (psf_portion[r] != 0.0f) ? (sum[r] * psf_sum) / psf_portion[r] : NO_DATA;
            } else {
                // Leave masked and NaN pixels alone (these could be replaced here with zero)
                result_img[out_idx] = center[r];
            }
        }
    }
}

}  // namespace

/*
 * Device kernel that compute the autocorrelation of the PSF and the image.
 * Although we call this convolve (by astronomy conventions) autocorrelation is a
 * flipped version of standard convolution. Used as fallback for psf_radius > MAX_KERNEL_RADIUS.
 */
// Match the launch below so register use permits a full convolution block.
__global__ void __launch_bounds__(CONV_THREAD_DIM * CONV_THREAD_DIM)
convolve_psf(int width, int height, const float *__restrict__ source_img, float *__restrict__ result_img,
             const float *__restrict__ psf, int psf_radius, int psf_dim, float psf_sum) {
    // Find bounds of convolution area
    const int x = blockIdx.x * CONV_THREAD_DIM + threadIdx.x;
    const int y = blockIdx.y * CONV_THREAD_DIM + threadIdx.y;
    if (x < 0 || x > width - 1 || y < 0 || y > height - 1) return;
    const uint64_t result_index =
            static_cast<uint64_t>(y) * static_cast<uint64_t>(width) + static_cast<uint64_t>(x);
    const uint64_t total_img_pixels = static_cast<uint64_t>(height) * static_cast<uint64_t>(width);
    if (result_index >= total_img_pixels) {
        // This is an error condition that should never happen.
        return;
    }

    // Read kernel
    float sum = 0.0f;
    float psf_portion = 0.0f;
    float center = source_img[result_index];
    if (device_pixel_valid(center)) {
        for (int j = -psf_radius; j <= psf_radius; j++) {
            const int ny = y + j;
            if (ny < 0 || ny >= height) continue;
            const int64_t row_offset = static_cast<int64_t>(ny) * static_cast<int64_t>(width);
            const int psf_row = (j + psf_radius) * psf_dim;
            for (int i = -psf_radius; i <= psf_radius; i++) {
                const int nx = x + i;
                if (nx >= 0 && nx < width) {
                    float current_pix = source_img[row_offset + nx];
                    if (device_pixel_valid(current_pix)) {
                        float current_psf = psf[psf_row + (i + psf_radius)];
                        psf_portion += current_psf;
                        sum = fmaf(current_pix, current_psf, sum);
                    }
                }
            }
        }

        result_img[result_index] = (psf_portion != 0.0f) ? (sum * psf_sum) / psf_portion : NO_DATA;
    } else {
        // Leave masked and NaN pixels alone (these could be replaced here with zero)
        result_img[result_index] = center;  // NaN
    }
}

void launch_convolve_psf_device(const float *d_src, float *d_dst, const float *d_psf, int width, int height,
                                int psf_radius, float psf_sum, cudaStream_t stream) {
    const int psf_dim = 2 * psf_radius + 1;
    if (psf_radius <= static_cast<int>(MAX_KERNEL_RADIUS)) {
        dim3 blocks((width + CONV_TILE_W - 1) / CONV_TILE_W, (height + CONV_TILE_H - 1) / CONV_TILE_H);
        dim3 threads(CONV_TILE_W, CONV_BLOCK_Y);
        const size_t sh_bytes = static_cast<size_t>(CONV_TILE_W + 2 * psf_radius) *
                                static_cast<size_t>(CONV_TILE_H + 2 * psf_radius) * sizeof(float);
        convolve_psf_tiled<<<blocks, threads, sh_bytes, stream>>>(width, height, d_src, d_dst, psf_radius,
                                                                  psf_dim, psf_sum);
    } else {
        dim3 blocks((width + CONV_THREAD_DIM - 1) / CONV_THREAD_DIM,
                    (height + CONV_THREAD_DIM - 1) / CONV_THREAD_DIM);
        dim3 threads(CONV_THREAD_DIM, CONV_THREAD_DIM);
        convolve_psf<<<blocks, threads, 0, stream>>>(width, height, d_src, d_dst, d_psf, psf_radius, psf_dim,
                                                     psf_sum);
    }
}

extern "C" void deviceConvolve(float *source_img, float *result_img, int width, int height,
                               float *psf_kernel, int psf_radius) {
    if (width <= 0) throw std::runtime_error("Invalid width = " + std::to_string(width));
    if (height <= 0) throw std::runtime_error("Invalid height = " + std::to_string(height));
    if (psf_radius < 0) throw std::runtime_error("Invalid PSF radius = " + std::to_string(psf_radius));
    if (source_img == nullptr) throw std::runtime_error("Invalid source image pointer.");
    if (result_img == nullptr) throw std::runtime_error("Invalid result image pointer.");
    if (psf_kernel == nullptr) throw std::runtime_error("Invalid PSF kernel pointer.");

    const uint64_t n_pixels = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
    const size_t img_bytes = static_cast<size_t>(n_pixels) * sizeof(float);
    const int psf_dim = 2 * psf_radius + 1;
    const int psf_size = psf_dim * psf_dim;

    // Compute the PSF sum.
    float psf_sum = 0.0f;
    for (int r = 0; r < psf_dim; ++r) {
        for (int c = 0; c < psf_dim; ++c) {
            psf_sum += psf_kernel[r * psf_dim + c];
        }
    }

    const bool use_tiled = (psf_radius <= static_cast<int>(MAX_KERNEL_RADIUS));

    ConvolveWorkspace &ws = get_convolve_workspace();
    std::lock_guard<std::mutex> lock(ws.mu);
    ws.ensure_capacity(n_pixels, psf_size, !use_tiled);

    cudaError_t res_code =
            cudaMemcpyAsync(ws.d_src, source_img, img_bytes, cudaMemcpyHostToDevice, ws.stream);
    if (res_code != cudaSuccess) {
        throw std::runtime_error("Unable to copy source image to GPU (" + std::to_string(n_pixels) +
                                 " floats). Error code = " + std::to_string(res_code));
    }

    if (use_tiled) {
        res_code = cudaMemcpyToSymbolAsync(c_psf, psf_kernel, sizeof(float) * static_cast<size_t>(psf_size),
                                           0, cudaMemcpyHostToDevice, ws.stream);
        if (res_code != cudaSuccess) {
            throw std::runtime_error("Unable to copy PSF to GPU constant memory (" +
                                     std::to_string(psf_size) +
                                     " floats). Error code = " + std::to_string(res_code));
        }
    } else {
        res_code = cudaMemcpyAsync(ws.d_psf, psf_kernel, sizeof(float) * static_cast<size_t>(psf_size),
                                   cudaMemcpyHostToDevice, ws.stream);
        if (res_code != cudaSuccess) {
            throw std::runtime_error("Unable to copy PSF to GPU (" + std::to_string(psf_size) +
                                     " floats). Error code = " + std::to_string(res_code));
        }
    }

    launch_convolve_psf_device(ws.d_src, ws.d_dst, ws.d_psf, width, height, psf_radius, psf_sum, ws.stream);

    res_code = cudaGetLastError();
    if (res_code != cudaSuccess) {
        throw std::runtime_error("Kernel launch failed in deviceConvolve. Error code = " +
                                 std::to_string(res_code));
    }

    res_code = cudaMemcpyAsync(result_img, ws.d_dst, img_bytes, cudaMemcpyDeviceToHost, ws.stream);
    if (res_code != cudaSuccess) {
        throw std::runtime_error("Unable to copy result image from GPU (" + std::to_string(n_pixels) +
                                 " floats). Error code = " + std::to_string(res_code));
    }

    res_code = cudaStreamSynchronize(ws.stream);
    if (res_code != cudaSuccess) {
        throw std::runtime_error("Kernel execution failed in deviceConvolve. Error code = " +
                                 std::to_string(res_code));
    }
}

} /* namespace search */

#endif /* IMAGE_KERNELS_CU_ */
