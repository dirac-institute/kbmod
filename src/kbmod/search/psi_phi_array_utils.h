/*
 * psi_phi_array_utils.h
 *
 * The utility functions for the psi/phi array. Broken out from the header
 * data structure so that it can use packages that won't be imported into the
 * CUDA kernel, such as Eigen.
 *
 * Created on: Dec 8, 2023
 */

#ifndef PSI_PHI_ARRAY_UTILS_
#define PSI_PHI_ARRAY_UTILS_

#include <cmath>
#include <stdio.h>
#include <float.h>
#include <vector>

#include "common.h"
#include "image_utils_cpp.h"
#include "psi_phi_array_ds.h"

namespace search {

// Compute the min, max, and scale parameter from the a vector of image data.
std::array<float, 3> compute_scale_params_from_image_vect(const std::vector<Image>& imgs, int num_bytes);

void fill_psi_phi_array(PsiPhiArray& result_data, int num_bytes, const std::vector<Image>& psi_imgs,
                        const std::vector<Image>& phi_imgs, const std::vector<double>& zeroed_times);

void fill_psi_phi_array_from_image_arrays(PsiPhiArray& result_data, int num_bytes,
                                          std::vector<Image>& sci_imgs, std::vector<Image>& var_imgs,
                                          std::vector<Image>& psf_kernels,
                                          std::vector<double>& zeroed_times, bool allow_gpu = true);

// --- Incremental (streaming) construction of a float PsiPhiArray ---
// These let a caller build the array one time step at a time without holding
// the science, variance, or temporary psi/phi images for the whole stack.

// Allocate an uninitialized float array with room for max_times time steps.
void allocate_float_psi_phi_array(PsiPhiArray& result_data, uint64_t max_times, uint64_t height,
                                  uint64_t width);

// Write one time step's psi and phi images into slot time_index.
void set_float_psi_phi_layer(PsiPhiArray& result_data, uint64_t time_index, const Image& psi,
                             const Image& phi);

// Shrink the array to the first num_times time steps and set the times.
void finalize_float_psi_phi_array(PsiPhiArray& result_data, uint64_t num_times,
                                  const std::vector<double>& zeroed_times);

} /* namespace search */

#endif /* PSI_PHI_ARRAY_UTILS_ */
