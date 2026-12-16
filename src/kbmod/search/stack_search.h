#ifndef KBMODSEARCH_H_
#define KBMODSEARCH_H_

#include <atomic>
#include <memory>

#include "logging.h"
#include "common.h"
#include "cpu_search_algorithms.h"
#include "debug_timer.h"
#include "image_utils_cpp.h"
#include "kernel_helpers.h"
#include "psi_phi_array_ds.h"
#include "psi_phi_array_utils.h"
#include "pydocs/stack_search_docs.h"
#include "trajectory_list.h"

namespace search {
using Image = search::Image;
using ImageI = search::ImageI;

class StackSearch {
public:
    // allow_gpu=false builds psi/phi with the CPU convolution even when a GPU is present.
    // The search itself is unaffected; this only controls fixture construction cost.
    StackSearch(std::vector<Image>& sci_imgs, std::vector<Image>& var_imgs, std::vector<Image>& psf_kernels,
                std::vector<double>& zeroed_times, int num_bytes = -1, bool allow_gpu = true);

    // GPU-resident construction: the psi/phi array lives only on the GPU. Call append_layer()
    // once per image (in time order) and then finalize_layers() before searching. The host
    // never holds the psi/phi array; curves and validity are extracted on the GPU.
    StackSearch(uint64_t num_times, uint64_t img_height, uint64_t img_width);
    // The images must be float32: a different type is rejected rather than converted. The call
    // still copies each image once on its way in from numpy, and that copy is freed when the
    // call returns. The PSF kernel is small and is converted if needed, as it is by the
    // constructor that takes every image.
    uint64_t append_layer(Image& sci, Image& var, Image& psf);
    std::shared_ptr<std::atomic<int>> get_result_view_counter() { return result_views; }
    void finalize_layers(std::vector<double>& zeroed_times);
    bool gpu_resident() const { return psi_phi_array.is_device_only(); }
    bool layers_finalized() const { return psi_phi_ready; }
    uint64_t num_layers_appended() const { return layers_appended; }

    // Getters
    uint64_t compute_max_results();
    unsigned int num_images() const { return num_imgs; }
    unsigned int get_image_width() const { return width; }
    unsigned int get_image_height() const { return height; }
    std::vector<double>& get_zeroed_times() { return zeroed_times; }

    // Parameter setters used to control the searches.
    void set_default_parameters(int num_bytes = -1);
    void set_min_obs(int new_value);
    void set_min_lh(float new_value);
    void disable_gpu_sigmag_filter();
    void enable_gpu_sigmag_filter(std::vector<float> percentiles, float sigmag_coeff, float min_lh);
    void set_start_bounds_x(int x_min, int x_max);
    void set_start_bounds_y(int y_min, int y_max);
    void set_results_per_pixel(int new_value);

    // Functions to manually control the psi/phi array GPU memory.
    // These are only needed when running multiple searches in a row.
    void preload_psi_phi_array();
    void unload_psi_phi_array();
    bool psi_phi_array_on_gpu() const { return psi_phi_array.on_gpu(); }

    // The primary search functions
    void evaluate_single_trajectory(Trajectory& trj, bool use_kernel);
    Trajectory search_linear_trajectory(int x, int y, float vx, float vy, bool use_kernel);
    void search_all(std::vector<Trajectory>& search_list, bool on_gpu);

    // Gets the vector of result trajectories from the grid search.
    uint64_t get_number_total_results() { return results.get_size(); }
    std::vector<Trajectory> get_results(uint64_t start, uint64_t count);
    std::vector<Trajectory>& get_all_results();
    void clear_results();

    // Getters for the Psi and Phi data.
    Image get_all_psi_phi_curves(const std::vector<Trajectory>& trajectories);
    ImageI get_pixel_invalidity_reason(const std::vector<Trajectory>& trajectories);

    // Helper functions for testing
    void set_results(const std::vector<Trajectory>& new_results);

    virtual ~StackSearch();

protected:
    // Core data and search parameters.
    SearchParameters params;
    unsigned int height;
    unsigned int width;
    unsigned int num_imgs;
    std::vector<double> zeroed_times;

    // Precomputed and cached search data
    bool psi_phi_preloaded;
    bool psi_phi_ready = true;  // False while a GPU-resident build is in progress.
    uint64_t layers_appended = 0;
    std::vector<float> layer_buffer;  // One interleaved psi/phi layer, reused during the build.
    void assert_psi_phi_ready() const;
    PsiPhiArray psi_phi_array;

    // The number of live numpy views of the result buffer. The results cannot be
    // resized, replaced or re-sorted while it is non-zero.
    std::shared_ptr<std::atomic<int>> result_views = std::make_shared<std::atomic<int>>(0);
    void assert_no_result_views() const;

    // Results from the grid search.
    TrajectoryList results;

    // Logger for this object. Retrieved once this is used frequently.
    logging::Logger* rs_logger;
};

} /* namespace search */

#endif /* KBMODSEARCH_H_ */
