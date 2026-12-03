#include "stack_search.h"

namespace search {
#ifdef HAVE_CUDA
extern "C" void deviceSearchFilter(PsiPhiArray& psi_phi_array, SearchParameters params,
                                   TrajectoryList& trj_to_search, TrajectoryList& results);

extern "C" void evaluateTrajectory(PsiPhiArrayMeta psi_phi_meta, void* psi_phi_vect, double* image_times,
                                   SearchParameters params, Trajectory* candidate);

extern "C" void deviceGatherCurves(PsiPhiArray& psi_phi_array, Trajectory* trajectories,
                                   uint64_t num_trajectories, float* curves_out, int* validity_out);
#endif

// A helper function to extact both the psi and phi information as a single
// list with all psi values and then all phi values.
std::vector<float> extract_joint_psi_phi_curve(const PsiPhiArray& psi_phi, const Trajectory& trj) {
    const unsigned int num_times = psi_phi.get_num_times();
    std::vector<float> result(2 * num_times, 0.0);

    for (unsigned int i = 0; i < num_times; ++i) {
        double time = psi_phi.read_time(i);

        // Query the center of the predicted location's pixel.
        PsiPhi psi_phi_val = psi_phi.read_psi_phi(i, trj.get_y_index(time), trj.get_x_index(time));
        if (pixel_value_valid(psi_phi_val.psi)) {
            result[i] = psi_phi_val.psi;
        }
        if (pixel_value_valid(psi_phi_val.phi)) {
            result[i + num_times] = psi_phi_val.phi;
        }
    }
    return result;
}


// A helper function to extract information about whether a pixel is valid.
std::vector<int> extract_pixel_validity(const PsiPhiArray& psi_phi, const Trajectory& trj) {
    const unsigned int num_times = psi_phi.get_num_times();
    std::vector<int> result(num_times, InvalidPixelReason::VALID);

    for (unsigned int i = 0; i < num_times; ++i) {
        double time = psi_phi.read_time(i);

        // Check whether the pixel is in bounds.
        int x = trj.get_x_index(time);
        int y = trj.get_y_index(time);
        if (x < 0 || x >= psi_phi.get_width() || y < 0 || y >= psi_phi.get_height()) {
            result[i] = InvalidPixelReason::INVALID_BOUNDS;
            continue;
        }

        // Check whether we can read valid data from the pixel.
        PsiPhi psi_phi_val = psi_phi.read_psi_phi(i, y, x);
        if (!pixel_value_valid(psi_phi_val.psi) || !pixel_value_valid(psi_phi_val.phi)) {
            result[i] = InvalidPixelReason::INVALID_MASK;
        }
    }
    return result;
}


// --------------------------------------------
// StackSearch
// --------------------------------------------

StackSearch::StackSearch(std::vector<Image>& sci_imgs, std::vector<Image>& var_imgs,
                         std::vector<Image>& psf_kernels, std::vector<double>& zeroed_times, int num_bytes,
                         bool allow_gpu)
        : results(0), zeroed_times(zeroed_times) {
    // Get the logger for this module.
    rs_logger = logging::getLogger("kbmod.search.run_search");

    // Get the image size data.
    num_imgs = sci_imgs.size();
    if (num_imgs == 0) {
        throw std::runtime_error("No images to process.");
    }
    if (sci_imgs.size() != var_imgs.size()) {
        throw std::runtime_error("The number of science and variance images do not match. Science: " +
                                 std::to_string(sci_imgs.size()) + ", Variance: " +
                                 std::to_string(var_imgs.size()));
    }
    if (sci_imgs.size() != psf_kernels.size()) {
        throw std::runtime_error("The number of science and PSF kernel images do not match. Science: " +
                                 std::to_string(sci_imgs.size()) + ", PSF Kernels: " +
                                 std::to_string(psf_kernels.size()));
    }
    if (sci_imgs.size() != zeroed_times.size()) {
        throw std::runtime_error("The number of science images and zeroed times do not match. Science: " +
                                 std::to_string(sci_imgs.size()) + ", Zeroed Times: " +
                                 std::to_string(zeroed_times.size()));
    }
    width = sci_imgs[0].cols();
    height = sci_imgs[0].rows();

    // Set the parameters for the search.
    set_default_parameters(num_bytes);

    // Compute the psi/phi array.
    DebugTimer timer = DebugTimer("preparing Psi and Phi images", rs_logger);
    fill_psi_phi_array_from_image_arrays(psi_phi_array, num_bytes, sci_imgs, var_imgs, psf_kernels,
                                         zeroed_times, allow_gpu);
    psi_phi_preloaded = false;
    timer.stop();
}

StackSearch::StackSearch(uint64_t num_times, uint64_t img_height, uint64_t img_width) : results(0) {
    rs_logger = logging::getLogger("kbmod.search.run_search");
    if (num_times == 0) throw std::runtime_error("No images to process.");
    if (img_height == 0 || img_width == 0) throw std::runtime_error("Invalid image dimensions.");
    if (num_times > MAX_NUM_IMAGES) {
        throw std::runtime_error("Too many images for a GPU search. Max = " + std::to_string(MAX_NUM_IMAGES));
    }
    num_imgs = num_times;
    width = img_width;
    height = img_height;
    set_default_parameters(-1);
    psi_phi_array.allocate_device_only(num_times, img_height, img_width);
    psi_phi_preloaded = true;  // The GPU copy is the only copy, so the search must never free it.
    psi_phi_ready = false;
    layers_appended = 0;
}

uint64_t StackSearch::append_layer(Image& sci, Image& var, Image& psf) {
    if (psi_phi_ready) throw std::runtime_error("Cannot append a layer to a finalized search.");
    if (layers_appended >= num_imgs) {
        throw std::runtime_error("Too many layers appended. Expected " + std::to_string(num_imgs) + ".");
    }
    if ((uint64_t)sci.rows() != height || (uint64_t)sci.cols() != width || (uint64_t)var.rows() != height ||
        (uint64_t)var.cols() != width) {
        throw std::runtime_error("Layer dimensions do not match the search dimensions.");
    }
    Image psi = generate_psi(sci, var, psf, true);
    Image phi = generate_phi(var, psf, true);

    // Same interleaved layout and copy order as the host float array.
    layer_buffer.resize(2 * (uint64_t)height * (uint64_t)width);
    uint64_t current_index = 0;
    for (uint64_t row = 0; row < height; ++row) {
        for (uint64_t col = 0; col < width; ++col) {
            layer_buffer[current_index++] = psi(row, col);
            layer_buffer[current_index++] = phi(row, col);
        }
    }
    psi_phi_array.copy_layer_to_device(layers_appended, layer_buffer.data());
    return layers_appended++;
}

void StackSearch::finalize_layers(std::vector<double>& new_zeroed_times) {
    if (psi_phi_ready) throw std::runtime_error("Search layers are already finalized.");
    if (layers_appended != num_imgs) {
        throw std::runtime_error("Expected " + std::to_string(num_imgs) + " layers but " +
                                 std::to_string(layers_appended) + " were appended.");
    }
    if (new_zeroed_times.size() != num_imgs) {
        throw std::runtime_error("The number of layers and zeroed times do not match. Layers: " +
                                 std::to_string(num_imgs) + ", Zeroed Times: " +
                                 std::to_string(new_zeroed_times.size()));
    }
    psi_phi_array.finalize_device_only(new_zeroed_times);
    zeroed_times = new_zeroed_times;
    std::vector<float>().swap(layer_buffer);  // Release the build buffer.
    psi_phi_ready = true;
}

void StackSearch::assert_psi_phi_ready() const {
    if (!psi_phi_ready) {
        throw std::runtime_error("GPU-resident psi/phi build is not finalized. Call finalize_layers() first.");
    }
}

StackSearch::~StackSearch() {
    // Clear the memory allocated for psi and phi.
    if (psi_phi_array.on_gpu()) {
        psi_phi_array.clear_from_gpu();
    }
    psi_phi_array.clear();
}

// --------------------------------------------
// Configuration functions
// --------------------------------------------

void StackSearch::set_default_parameters(int num_bytes) {
    // Default The Thresholds.
    params.min_observations = 0;
    params.min_lh = 0.0;

    // Default filtering arguments.
    params.do_sigmag_filter = false;
    params.sgl_L = 0.25;
    params.sgl_H = 0.75;
    params.sigmag_coeff = -1.0;

    // Default the encoding parameters.
    if (num_bytes == 1 || num_bytes == 2) {
        params.encode_num_bytes = num_bytes;
    } else if (num_bytes == -1 || num_bytes == 4) {
        params.encode_num_bytes = -1;
    } else {
        throw std::runtime_error("Invalid encoding size. Must be -1, 1, 2 or 4. Got " + std::to_string(num_bytes));
    }

    // Default the results per pixel.
    params.results_per_pixel = 8;

    // Default pixel starting bounds.
    params.x_start_min = 0;
    params.x_start_max = width;
    params.y_start_min = 0;
    params.y_start_max = height;
}

void StackSearch::set_min_obs(int new_value) {
    if (new_value < 0) throw std::runtime_error("min_obs must be >= 0. Got " + std::to_string(new_value));
    if (new_value > num_imgs)
        throw std::runtime_error("min_obs cannot be greater than the number of images. min_obs = " +
                                 std::to_string(new_value) + ", num_imgs = " + std::to_string(num_imgs) + ".");

    params.min_observations = new_value;
}

void StackSearch::set_min_lh(float new_value) { params.min_lh = new_value; }

void StackSearch::set_results_per_pixel(int new_value) {
    if (new_value <= 0) throw std::runtime_error("Invalid results per pixel. Got " + std::to_string(new_value));
    params.results_per_pixel = new_value;
}

void StackSearch::enable_gpu_sigmag_filter(std::vector<float> percentiles, float sigmag_coeff, float min_lh) {
    if ((percentiles.size() != 2) || (percentiles[0] >= percentiles[1]) || (percentiles[0] <= 0.0) ||
        (percentiles[1] >= 1.0)) {
        throw std::runtime_error("Invalid percentiles for sigma G filtering. Got [" +
                                 std::to_string(percentiles[0]) + ", " +
                                 std::to_string(percentiles[1]) + "].");
    }
    if (sigmag_coeff <= 0.0) {
        throw std::runtime_error("Invalid coefficient for sigma G filtering. Got " +
                                 std::to_string(sigmag_coeff) + ".");
    }

    params.do_sigmag_filter = true;
    params.sgl_L = percentiles[0];
    params.sgl_H = percentiles[1];
    params.sigmag_coeff = sigmag_coeff;
    params.min_lh = min_lh;
}

void StackSearch::disable_gpu_sigmag_filter() { params.do_sigmag_filter = false; }

void StackSearch::set_start_bounds_x(int x_min, int x_max) {
    if (x_min >= x_max) {
        throw std::runtime_error("Invalid search bounds for the x pixel [" + std::to_string(x_min) + ", " +
                                 std::to_string(x_max) + "]");
    }
    params.x_start_min = x_min;
    params.x_start_max = x_max;
}

void StackSearch::set_start_bounds_y(int y_min, int y_max) {
    if (y_min >= y_max) {
        throw std::runtime_error("Invalid search bounds for the y pixel [" + std::to_string(y_min) + ", " +
                                 std::to_string(y_max) + "]");
    }
    params.y_start_min = y_min;
    params.y_start_max = y_max;
}

void StackSearch::preload_psi_phi_array() {
    assert_psi_phi_ready();
    if (!psi_phi_array.on_gpu()) {
        psi_phi_array.move_to_gpu();
        psi_phi_preloaded = true;
    }
}

void StackSearch::unload_psi_phi_array() {
    if (psi_phi_array.is_device_only()) {
        throw std::runtime_error("A GPU-resident psi/phi array cannot be unloaded: there is no host copy.");
    }
    if (psi_phi_array.on_gpu()) {
        psi_phi_array.clear_from_gpu();
        psi_phi_preloaded = false;
    }
}


// --------------------------------------------
// Core search functions
// --------------------------------------------

void StackSearch::evaluate_single_trajectory(Trajectory& trj, bool use_kernel) {
    assert_psi_phi_ready();
    if (psi_phi_array.is_device_only()) {
        throw std::runtime_error("Single trajectory evaluation needs a host psi/phi array.");
    }
    if (!use_kernel) {
        evaluate_trajectory_cpu(psi_phi_array, trj);
    } else {
        if (!has_gpu()) throw std::runtime_error("GPU is not available for kernel evaluation.");
        if (psi_phi_array.get_num_times() > MAX_NUM_IMAGES) {
            throw std::runtime_error("Too many images to evaluate on GPU. Max = " +
                                     std::to_string(MAX_NUM_IMAGES));
        }
#ifdef HAVE_CUDA
        evaluateTrajectory(psi_phi_array.get_meta_data(), psi_phi_array.get_cpu_array_ptr(),
                           psi_phi_array.get_cpu_time_array_ptr(), params, &trj);
#endif
    }
}

Trajectory StackSearch::search_linear_trajectory(int x, int y, float vx, float vy, bool use_kernel) {
    Trajectory result;
    result.x = x;
    result.y = y;
    result.vx = vx;
    result.vy = vy;

    evaluate_single_trajectory(result, use_kernel);

    return result;
}

void StackSearch::assert_no_result_views() const {
    if (result_views->load() > 0) {
        throw std::runtime_error(
                "The results cannot be changed while an array from get_results_view() is alive. "
                "Delete the view (and anything sliced from it) first.");
    }
}

void StackSearch::search_all(std::vector<Trajectory>& search_list, bool on_gpu) {
    assert_psi_phi_ready();
    assert_no_result_views();
    if (psi_phi_array.is_device_only() && !on_gpu) {
        throw std::runtime_error("A GPU-resident psi/phi array can only be searched on the GPU.");
    }
    // Prepare the input data (psi/phi and candidate lists).
    TrajectoryList candidate_list = TrajectoryList(search_list);
    uint64_t max_results = compute_max_results();

    DebugTimer core_timer = DebugTimer("Running batch search", rs_logger);

    // staple C++
    std::stringstream logmsg;
    logmsg << "Searching X=[" << params.x_start_min << ", " << params.x_start_max << "] "
           << "Y=[" << params.y_start_min << ", " << params.y_start_max << "]\n"
           << "Allocating space for " << max_results << " results.";
    rs_logger->info(logmsg.str());
    results.resize(max_results);
    results.reset_all();

    DebugTimer search_timer = DebugTimer("Running search", rs_logger);
    if (on_gpu) {
        if (!has_gpu()) throw std::runtime_error("GPU is not available for search.");

        // Moved the needed data to the GPU.
        rs_logger->info("Moving all data to GPU.");
        if (!psi_phi_preloaded) psi_phi_array.move_to_gpu();
        candidate_list.move_to_gpu();
        results.move_to_gpu();

        // Do the actual search on the GPU.
#ifdef HAVE_CUDA
        deviceSearchFilter(psi_phi_array, params, candidate_list, results);
#endif

        // Free up the GPU memory.  Keep the psi/phi array on the GPU if
        // it is preloaded.
        rs_logger->info("Clearing all data from GPU.");
        results.move_to_cpu();
        candidate_list.move_to_cpu();
        if (!psi_phi_preloaded) psi_phi_array.clear_from_gpu();
    } else {
        rs_logger->info("Running search on CPU.");
        search_cpu_only(psi_phi_array, params, candidate_list, results);
    }
    search_timer.stop();
    uint64_t num_results = results.get_size();
    rs_logger->debug("Core search returned " + std::to_string(num_results) + " results.\n");

    // Perform initial LH and obs_count filtering.
    DebugTimer filter_timer = DebugTimer("Filtering results by LH and min_obs", rs_logger);
    results.filter_by_likelihood(params.min_lh);
    results.filter_by_obs_count(params.min_observations);
    uint64_t new_num_results = results.get_size();
    rs_logger->debug("After filtering by LH and min_obs " + std::to_string(new_num_results) + " results (" +
                     std::to_string(num_results - new_num_results) + " removed).\n");
    filter_timer.stop();

    // Sort the results by decreasing likelihood.
    DebugTimer sort_timer = DebugTimer("Sorting results", rs_logger);
    results.sort_by_likelihood();
    sort_timer.stop();

    // Check that all trajectories left are valid.
    results.assert_valid();

    core_timer.stop();
}

uint64_t StackSearch::compute_max_results() {
    if (params.x_start_min >= params.x_start_max)
        throw std::runtime_error("Invalid search bounds for the x pixel [" +
                                 std::to_string(params.x_start_min) + ", " +
                                 std::to_string(params.x_start_max) + "]");
    if (params.y_start_min >= params.y_start_max)
        throw std::runtime_error("Invalid search bounds for the y pixel [" +
                                 std::to_string(params.y_start_min) + ", " +
                                 std::to_string(params.y_start_max) + "]");

    uint64_t search_width = params.x_start_max - params.x_start_min;
    uint64_t search_height = params.y_start_max - params.y_start_min;
    uint64_t num_search_pixels = search_width * search_height;
    return num_search_pixels * params.results_per_pixel;
}


ImageI StackSearch::get_pixel_invalidity_reason(const std::vector<Trajectory>& trajectories) {
    // Allocate a (num_trj, num_times) image to store the validity reasons.
    assert_psi_phi_ready();
    const unsigned int num_trj = trajectories.size();
    ImageI results = ImageI::Zero(num_trj, num_imgs);
    if (psi_phi_array.is_device_only()) {
        // There is no host array to read, so look the values up on the GPU.
#ifdef HAVE_CUDA
        deviceGatherCurves(psi_phi_array, const_cast<Trajectory*>(trajectories.data()), num_trj, nullptr,
                           results.data());
#endif
        return results;
    }

#pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < num_trj; ++i) {
        std::vector<int> curve = extract_pixel_validity(psi_phi_array, trajectories[i]);

// Copy the data into the results.
#pragma omp critical
        for (int j = 0; j < num_imgs; ++j) {
            results(i, j) = curve[j];
        }
    }
    return results;
}


Image StackSearch::get_all_psi_phi_curves(const std::vector<Trajectory>& trajectories) {
    // Allocate a (num_trj, 2 * num_times) image to store the curves for all the trajectories.
    assert_psi_phi_ready();
    const unsigned int num_trj = trajectories.size();
    Image results = Image::Zero(num_trj, 2 * num_imgs);
    if (psi_phi_array.is_device_only()) {
        // There is no host array to read, so look the values up on the GPU.
#ifdef HAVE_CUDA
        deviceGatherCurves(psi_phi_array, const_cast<Trajectory*>(trajectories.data()), num_trj,
                           results.data(), nullptr);
#endif
        return results;
    }

#pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < num_trj; ++i) {
        std::vector<float> curve = extract_joint_psi_phi_curve(psi_phi_array, trajectories[i]);

        // Copy the data into the results. Each thread writes a distinct row,
        // so there is no need to serialize access with a critical section.
        for (int j = 0; j < 2 * num_imgs; ++j) {
            results(i, j) = curve[j];
        }
    }
    return results;
}

std::vector<Trajectory> StackSearch::get_results(uint64_t start, uint64_t count) {
    rs_logger->debug("Reading results [" + std::to_string(start) + ", " + std::to_string(start + count) +
                     ")");
    return results.get_batch(start, count);
}

std::vector<Trajectory>& StackSearch::get_all_results() { return results.get_list(); }

// This function is used only for testing by injecting known result trajectories.
void StackSearch::set_results(const std::vector<Trajectory>& new_results) {
    assert_no_result_views();
    results.set_trajectories(new_results);
}

void StackSearch::clear_results() {
    assert_no_result_views();
    if (results.on_gpu()) {
        results.move_to_cpu();
    }
    results.resize(0);
}

#ifdef Py_PYTHON_H
static void stack_search_bindings(py::module& m) {
    using iv = std::vector<search::Image>;
    using dv = std::vector<double>;
    using tj = search::Trajectory;
    using ks = search::StackSearch;

    py::class_<ks>(m, "StackSearch", pydocs::DOC_StackSearch)
            .def(py::init<iv&, iv&, iv&, dv&, int, bool>(), py::arg("sci_imgs"), py::arg("var_imgs"),
                 py::arg("psf_kernels"), py::arg("zeroed_times"), py::arg("num_bytes") = -1,
                 py::arg("allow_gpu") = true)
            .def(py::init<uint64_t, uint64_t, uint64_t>(), py::arg("num_times"), py::arg("height"),
                 py::arg("width"))
            .def("append_layer", &ks::append_layer, py::arg("sci").noconvert(true),
                 py::arg("var").noconvert(true), py::arg("psf"),
                 pydocs::DOC_StackSearch_append_layer)
            .def("finalize_layers", &ks::finalize_layers, py::arg("zeroed_times"),
                 pydocs::DOC_StackSearch_finalize_layers)
            .def_property_readonly("gpu_resident", &ks::gpu_resident)
            .def_property_readonly("layers_finalized", &ks::layers_finalized)
            .def_property_readonly("num_layers_appended", &ks::num_layers_appended)
            .def_property_readonly("num_images", &ks::num_images)
            .def_property_readonly("height", &ks::get_image_height)
            .def_property_readonly("width", &ks::get_image_width)
            .def_property_readonly("zeroed_times", &ks::get_zeroed_times)
            .def("search_all", &ks::search_all, pydocs::DOC_StackSearch_search)
            .def("evaluate_single_trajectory", &ks::evaluate_single_trajectory,
                 pydocs::DOC_StackSearch_evaluate_single_trajectory)
            .def("search_linear_trajectory", &ks::search_linear_trajectory,
                 pydocs::DOC_StackSearch_search_linear_trajectory)
            .def("set_min_obs", &ks::set_min_obs, pydocs::DOC_StackSearch_set_min_obs)
            .def("set_min_lh", &ks::set_min_lh, pydocs::DOC_StackSearch_set_min_lh)
            .def("set_results_per_pixel", &ks::set_results_per_pixel,
                 pydocs::DOC_StackSearch_set_results_per_pixel)
            .def("disable_gpu_sigmag_filter", &ks::disable_gpu_sigmag_filter,
                 pydocs::DOC_StackSearch_disable_gpu_sigmag_filter)
            .def("enable_gpu_sigmag_filter", &ks::enable_gpu_sigmag_filter,
                 pydocs::DOC_StackSearch_enable_gpu_sigmag_filter)
            .def("set_start_bounds_x", &ks::set_start_bounds_x, pydocs::DOC_StackSearch_set_start_bounds_x)
            .def("set_start_bounds_y", &ks::set_start_bounds_y, pydocs::DOC_StackSearch_set_start_bounds_y)
            .def("get_num_images", &ks::num_images, pydocs::DOC_StackSearch_get_num_images)
            .def("get_image_width", &ks::get_image_width, pydocs::DOC_StackSearch_get_image_width)
            .def("get_image_height", &ks::get_image_height, pydocs::DOC_StackSearch_get_image_height)
            .def("get_all_psi_phi_curves", &ks::get_all_psi_phi_curves,
                 pydocs::DOC_StackSearch_get_all_psi_phi_curves)
            .def("get_pixel_invalidity_reason", &ks::get_pixel_invalidity_reason,
                 pydocs::DOC_StackSearch_get_pixel_invalidity_reason)
            .def("preload_psi_phi_array", &ks::preload_psi_phi_array,
                 pydocs::DOC_StackSearch_preload_psi_phi_array)
            .def("unload_psi_phi_array", &ks::unload_psi_phi_array,
                 pydocs::DOC_StackSearch_unload_psi_phi_array)
            .def("psi_phi_array_on_gpu", &ks::psi_phi_array_on_gpu,
                 pydocs::DOC_StackSearch_psi_phi_array_on_gpu)
            // For testings
            .def("get_number_total_results", &ks::get_number_total_results,
                 pydocs::DOC_StackSearch_get_number_total_results)
            .def("get_results", &ks::get_results, pydocs::DOC_StackSearch_get_results)
            .def("get_all_results", &ks::get_all_results, pydocs::DOC_StackSearch_get_all_results)
            .def(
                    "get_results_view",
                    [](py::object self) {
                        // A read-only structured-array view of the result buffer (no copy and no
                        // per-result Python objects). The buffer is a resizable vector, so the view's
                        // base object counts itself as a live view for as long as it (or anything
                        // sliced from it) exists, and the search refuses to change the results
                        // meanwhile. The base also keeps the search object alive.
                        struct ViewGuard {
                            py::object owner;
                            std::shared_ptr<std::atomic<int>> count;
                        };
                        ks& search = self.cast<ks&>();
                        std::vector<tj>& all = search.get_all_results();
                        auto* guard = new ViewGuard{self, search.get_result_view_counter()};
                        guard->count->fetch_add(1);
                        py::capsule base(guard, [](void* ptr) {
                            auto* held = static_cast<ViewGuard*>(ptr);
                            held->count->fetch_sub(1);
                            delete held;
                        });
                        py::array view(py::dtype::of<tj>(), {all.size()}, {sizeof(tj)}, all.data(), base);
                        py::detail::array_proxy(view.ptr())->flags &= ~py::detail::npy_api::NPY_ARRAY_WRITEABLE_;
                        return view;
                    },
                    "Return a read-only numpy structured view (vx, vy, lh, flux, x, y, obs_count) of all "
                    "results without copying. While the view, or any array sliced from it, is alive, "
                    "search_all(), set_results() and clear_results() raise a RuntimeError.")
            .def(
                    "get_results_at",
                    [](ks& search, py::array_t<int64_t, py::array::c_style | py::array::forcecast> indices) {
                        std::vector<tj>& all = search.get_all_results();
                        auto idx = indices.unchecked<1>();
                        std::vector<tj> out;
                        out.reserve(idx.shape(0));
                        for (py::ssize_t i = 0; i < idx.shape(0); ++i) {
                            if (idx(i) < 0 || static_cast<uint64_t>(idx(i)) >= all.size()) {
                                throw std::out_of_range("Result index out of bounds: " + std::to_string(idx(i)));
                            }
                            out.push_back(all[idx(i)]);
                        }
                        return out;
                    },
                    py::arg("indices"), "Return the results at the given indices, in the given order.")
            .def("set_results", &ks::set_results, pydocs::DOC_StackSearch_set_results)
            .def("clear_results", &ks::clear_results, pydocs::DOC_StackSearch_clear_results)
            .def("compute_max_results", &ks::compute_max_results,
                 pydocs::DOC_StackSearch_compute_max_results);
}
#endif /* Py_PYTHON_H */

} /* namespace search */
