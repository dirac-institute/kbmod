"""Functions for generating stamps from a 3D image stack."""

import numpy as np
import torch
import warnings

from numba import jit, typed

from kbmod.core.image_stack_py import ImageStackPy

# -----------------------------------------------------------------------------
# --- Data Extraction Functions -----------------------------------------------
# -----------------------------------------------------------------------------


def extract_stamp_stack(imgs, x_vals, y_vals, radius, to_include=None):
    """Generate the stack of all stamps for a given trajectory. This can
    be used with any type of stacked images (science, variance, psi, phi).

    Note
    ----
    This is a wrapper around the compiled function that adds some input validation.

    Parameters
    ----------
    imgs : numpy.ndarray or list
        Either a single T x H x W array of image data or a length T list of H x W arrays
        of image data, where T is the number of times, H is the image height,
        and W is the image width.
    x_vals : np.array
        The x values at the center of the stamp. Must be length T.
    y_vals : np.array
        The y values at the center of the stamp. Must be length T.
    radius : int
        The radius of the stamp. Must be >= 1.
    to_include : numpy.ndarray, optional
        A numpy array indicating which images to use. This can either be an array
        of bools, in which case it will be treated as a mask, or a list of integer indices
        for the images to use. If None uses all of images.

    Returns
    -------
    stamp_stack : numpy.ndarray or list
        If a single array of images is passed in, returns a single T' x (2*R+1) x (2*R+1)
        sized array of stamps. If a list of images is passed in, it returns a length T'
        list of (2*R+1) x (2*R+1) arrays with one for each stamp.
        T' is the number of times to use (from to_include) and R is the stamp radius.
    """
    num_times = len(imgs)
    if radius < 1:
        raise ValueError("Radius must be at least 1.")
    if len(x_vals) != num_times or len(y_vals) != num_times:
        raise ValueError("X and Y values must have the same length as the number of times.")

    # Look at which images to use.
    if to_include is None:
        time_mask = None
    else:
        to_include = np.asarray(to_include)
        if to_include.dtype == bool:
            if len(to_include) != num_times:
                raise ValueError("Time mask must have the same length as the number of times.")
            time_mask = to_include
        elif to_include.dtype == int:
            time_mask = np.full(num_times, False)
            time_mask[to_include] = True

    # Don't try to extract any stamps if none are selected.
    if num_times == 0 or (time_mask is not None and np.count_nonzero(time_mask) == 0):
        warnings.warn("No images selected in to_include; returning empty stamp stack.")
        if isinstance(imgs, list):
            return []
        else:
            return np.empty((0, 2 * radius + 1, 2 * radius + 1))

    # Make sure the indices are integers.
    x_vals = np.asarray(x_vals, dtype=int)
    y_vals = np.asarray(y_vals, dtype=int)

    # Call the compiled function.
    if isinstance(imgs, list):
        return _extract_stamp_stack_list(typed.List(imgs), x_vals, y_vals, radius, mask=time_mask)
    else:
        return _extract_stamp_stack_np(imgs, x_vals, y_vals, radius, mask=time_mask)


def extract_stamp_block(imgs, x_vals, y_vals, radius, to_include=None):
    """Generate the stamps for a batch of trajectories as a single array. The stamps
    for times that are not used are filled with NaN instead of being dropped, so the
    block can be passed directly to the coadd functions.

    Parameters
    ----------
    imgs : numpy.ndarray or list
        Either a single T x H x W array of image data or a length T list of H x W arrays
        of image data, where T is the number of times, H is the image height,
        and W is the image width.
    x_vals : np.array
        The R x T array of x values at the center of the stamps, where R is the
        number of trajectories.
    y_vals : np.array
        The R x T array of y values at the center of the stamps.
    radius : int
        The radius of the stamp. Must be >= 1.
    to_include : numpy.ndarray, optional
        A R x T array of bools indicating which images to use for each trajectory.
        If None uses all of images.

    Returns
    -------
    stamp_block : numpy.ndarray
        A R x T x S x S sized array of stamps, where S is the stamp width (2 * radius + 1),
        with the same data type as the images.
    """
    num_times = len(imgs)
    if radius < 1:
        raise ValueError("Radius must be at least 1.")

    x_vals = np.asarray(x_vals, dtype=int)
    y_vals = np.asarray(y_vals, dtype=int)
    if x_vals.ndim != 2 or x_vals.shape[1] != num_times or x_vals.shape != y_vals.shape:
        raise ValueError("X and Y values must be R x T arrays, where T is the number of times.")

    if to_include is None:
        to_include = np.full(x_vals.shape, True)
    else:
        to_include = np.asarray(to_include, dtype=bool)
        if to_include.shape != x_vals.shape:
            raise ValueError("The time mask must have the same shape as the X and Y values.")

    width = 2 * radius + 1
    if num_times == 0 or x_vals.shape[0] == 0:
        return np.empty((x_vals.shape[0], num_times, width, width), dtype=np.float32)

    # Missing data is marked with NaN, so the stamps need a floating point type.
    if np.asarray(imgs[0]).dtype.kind != "f":
        imgs = [np.asarray(img, dtype=np.float64) for img in imgs]
    if isinstance(imgs, list):
        imgs = typed.List(imgs)
    return _extract_stamp_block(imgs, x_vals, y_vals, radius, to_include)


def extract_curve_values(imgs, x_vals, y_vals):
    """Extract the values at predicted positions from a stack of images. This can
    be used with any type of stacked images (science, variance, psi, phi).

    Parameters
    ----------
    imgs : numpy.ndarray or list of numpy.ndarray
        Data for T images of shape H x W, where T is the number of times, H is the image height,
        and W is the image width. This can be a single T x H x W array or a list of T different
        H x W arrays.
    x_vals : np.array
        The predicted x positions at the center of the pixel. This can be a single array
        of length T or a length R x T array where R is the number of results and T is
        the number of times.
    y_vals : np.array
        The predicted y positions at the center of the pixel. This can be a single array
        of length T or a length R x T array where R is the number of results and T is
        the number of times.

    Returns
    -------
    values : numpy.ndarray
        If x_vals and y_vals are single arrays, returns a length T array where T is
        the number of times. Otherwise returns a R x T matrix where R is the number
        of results and T is the number of times.
    """
    num_times = len(imgs)

    # Make sure the indices are integers and have the correct shape.
    x_vals = np.asanyarray(x_vals, dtype=int)
    if x_vals.ndim == 1:
        x_vals = x_vals[np.newaxis, :]  # Reshape to 1 x T if it's a single array.
    if x_vals.shape[1] != num_times:
        raise ValueError(f"X values must have the same length as times ({num_times}).")

    y_vals = np.asanyarray(y_vals, dtype=int)
    if y_vals.ndim == 1:
        y_vals = y_vals[np.newaxis, :]  # Reshape to 1 x T if it's a single array.
    if y_vals.shape[1] != num_times:
        raise ValueError(f"Y values must have the same length as times ({num_times}).")

    # Check the number of results is the same for x and y values.
    if x_vals.shape[0] != y_vals.shape[0]:
        raise ValueError("X and Y values must have the same number of results.")

    # Extract the values of the pixels that fall within the images. Using the compiled function.
    if isinstance(imgs, list):
        values = _extract_curve_values(typed.List(imgs), x_vals, y_vals)
    else:
        values = _extract_curve_values(imgs, x_vals, y_vals)

    # If we only have one set of x and y values, return a 1D array.
    if x_vals.shape[0] == 1:
        values = values.flatten()
    return values


def create_stamps_from_image_stack_xy(stack, radius, xvals, yvals, to_include=None):
    """Create a vector of stamps centered on the predicted position
    of an Trajectory at different times.

    Parameters
    ----------
    stack : `ImageStackPy`
        The stack of images to use.
    xvals : `list` of `int`
        The x-coordinate of the stamp center at each time.
    yvals : `list` of `int`
        The y-coordinate of the stamp center at each time.
    radius : `int`
        The stamp radius in pixels. The total stamp width = 2*radius+1.
    to_include : numpy.ndarray, optional
        A numpy array indicating which images to use. This can either be an array
        of bools, in which case it will be treated as a mask, or a list of integer indices
        for the images to use. If None uses all of images.

    Returns
    -------
    `list` of `np.ndarray`
        The stamps.
    """
    if isinstance(stack, ImageStackPy):
        img_data = stack.sci
    else:
        raise ValueError("Invalid image stack type.")

    # Create the stamps.
    stamps = extract_stamp_stack(img_data, xvals, yvals, radius, to_include=to_include)
    return stamps


def create_stamps_from_image_stack(stack, trj, radius, to_include=None):
    """Create a vector of stamps centered on the predicted position
    of an Trajectory at different times.

    Parameters
    ----------
    stack : `ImageStackPy`
        The stack of images to use.
    trj : Trajectory-like
        The trajectory to project to each time. This can be any object with attributes
        x, y, vx, and vy.
    radius : `int`
        The stamp radius in pixels. The total stamp width = 2*radius+1.
    to_include : numpy.ndarray, optional
        A numpy array indicating which images to use. This can either be an array
        of bools, in which case it will be treated as a mask, or a list of integer indices
        for the images to use. If None uses all of images.

    Returns
    -------
    `list` of `np.ndarray`
        The stamps.
    """
    # Predict the Trajectory's position.
    xvals = (trj.x + stack.zeroed_times * trj.vx + 0.5).astype(int)
    yvals = (trj.y + stack.zeroed_times * trj.vy + 0.5).astype(int)

    # Create the stamps.
    return create_stamps_from_image_stack_xy(stack, radius, xvals, yvals, to_include=to_include)


# -----------------------------------------------------------------------------
# --- Coadd Functions ---------------------------------------------------------
# -----------------------------------------------------------------------------


def _mask_all_nans(stack):
    """Mask out any pixels with NaNs at all times.

    Parameters
    ----------
    stack : `numpy.ndarray`
        A T x H x W sized array of data to coadd where T is the number
        of times, H is the image height, and W is the image width.
        Can also be a R x T x H x W sized block with one stack per trajectory.

    Returns
    -------
    stack : `numpy.ndarray`
        A new copy of the input stack with any columns that are all NaNs set to 0.0.
    """
    stack = np.asarray(stack)

    # Find pixels that are NaN at all times.
    no_pixel_valid = np.all(np.isnan(stack), axis=-3, keepdims=True)
    if np.any(no_pixel_valid):
        stack = stack.copy()
        stack[np.broadcast_to(no_pixel_valid, stack.shape)] = 0.0
    return stack


def _sum_valid(stack):
    """Compute the sum and the count of the non-NaN values at each pixel.

    Parameters
    ----------
    stack : `numpy.ndarray`
        A T x H x W sized array of data to coadd where T is the number
        of times, H is the image height, and W is the image width.
        Can also be a R x T x H x W sized block with one stack per trajectory.

    Returns
    -------
    total : `numpy.ndarray`
        A H x W sized array of the sums (R x H x W for a block).
    num_valid : `numpy.ndarray`
        An array of the number of values in each sum with the same shape as ``total``.
    """
    stack = np.ascontiguousarray(stack)
    if stack.dtype.kind != "f":
        stack = stack.astype(np.float64)
    out_shape = stack.shape[:-3] + stack.shape[-2:]

    num_stacks = int(np.prod(stack.shape[:-3]))
    total, num_valid = _sum_valid_block(stack.reshape((num_stacks,) + stack.shape[-3:]))
    return total.reshape(out_shape), num_valid.reshape(out_shape)


def coadd_sum(stack):
    """Generate the sum of all the stamps in the stack, ignoring NaNs.

    Parameters
    ----------
    stack : `numpy.ndarray`
        A T x H x W sized array of data to coadd where T is the number
        of times, H is the image height, and W is the image width.
        Can also be a R x T x H x W sized block with one stack per trajectory.

    Returns
    -------
    coadd : `numpy.ndarray`
        A H x W sized array of the coadded stamp (R x H x W for a block).
    """
    total, _ = _sum_valid(stack)
    return total


def coadd_mean(stack):
    """Generate the mean of all the stamps in the stack, ignoring NaNs.

    Parameters
    ----------
    stack : `numpy.ndarray`
        A T x H x W sized array of data to coadd where T is the number
        of times, H is the image height, and W is the image width.
        Can also be a R x T x H x W sized block with one stack per trajectory.

    Returns
    -------
    coadd : `numpy.ndarray`
        A H x W sized array of the coadded stamp (R x H x W for a block).
    """
    # A pixel with no valid values has a sum of zero, so dividing by one leaves it at zero.
    total, num_valid = _sum_valid(stack)
    return total / np.maximum(num_valid, 1)


def coadd_median(stack, device=None):
    """Generate the median of all the stamps in the stack, ignoring NaNs.

    Parameters
    ----------
    stack : `numpy.ndarray`
        A T x H x W sized array of data to coadd where T is the number
        of times, H is the image height, and W is the image width.
        Can also be a R x T x H x W sized block with one stack per trajectory.
    device : `torch.device`, optional
        The device to use for the computation. If None, uses the GPU when
        one is available and a sort on the CPU otherwise.

    Returns
    -------
    coadd : `numpy.ndarray`
        A H x W sized array of the coadded stamp (R x H x W for a block).
    """
    stack = np.asarray(stack)
    if stack.shape[-3] == 0:
        return np.zeros(stack.shape[:-3] + stack.shape[-2:], dtype=stack.dtype)
    if device is None and torch.cuda.is_available():
        device = "cuda"

    if device is None:
        # The sort puts the NaNs last, so the lower of the two middle values (matching
        # torch.nanmedian) sits at index (num_valid - 1) // 2.
        num_valid = np.count_nonzero(~np.isnan(stack), axis=-3, keepdims=True)
        ordered = np.sort(stack, axis=-3)
        coadd = np.take_along_axis(ordered, np.maximum(num_valid - 1, 0) // 2, axis=-3)
        coadd = np.squeeze(coadd, axis=-3)
        coadd[np.isnan(coadd)] = 0.0
        return coadd

    stack_tensor = torch.tensor(stack, device=device)
    coadd_tensor, _ = torch.nanmedian(stack_tensor, dim=-3)
    coadd_tensor[torch.isnan(coadd_tensor)] = 0.0
    return coadd_tensor.cpu().numpy()


def coadd_weighted(stack, var_stack):
    """Generate the variance weighted mean of all the stamps in the stack.

    Parameters
    ----------
    stack : `numpy.ndarray`
        A T x H x W sized array of data to coadd where T is the number
        of times, H is the image height, and W is the image width.
        Can also be a R x T x H x W sized block with one stack per trajectory.
    var_stack : `numpy.ndarray`
        An array of variance values corresponding to the science stack
        with the same shape.

    Returns
    -------
    coadd : `numpy.ndarray`
        A H x W sized array of the coadded stamp (R x H x W for a block).
    """
    stack = _mask_all_nans(stack)
    var_stack = np.asarray(var_stack)

    # Compute the pixels that are valid to use in the variance weighted computation.
    pix_valid = ~(np.isnan(stack) | np.isnan(var_stack) | (var_stack == 0.0))

    # Compute the weighted science values and the weights.
    weights = np.zeros(stack.shape)
    np.divide(1.0, var_stack, out=weights, where=pix_valid, dtype=np.float64)

    # Compute the variance weighted values of the science pixels.
    weighted_sci = np.zeros(stack.shape)
    np.multiply(stack, weights, out=weighted_sci, where=pix_valid, dtype=np.float64)
    weighted_sum = np.sum(weighted_sci, axis=-3)

    # Compute the scaling factor (sum of the weights) for each pixel.
    # If a pixel has no data, then use a large scaling factor to avoid divide by zero.
    sum_of_weights = np.sum(weights, axis=-3)
    sum_of_weights[sum_of_weights == 0.0] = 1e24

    return weighted_sum / sum_of_weights


# -----------------------------------------------------------------------------
# --- Compiled Functions ------------------------------------------------------
# -----------------------------------------------------------------------------


@jit(nopython=True)
def extract_stamp(img, x_val, y_val, radius):
    """Generate a single stamp as an numpy array from a given time index
    and centered on a given x, y location.

    Parameters
    ----------
    img : `np.array`
        The H x W array of image data.
    x_val : `int`
        The x value corresponding to the center pixel of the stamp.
    y_val : `int`
        The y value corresponding to the center pixel of the stamp..
    radius : `int`
        The radius of the stamp (in pixels). Must be >= 1.

    Returns
    -------
    stamp : numpy.ndarray
        A square (2 * radius + 1, 2 * radius + 1) matrix representing
        the stamp with NaNs anywhere there is no data.
    """
    img_height, img_width = img.shape

    # Compute the start and end x locations in the full image [x_img_s, x_img_e] and the
    # corresponding bounds in the stamp [x_stp_s, x_stp_e].
    x_img_s = 0 if x_val - radius < 0 else x_val - radius
    x_img_e = img_width if x_val + radius + 1 >= img_width else x_val + radius + 1
    x_width = x_img_e - x_img_s
    x_stp_s = x_img_s - (x_val - radius)
    x_stp_e = x_stp_s + x_width

    # Compute the start and end y locations in the full image [y_img_s, y_img_e] and the
    # corresponding bounds in the stamp [y_stp_s, y_stp_e].
    y_img_s = 0 if y_val - radius < 0 else y_val - radius
    y_img_e = img_height if y_val + radius + 1 >= img_height else y_val + radius + 1
    y_width = y_img_e - y_img_s
    y_stp_s = y_img_s - (y_val - radius)
    y_stp_e = y_stp_s + y_width

    # Create the stamp. Start with an array of NaN and then fill in whatever we cut
    # out of the image. Don't fill in anything if the stamp is completely off the image.
    stamp = np.full((2 * radius + 1, 2 * radius + 1), np.nan)
    if y_img_s <= y_img_e and x_img_s <= x_img_e:
        stamp[y_stp_s:y_stp_e, x_stp_s:x_stp_e] = img[y_img_s:y_img_e, x_img_s:x_img_e]
    return stamp


# Note that batching this over trajectories using a double loop (trjs and times)
# and writing into a single array does not help much. This is surprising because
# I would have expected compiling the outer loop to make a huge difference.
@jit(nopython=True)
def _extract_stamp_stack_np(imgs, x_vals, y_vals, radius, mask=None):
    """Generate a T x S x S sized array of stamps where T is the number
    of times to use and S is the stamp width (2 * radius + 1).

    Parameters
    ----------
    imgs : numpy.ndarray
        A single T x H x W array of image data, where T is the number of times,
        H is the image height, and W is the image width.
    x_vals : np.array of int
        The x values at the center of the stamp. Must be length T.
    y_vals : np.array of int
        The y values at the center of the stamp. Must be length T.
    radius : int
        The radius of the stamp. Must be >= 1.
    mask : numpy.ndarray, optional
        A numpy array of bools indicating which images to use. If None,
        uses all of the images.

    Returns
    -------
    stamp_stack : numpy.ndarray
        A T x (2*R+1) x (2*R+1) sized array where T is the number of times and R is
        the stamp radius.
    """
    num_times = len(imgs)
    num_stamps = num_times if mask is None else np.count_nonzero(mask)
    stamp_stack = np.full((num_stamps, 2 * radius + 1, 2 * radius + 1), np.nan)

    # Fill in each unmasked time step.
    current = 0
    for idx in range(num_times):
        if mask is None or mask[idx]:
            stamp_stack[current] = extract_stamp(imgs[idx], x_vals[idx], y_vals[idx], radius)
            current += 1
    return stamp_stack


@jit(nopython=True)
def _extract_stamp_stack_list(imgs, x_vals, y_vals, radius, mask=None):
    """Generate a length T list of S x S sized array of stamps where T is the number
    of times to use and S is the stamp width (2 * radius + 1).

    Parameters
    ----------
    imgs : list of numpy.ndarray
        A list of T arrays H x W  of image data where T is the number
        of times, H is the image height, and W is the image width.
    x_vals : np.array of int
        The x values at the center of the stamp. Must be length T.
    y_vals : np.array of int
        The y values at the center of the stamp. Must be length T.
    radius : int
        The radius of the stamp. Must be >= 1.
    mask : numpy.ndarray, optional
        A numpy array of bools indicating which images to use. If None,
        uses all of the images.

    Returns
    -------
    stamp_stack : list
        A length T list of S x S arrays where T is the number of times to use
        and S is the stamp width (2 * radius + 1).
    """
    num_times = len(imgs)
    stamp_stack = typed.List()

    # Fill in each unmasked time step.
    for idx in range(num_times):
        if mask is None or mask[idx]:
            stamp_stack.append(extract_stamp(imgs[idx], x_vals[idx], y_vals[idx], radius))
    return list(stamp_stack)


@jit(nopython=True)
def _extract_stamp_block(imgs, x_vals, y_vals, radius, mask):
    """Generate a R x T x S x S sized array of stamps where R is the number of
    trajectories, T is the number of times, and S is the stamp width (2 * radius + 1).

    Parameters
    ----------
    imgs : numpy.ndarray or list of numpy.ndarray
        Either a single T x H x W array of image data or a list of T arrays H x W
        of image data, where T is the number of times, H is the image height,
        and W is the image width.
    x_vals : np.array of int
        The R x T array of x values at the center of the stamps.
    y_vals : np.array of int
        The R x T array of y values at the center of the stamps.
    radius : int
        The radius of the stamp. Must be >= 1.
    mask : numpy.ndarray
        A R x T array of bools indicating which images to use for each trajectory.

    Returns
    -------
    block : numpy.ndarray
        A R x T x S x S sized array with NaNs anywhere there is no data
        or the image is not used.
    """
    num_res, num_times = x_vals.shape
    width = 2 * radius + 1
    block = np.empty((num_res, num_times, width, width), dtype=imgs[0].dtype)

    for r_idx in range(num_res):
        for t_idx in range(num_times):
            img = imgs[t_idx]

            # Compute the bounds of the stamp that overlap the image [x_s, x_e) and [y_s, y_e).
            x_img = x_vals[r_idx, t_idx] - radius
            y_img = y_vals[r_idx, t_idx] - radius
            x_s = max(0, -x_img)
            x_e = min(width, img.shape[1] - x_img)
            y_s = max(0, -y_img)
            y_e = min(width, img.shape[0] - y_img)

            if not mask[r_idx, t_idx] or x_s >= x_e or y_s >= y_e:
                block[r_idx, t_idx] = np.nan
                continue
            if x_s > 0 or x_e < width or y_s > 0 or y_e < width:
                block[r_idx, t_idx] = np.nan

            # Copy each row through 1-d views so the inner loop compiles to a block copy.
            for dy in range(y_s, y_e):
                src = img[y_img + dy, x_img + x_s : x_img + x_e]
                dst = block[r_idx, t_idx, dy, x_s:x_e]
                for dx in range(x_e - x_s):
                    dst[dx] = src[dx]
    return block


@jit(nopython=True)
def _sum_valid_block(block):
    """Sum the non-NaN values over the times of each stack in a block.

    Parameters
    ----------
    block : numpy.ndarray
        A R x T x H x W array of data, where R is the number of stacks,
        T is the number of times, H is the image height, and W is the image width.

    Returns
    -------
    total : numpy.ndarray
        A R x H x W array with the sum of the non-NaN values at each pixel.
    num_valid : numpy.ndarray
        A R x H x W array with the number of non-NaN values at each pixel.
    """
    num_res, num_times, height, width = block.shape
    total = np.zeros((num_res, height, width))
    num_valid = np.zeros((num_res, height, width), dtype=np.int64)

    for r_idx in range(num_res):
        for t_idx in range(num_times):
            for y in range(height):
                for x in range(width):
                    val = block[r_idx, t_idx, y, x]
                    if not np.isnan(val):
                        total[r_idx, y, x] += val
                        num_valid[r_idx, y, x] += 1
    return total, num_valid


@jit(nopython=True)
def _extract_curve_values(imgs, x_vals, y_vals):
    """Generate a R x T matrix of image values. This can be used with
    any type of stacked images (science, variance, psi, phi).

    Parameters
    ----------
    imgs : numpy.ndarray or list of numpy.ndarray
        A single T x H x W array of image data, where T is the number of times,
        H is the image height, and W is the image width.
    x_vals : np.array of int
        A length R x T array of predicted x positions, where R is the number of
        results and T is the number of times.
    y_vals : np.array of int
        A length R x T array of predicted y positions, where R is the number of
        results and T is the number of times.

    Returns
    -------
    values : numpy.ndarray
        A length T array where T is the number of times.
    """
    num_results = x_vals.shape[0]
    num_times = len(imgs)
    height, width = imgs[0].shape

    # Extract the values of the pixels that fall within the images.
    # We compile this function to speed up the nested loops.
    values = np.full((num_results, num_times), np.nan)
    for r_idx in range(num_results):
        for t_idx in range(num_times):
            x_i = x_vals[r_idx, t_idx]
            y_i = y_vals[r_idx, t_idx]
            if x_i >= 0 and x_i < width and y_i >= 0 and y_i < height:
                values[r_idx, t_idx] = imgs[t_idx][y_i, x_i]
    return values
