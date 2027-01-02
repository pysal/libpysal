"""kernels.py

This module defines a collection of common kernel functions used for
distance-based weighting in spatial analysis, nonparametric regression,
and density estimation.

Each kernel function takes as input an array of distances and a
bandwidth parameter and returns an array of values for the kernel
evaluated over the distances with the specified bandwidth.

A general ``kernel()`` dispatcher is provided to apply a named kernel or a
user-supplied callable.

Available kernels:
    - ``triangular``
    - ``parabolic`` (Epanechnikov)
    - ``gaussian``
    - ``bisquare`` (quartic)
    - ``tricube``
    - ``cosine``
    - ``exponential``
    - ``boxcar`` (also available as ``uniform`` or ``discrete``)
    - ``identity`` (raw distances)

Mathematical Formulation
------------------------

All kernels are evaluated as:

.. math::

    K(z), \\quad \\text{where} \\ z = \\frac{d}{h}

- :math:`d` is the distance.
- :math:`h` is the kernel bandwidth.
- For :math:`z > 1`, all kernels return :math:`K(z) = 0`.

"""

import numpy


def _scale(distances, bandwidth):
    """
    Divide distances by the bandwidth, resolving bandwidths of zero.

    A bandwidth of zero arises when the bandwidth is the distance to a neighbor
    at the same location. The ratio is then taken to be its limit as the bandwidth
    shrinks to zero: 0 at a distance of zero, and infinity at any other distance.

    Parameters
    ----------
    distances : float or ndarray
        Array of distances.
    bandwidth : float or ndarray
        Bandwidth parameter, broadcastable against ``distances``.

    Returns
    -------
    ndarray
        Scaled distances.

    Examples
    --------
    Only the first observation has a bandwidth of zero:

    >>> _scale(numpy.array([0, 0, 1]), numpy.array([0, 2, 2]))
    array([0. , 0. , 0.5])

    All observations have a bandwidth of zero:

    >>> _scale(numpy.array([0, 0, 1]), 0)
    array([ 0.,  0., inf])
    """
    distances = numpy.asarray(distances)
    bandwidth = numpy.asarray(bandwidth)
    degenerate = bandwidth == 0
    if not degenerate.any():
        return distances / bandwidth
    return numpy.where(
        degenerate,
        numpy.where(distances == 0, 0.0, numpy.inf),
        distances / numpy.where(degenerate, 1, bandwidth),
    )


def _trim(d, bandwidth):
    """
    Normalize and clip distances to the range [0, 1].

    Parameters
    ----------
    d : ndarray
        Array of distances.
    bandwidth : float
        Bandwidth parameter.

    Returns
    -------
    ndarray
        Clipped and normalized distances.
    """
    return numpy.clip(_scale(numpy.abs(d), bandwidth), 0, 1)


def _triangular(distances, bandwidth):
    """
    Triangular kernel function.

    Parameters
    ----------
    distances : ndarray
        Array of distances.
    bandwidth : float
        Kernel bandwidth.

    Returns
    -------
    ndarray
        Triangular kernel weights.
    """
    return 1 - _trim(distances, bandwidth)


def _parabolic(distances, bandwidth):
    """
    Parabolic (Epanechnikov) kernel function.

    Parameters
    ----------
    distances : ndarray
        Array of distances.
    bandwidth : float
        Kernel bandwidth.

    Returns
    -------
    ndarray
        Parabolic kernel weights.
    """
    z = _trim(distances, bandwidth)
    return 0.75 * (1 - z**2)


def _gaussian(distances, bandwidth):
    """
    Gaussian kernel function (truncated at z=1).

    Parameters
    ----------
    distances : ndarray
        Array of distances.
    bandwidth : float
        Kernel bandwidth.

    Returns
    -------
    ndarray
        Gaussian kernel weights.
    """
    z = _scale(distances, bandwidth)
    exponent_term = -0.5 * (z**2)
    c = 1 / numpy.sqrt(2 * numpy.pi)
    k = c * numpy.exp(exponent_term)
    return k


def _bisquare(distances, bandwidth):
    """
    Bisquare (quartic) kernel function.

    Parameters
    ----------
    distances : ndarray
        Array of distances.
    bandwidth : float
        Kernel bandwidth.

    Returns
    -------
    ndarray
        Bisquare kernel weights.
    """
    z = numpy.clip(_scale(distances, bandwidth), 0, 1)
    return (15 / 16) * (1 - z**2) ** 2


def _tricube(distances, bandwidth):
    """
    Tricube kernel function.

    Parameters
    ----------
    distances : ndarray
        Array of distances.
    bandwidth : float
        Kernel bandwidth.

    Returns
    -------
    ndarray
        Tricube kernel weights.
    """
    z = numpy.clip(_scale(distances, bandwidth), 0, 1)
    return (70 / 81) * (1 - z**3) ** 3


def _cosine(distances, bandwidth):
    """
    Cosine kernel function.

    Parameters
    ----------
    distances : ndarray
        Array of distances.
    bandwidth : float
        Kernel bandwidth.

    Returns
    -------
    ndarray
        Cosine kernel weights.
    """
    z = numpy.clip(_scale(distances, bandwidth), 0, 1)
    return (numpy.pi / 4) * numpy.cos(numpy.pi / 2 * z)


def _exponential(distances, bandwidth):
    """
    Exponential kernel function, truncated at z=1.

    Parameters
    ----------
    distances : ndarray
        Array of distances.
    bandwidth : float
        Kernel bandwidth.

    Returns
    -------
    ndarray
        Exponential kernel weights.
    """
    z = _scale(distances, bandwidth)
    return numpy.exp(-z)


def _boxcar(distances, bandwidth):
    """
    Boxcar (uniform) kernel function.

    Parameters
    ----------
    distances : ndarray
        Array of distances.
    bandwidth : float
        Kernel bandwidth.

    Returns
    -------
    ndarray
        Binary weights: 1 if distance < bandwidth, else 0. If the bandwidth is
        zero, the weight is 1 at a distance of zero.
    """
    distances = numpy.asarray(distances)
    bandwidth = numpy.asarray(bandwidth)
    coincident = (distances == 0) & (bandwidth == 0)
    return ((distances < bandwidth) | coincident).astype(float)


def _identity(distances, _):
    """
    Identity kernel (no weighting, returns raw distances).

    Parameters
    ----------
    distances : ndarray
        Array of distances.
    _ : float
        Unused bandwidth parameter.

    Returns
    -------
    ndarray
        The raw input distances.
    """
    return distances


_kernel_functions = {
    "triangular": _triangular,
    "parabolic": _parabolic,
    "gaussian": _gaussian,
    "bisquare": _bisquare,
    "tricube": _tricube,
    "cosine": _cosine,
    "boxcar": _boxcar,
    "discrete": _boxcar,
    "uniform": _boxcar,
    "exponential": _exponential,
    "identity": _identity,
    None: _identity,
}


def kernel(distances, bandwidth, kernel="gaussian", taper=True, decay=False):
    """Evaluate a kernel function over a distance array.

    Parameters
    ----------
    distances : ndarray
        Array of distances.
    bandwidth : float or ndarray
        Kernel bandwidth. An array gives each distance its own bandwidth and has
        to be broadcastable against ``distances``.
    kernel : str or callable, optional
        The kernel function to use. If a string, must be one of the predefined
        kernel names: 'triangular', 'parabolic', 'gaussian', 'bisquare',
        'tricube', 'cosine', 'boxcar', 'discrete', 'uniform', 'exponential',
        'identity'. 'discrete' and 'uniform' are aliases of 'boxcar'.
        If callable, it should have the signature `(distances, bandwidth)`.
        If None, the 'identity' kernel is used.
    taper : bool (default: True)
        Set kernel = 0 for all distances exceeding the bandwith. To
        evaluate kernel beyond bandwith set taper=False.
    decay : bool (default: False)
        whether to calculate the kernel using the decay formulation.
        In the decay form, a kernel measures the distance decay in
        similarity between observations. It varies from from maximal
        similarity (1) at a distance of zero to minimal similarity (0
        or negative) at some very large (possibly infinite) distance.
        Otherwise, kernel functions are treated as proper
        volume-preserving probability distributions.

    Returns
    -------
    ndarray
        Kernel function evaluated at distance values.

    Notes
    -----
    A bandwidth can be zero, e.g. when it is the distance to a nearest neighbor
    at the same location. Built-in kernels then return their usual value at a
    distance of zero for coincident observations, and a weight of zero (up to
    floating point precision) for any other distance. The identity kernel ignores
    the bandwidth, and callables have to handle a bandwidth of zero themselves.
    """
    if isinstance(kernel, str) and kernel not in _kernel_functions:
        raise ValueError(
            f"Invalid kernel '{kernel}'. "
            f"Supported kernels are: {list(_kernel_functions.keys())}, "
            "None, or a callable."
        )
    if callable(kernel):
        func = kernel
    elif kernel is None:
        func = _kernel_functions[None]
    elif isinstance(kernel, str):
        func = _kernel_functions[kernel]
    else:
        raise ValueError("kernel must be either a valid string, None, or a callable.")

    k = func(distances, bandwidth)
    if taper is True:
        # pandas 3.0 Copy-on-Write consequence
        k = k.copy()
        k[distances > bandwidth] = 0.0
    elif isinstance(taper, (float, int)) and not isinstance(taper, bool):
        # pandas 3.0 Copy-on-Write consequence
        k = k.copy()
        k[distances > taper] = 0.0

    if decay:
        k /= func(0.0, bandwidth)
    return k
