"""Match local spectra after resampling a measured reference sweep."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import hilbert

from pyofdr.utils.constants import C


def _frequency_grid(values, count):
    values = np.asarray(values, dtype=float)
    if values.shape != (count,) or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("frequencies must be a positive finite 1-D grid matching the signal")
    steps = np.diff(values)
    step = float(np.median(steps))
    tolerance = max(1e-7*abs(step), 8*np.spacing(np.max(values)))
    if step <= 0 or np.any(abs(steps-step) > tolerance):
        raise ValueError("linearize each sweep onto an increasing uniform frequency grid")
    return values, step


def _interpolate_reference(values, locations, half_width):
    indices = np.floor(locations).astype(int)[:, None]+np.arange(-half_width+1, half_width+1)
    if indices.min() < 0 or indices.max() >= len(values):
        raise ValueError("reference frequency margins do not cover the interpolation kernel")
    distance = locations[:, None]-indices
    window = np.i0(14.*np.sqrt(np.maximum(0., 1-(distance/half_width)**2)))/np.i0(14.)
    weights = np.sinc(distance)*window
    weights /= weights.sum(axis=1, keepdims=True)
    return np.sum(values[indices]*weights[..., None], axis=1)


def windowed_spectral_strain(beat_meas, beat_ref, frequency_meas, frequency_ref,
                             gauge_length, stride, *, max_strain, n=1.4682, p_e=.22,
                             guard_samples=0, half_width=24, search_points=81, window="hann"):
    """Estimate strain from real, frequency-linearized experimental sweeps.

    The measured reference is resampled at nu*(1 + (1-p_e)*strain), then
    transformed and range-gated in the same way as the measurement. Two real
    coefficients fit the reference and its Hilbert quadrature, allowing a
    common phase and amplitude change within each gauge. No fiber model or
    simulated optical field is used. Temperature must be fixed or corrected.

    Frequencies are absolute Hz, lengths are metres, and strain is dimensionless.
    n is the group index; p_e sets the calibrated spectral strain sensitivity.
    Use the same receiver settings for both scans. This quasistatic method
    assumes approximately uniform strain in each gauge and a coherent reference.
    The return must be sampled with some bandwidth margin below ADC Nyquist.

    The reference must extend beyond both measurement edges, including every
    trial shift and half_width interpolation samples. With equal recorded bands,
    guard_samples explicitly trims the measurement and reduces usable bandwidth.
    A wider reference keeps the original measurement bandwidth and spatial grid.
    A periodic Hann taper is applied after resampling to reduce distant leakage;
    this broadens the spatial point-spread function. window=None omits the taper.
    Measurement and resampled reference are demeaned on the same retained band
    before tapering, including the reference quadrature used by the fit.

    Returns centers, strain, relative_residual. Centers use the retained sweep's
    unpadded FFT grid; gauge length is rounded to its nearest bin count. Strain
    is NaN for blank, ambiguous or search-boundary fits. The residual is a
    normalized squared fit error, not an uncertainty bound or a fading guarantee.
    Discontinuities and out-of-gauge leakage can still bias a local estimate.
    search_points is a minimum; wide searches use a finer grid automatically.
    """
    arrays = []
    for value in (beat_meas, beat_ref):
        if np.iscomplexobj(value):
            raise ValueError("real ADC signals are required")
        value = np.asarray(value, dtype=float)
        if value.ndim != 1 or len(value) < 16 or not np.isfinite(value).all():
            raise ValueError("signals must be finite 1-D arrays with at least 16 samples")
        arrays.append(value)
    measured, reference = arrays
    frequency_meas, step = _frequency_grid(frequency_meas, len(measured))
    frequency_ref, reference_step = _frequency_grid(frequency_ref, len(reference))
    if not np.isclose(step, reference_step, rtol=1e-7, atol=0.):
        raise ValueError("reference and measurement must have the same frequency step")
    for name, value in (("n", n), ("gauge_length", gauge_length),
                        ("stride", stride), ("max_strain", max_strain)):
        if not np.isscalar(value) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if not np.isscalar(p_e) or not np.isfinite(p_e) or not 0 <= p_e < 1:
        raise ValueError("p_e must be finite and in [0, 1)")
    if window not in (None, "hann"):
        raise ValueError("window must be None or 'hann'")
    for name, value, minimum in (("guard_samples", guard_samples, 0),
                                  ("half_width", half_width, 8), ("search_points", search_points, 9)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if 2*guard_samples > len(measured)-16:
        raise ValueError("too few samples remain after trimming the measurement")

    stop = len(measured)-guard_samples
    measured = measured[guard_samples:stop]
    frequencies = frequency_meas[guard_samples:stop]
    locations = (frequencies-frequency_ref[0])/reference_step
    excursion = (1-p_e)*max_strain*frequencies/reference_step
    if (np.floor(locations-excursion).min()-half_width+1 < 0
            or np.floor(locations+excursion).max()+half_width >= len(reference)):
        raise ValueError("use a wider reference or trim more measurement samples to cover all trial shifts")
    spacing = C/(2*n*len(measured)*step)
    bins = int(round(gauge_length/spacing))
    half_count = (len(measured)+1)//2
    if not 4 <= bins <= half_count:
        raise ValueError("gauge must span at least four retained FFT bins and fit the reflectogram")
    hop = max(1, int(round(stride/spacing)))
    left, right = bins//2, bins-bins//2
    indices = np.arange(left, half_count-right+1, hop)
    centers = indices*spacing
    strain = np.full(len(centers), np.nan)
    residual = np.full(len(centers), np.nan)
    scale = max(np.max(abs(measured)), np.max(abs(reference)))
    if scale == 0:
        return centers, strain, residual
    reference = reference/scale
    reference = reference-np.mean(reference)
    measured = measured/scale
    measured = measured-np.mean(measured)
    quadratures = np.column_stack((reference, hilbert(reference).imag))
    taper = np.ones(len(measured)) if window is None else .5-.5*np.cos(2*np.pi*np.arange(len(measured))/len(measured))
    measured_spectrum = np.fft.fft(measured*taper)[:half_count]

    def template(microstrain):
        shifted_locations = locations+(1-p_e)*microstrain*1e-6*frequencies/reference_step
        shifted = _interpolate_reference(quadratures, shifted_locations, half_width)
        shifted = shifted-np.mean(shifted, axis=0)
        return np.fft.fft(shifted*taper[:, None], axis=0)[:half_count]

    bound = max_strain*1e6
    count = max(search_points, int(np.ceil(16*(1-p_e)*frequencies[-1]*max_strain/reference_step))+1)
    trials = np.linspace(-bound, bound, count)
    templates = [template(value) for value in trials]
    for slot, center in enumerate(indices):
        region = slice(center-left, center+right)
        b = measured_spectrum[region]
        b_scale = max(np.max(abs(b.real)), np.max(abs(b.imag)))
        if b_scale == 0:
            continue
        b = b/b_scale
        target = np.concatenate((b.real, b.imag))
        energy = np.dot(target, target)

        def cost(a):
            a = a[region]
            a_scale = max(np.max(abs(a.real)), np.max(abs(a.imag)))
            if a_scale == 0:
                return np.inf
            a = a/a_scale
            matrix = np.concatenate((a.real, a.imag))
            coefficients, _, rank, _ = np.linalg.lstsq(matrix, target, rcond=None)
            if rank < 2:
                return np.inf
            difference = target-matrix@coefficients
            return float(np.dot(difference, difference)/energy)

        errors = np.asarray([cost(value) for value in templates])
        finite = errors[np.isfinite(errors)]
        if len(finite) < 3 or np.ptp(finite) <= 1e-12:
            continue
        minimum = int(np.argmin(errors))
        if minimum == 0 or minimum == len(trials)-1:
            continue
        candidates = []
        for index in range(1, len(trials)-1):
            if errors[index] <= errors[index-1] and errors[index] <= errors[index+1]:
                fit = minimize_scalar(lambda value: cost(template(value)),
                    bounds=(trials[index-1], trials[index+1]), method="bounded",
                    options={"xatol": 1e-9})
                if fit.success and np.isfinite(fit.fun):
                    candidates.append((fit.fun, fit.x))
        candidates.sort()
        if not candidates:
            continue
        if len(candidates) > 1 and candidates[1][0]-candidates[0][0] <= 1e-10:
            continue
        residual[slot], value = candidates[0]
        strain[slot] = value*1e-6
    return centers, strain, residual


def average_acquisitions(acquisitions):
    """Average recorded ADC codes from a nonempty iterable of Acquisitions.

    Grids, clocks, channel shapes and available receiver/ADC calibration must
    agree. This function does not align scans or compensate phase drift.
    The caller must keep the optical return and strain stable during averaging.
    Float64 means retain fractional ADC codes without re-quantization. Existing
    means carry their acquisition counts as weights, so unequal batches can
    be combined. The result contains analysis data and calibration only;
    analog signals, simulated optical fields and prescribed states are unset.
    """
    from pyofdr.core.acquisition import Acquisition

    def recorded(acq, step):
        return next((row for row in reversed(acq.log) if row.get("step") == step), None)

    def calibration(acq):
        result = []
        for step, keys in (("adc", ("bits", "lsb_uV")),
                            ("filter", ("bandwidth_MHz", "cutoff_MHz"))):
            row = recorded(acq, step)
            result.append(None if row is None else tuple(row.get(key) for key in keys))
        return result

    first = None
    count, inputs = 0, 0
    try:
        iterator = iter(acquisitions)
    except TypeError as error:
        raise TypeError("pass a nonempty iterable of Acquisitions") from error
    for acq in iterator:
        if not isinstance(acq, Acquisition):
            raise TypeError("every averaged item must be an Acquisition")
        if acq.pretrigger_samples:
            raise ValueError("discard pending pretrigger samples before averaging")
        if acq.digital_main is None or acq.nu_inst is None:
            raise ValueError("averaging needs ADC data and calibrated optical frequencies")
        if np.iscomplexobj(acq.digital_main):
            raise ValueError("real ADC signals are required")
        data = np.asarray(acq.digital_main, dtype=np.float64)
        if data.ndim != 2 or data.shape[0] < 1 or data.shape[1] < 2 or not np.isfinite(data).all():
            raise ValueError("ADC data must have finite shape (cores, samples)")
        if acq.n_samples not in (0, data.shape[1]):
            raise ValueError("sample count does not match the ADC data")
        grid, step = _frequency_grid(acq.nu_inst, data.shape[1])
        for key, expected in (("frequency_step_hz", step), ("fft_sweep_range_hz", len(grid)*step)):
            value = getattr(acq, key)
            if not np.isfinite(value) or value < 0 or (value > 0 and not np.isclose(value, expected, rtol=1e-7, atol=0.)):
                raise ValueError(f"invalid averaging calibration: {key}")
        if not np.isfinite(acq.dt) or acq.dt < 0 or not np.isfinite(acq.fft_dz) or acq.fft_dz < 0:
            raise ValueError("invalid ADC clock or spatial calibration")
        if first is None:
            first = acq
            frequency_step = step
            frequencies = grid.copy()
            total = np.zeros(data.shape, dtype=np.float64)
            fft_spacing = acq.fft_dz
            signature = calibration(acq)
        else:
            tolerance = 8*np.spacing(max(np.max(grid), np.max(frequencies)))
            if data.shape != total.shape or grid.shape != frequencies.shape:
                raise ValueError("averaged acquisitions must have the same channel and sample counts")
            if not np.allclose(grid, frequencies, rtol=0., atol=tolerance):
                raise ValueError("align optical frequency grids before averaging")
            if not np.isclose(acq.dt, first.dt, rtol=1e-8, atol=0.):
                raise ValueError("averaged acquisitions must use the same ADC clock")
            if fft_spacing > 0 and acq.fft_dz > 0 and not np.isclose(fft_spacing, acq.fft_dz, rtol=1e-7, atol=0.):
                raise ValueError("averaged acquisitions have different spatial calibration")
            if fft_spacing == 0:
                fft_spacing = acq.fft_dz
            if calibration(acq) != signature:
                raise ValueError("averaged acquisitions need matching ADC scale and receiver metadata")
        previous = recorded(acq, "adc_average")
        weight = 1 if previous is None else previous.get("n_acquisitions")
        if isinstance(weight, bool) or not isinstance(weight, (int, np.integer)) or weight < 1:
            raise ValueError("invalid acquisition count in an existing ADC mean")
        total += data*weight
        count += int(weight)
        inputs += 1
    if first is None:
        raise ValueError("cannot average an empty acquisition collection")
    logs = []
    for name in ("filter", "adc"):
        row = recorded(first, name)
        if row is not None:
            logs.append(dict(row))
    logs.append(dict(step="adc_average", n_acquisitions=count, n_inputs=inputs))
    return Acquisition(n_samples=total.shape[1], dt=first.dt,
        t=np.arange(total.shape[1])*first.dt if first.dt > 0 else None,
        nu_inst=frequencies, frequency_step_hz=frequency_step, fft_sweep_range_hz=total.shape[1]*frequency_step,
        fft_dz=fft_spacing, digital_main=total/count, log=logs)


def estimate_strain(measurement, reference, gauge_length, stride, *, max_strain,
                    core=0, n=1.4682, p_e=.22, guard_samples=0, half_width=24,
                    search_points=81, window="hann"):
    """Match Acquisitions or two collections of recorded sweeps.

    Uses only digital_main, nu_inst and acquisition calibration. Experimental
    recordings can populate these fields without any fiber model or response.
    nu_inst must describe the calibrated, frequency-linearized ADC samples.
    Each collection is averaged in ADC codes before the spectral fit. Measurement
    and reference can have different numbers of sweeps, or either can be a single
    Acquisition. Coherent scans must already be aligned and phase-stable.
    Returns range centers, strain and relative fit residual for the chosen core.
    """
    from pyofdr.core.acquisition import Acquisition

    if isinstance(core, bool) or not isinstance(core, (int, np.integer)) or core < 0:
        raise ValueError("core must be a nonnegative integer")
    if not np.isscalar(n) or not np.isfinite(n) or n <= 0:
        raise ValueError("n must be finite and positive")
    if not isinstance(measurement, Acquisition):
        measurement = average_acquisitions(measurement)
    if not isinstance(reference, Acquisition):
        reference = average_acquisitions(reference)
    signals, frequencies = [], []
    for label, acquisition in (("measurement", measurement), ("reference", reference)):
        if not isinstance(acquisition, Acquisition):
            raise TypeError(f"{label} must be an Acquisition; load HDF5 data with load_sweep first")
        if acquisition.pretrigger_samples:
            raise ValueError(f"{label} still contains pending pretrigger samples")
        if acquisition.digital_main is None or acquisition.nu_inst is None:
            raise ValueError(f"{label} needs ADC data and calibrated optical frequencies")
        data = np.asarray(acquisition.digital_main)
        if data.ndim != 2 or core >= data.shape[0]:
            raise ValueError(f"{label} does not contain the requested core")
        if acquisition.n_samples not in (0, data.shape[1]):
            raise ValueError(f"{label} sample count does not match its ADC data")
        grid, step = _frequency_grid(acquisition.nu_inst, data.shape[1])
        expected = {"frequency_step_hz": step, "fft_sweep_range_hz": len(grid)*step,
                    "fft_dz": C/(2*n*len(grid)*step)}
        for key, value in expected.items():
            saved = getattr(acquisition, key)
            if not np.isfinite(saved) or saved < 0:
                raise ValueError(f"invalid {label} {key}")
            if saved > 0 and not np.isclose(saved, value, rtol=1e-7, atol=0.):
                raise ValueError(f"{label} {key} disagrees with the frequency grid or group index")
        if not np.isfinite(acquisition.dt) or acquisition.dt < 0:
            raise ValueError(f"invalid {label} ADC interval")
        signals.append(data[core])
        frequencies.append(grid)
    if measurement.dt > 0 and reference.dt > 0 and not np.isclose(measurement.dt, reference.dt, rtol=1e-8, atol=0.):
        raise ValueError("measurement and reference must use the same ADC clock")
    filters = [next((row for row in reversed(acq.log) if row.get("step") == "filter"), {})
        for acq in (measurement, reference)]
    for key in ("bandwidth_MHz", "cutoff_MHz"):
        if key in filters[0] and key in filters[1] and filters[0][key] != filters[1][key]:
            raise ValueError("measurement and reference must use the same receiver filter")
    return windowed_spectral_strain(signals[0], signals[1], frequencies[0], frequencies[1],
        gauge_length, stride, max_strain=max_strain, n=n, p_e=p_e, guard_samples=guard_samples,
        half_width=half_width, search_points=search_points, window=window)
