from matplotlib import pyplot as plt
import numpy as np
from config import *
from scipy.linalg import toeplitz
from utils.determine_aif import gamma_variate
from utils.boxNLR import boxNLR


def relu_abs(values):
    """ReLU-like non-negativity constraint that preserves positive magnitudes.

    Negative values are clipped to zero, while non-negative values are kept as
    absolute magnitudes. For real-valued perfusion residues this is equivalent
    to max(values, 0), but the explicit abs() keeps the intent clear.
    """
    values = np.asarray(values)
    return np.where(values > 0, np.abs(values), 0.0)

def extract_ctc(volume_list, mask, bolus_threshold=0.02):
    """
    Robust CTC extraction + bolus detection based on smoothed derivative.
    """

    # ----------------------------
    # 1. MRP inversion if needed
    # ----------------------------
    if IMAGE_TYPE == 'mrp':
        global_max = max(np.max(vol) for vol in volume_list)
        global_min = min(np.min(vol) for vol in volume_list)
        volume_list = [global_max + global_min - vol for vol in volume_list]

    # ----------------------------
    # 2. Mean signal in brain
    # ----------------------------
    mask_bool = mask.astype(bool)
    signal = np.array([vol[mask_bool].mean() for vol in volume_list])

    # ----------------------------
    # 3. Normalize (relative change)
    # ----------------------------
    baseline = np.mean(signal[:3])  # early baseline robust
    norm_signal = (signal - baseline) / (baseline + 1e-8)

    # ----------------------------
    # 4. Smooth signal (VERY important)
    # ----------------------------
    smooth_signal = np.convolve(norm_signal, np.ones(3)/3, mode='same')

    # ----------------------------
    # 5. Derivative (true bolus rise)
    # ----------------------------
    derivative = np.diff(smooth_signal, prepend=smooth_signal[0])

    # ----------------------------
    # 6. Detect sustained rise
    # ----------------------------
    for t in range(2, len(derivative) - 2):
        window = derivative[t:t+3]

        # condition: sustained positive rise
        if np.all(window > bolus_threshold):
            s0_index = t
            break
    else:
        # fallback: max slope
        s0_index = int(np.argmax(derivative))

    # ----------------------------
    # 7. Pre-contrast baseline index
    # ----------------------------
    s0_index = max(0, s0_index - 1)

    # ----------------------------
    # 8. Baseline volume
    # ----------------------------
    volumes = np.stack(volume_list, axis=0)

    s0 = np.mean(volumes[:s0_index + 1], axis=0)
    
    if SUPERVISED == True  :
        s0_index = select_s0(signal, s0_index)

    # ----------------------------
    # 9. CTP / MRP conversion
    # ----------------------------
    if IMAGE_TYPE == 'ctp':
        volumes = volumes - s0[np.newaxis, ...]
    else:
        epsilon = 1e-8
        s0_safe = np.where(s0 == 0, epsilon, s0)
        ratio = volumes / s0_safe[np.newaxis, ...]
        ratio = np.maximum(ratio, epsilon)
        volumes = (1 / ECHO_TIME) * np.log(ratio)

    # ----------------------------
    # 10. Mask
    # ----------------------------
    volumes = volumes * mask[np.newaxis, ...]
    volume_list = [volumes[i] for i in range(volumes.shape[0])]

    return volume_list, s0_index, norm_signal


def select_s0(signal, auto_s0):
    fig, ax = plt.subplots()

    ax.plot(signal)
    ax.axvline(auto_s0, color='r', linestyle='--')

    selected = [auto_s0]

    def onclick(event):
        if event.xdata is None:
            return

        selected[0] = int(round(event.xdata))

        ax.clear()
        ax.plot(signal)
        ax.axvline(selected[0], color='g', linestyle='--')
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect('button_press_event', onclick)

    plt.title("Click on bolus start (S0)")
    plt.show()

    return selected[0]

def generate_ttp(ctc_volumes, time_index, s0_index, mask, outside_value=-1, delay_reference="s0"):
    """
    Generate the Time to Peak (TTP) map from contrast time curves (ctc).

    By default this returns a delay-corrected TTP:

        TTP_corr = t_peak - t_reference

    where t_reference is the bolus-arrival reference time. In this codebase the
    natural reference is the first-contrast estimate s0_index, so the map is
    measured relative to the bolus start instead of the scan start.

    Parameters:
        - ctc_volumes (list): List of 3D nd.array volumes (z,y,x) representing contrast time curves.
        - time_index (list): Time values corresponding to each frame in ctc_volumes.
        - s0_index (int): Index of the estimated bolus start / first-contrast frame.
        - mask (nd.array): Binary 3D nd.array (z,y,x) of the brain mask.
        - outside_value (int or float, optional): Value assigned to voxels outside the brain mask.
        - delay_reference (str or float or int, optional):
            * "s0" (default): subtract time_index[s0_index]
            * numeric value: subtract this time value directly
            * None: return absolute peak time without correction

    Returns
        - TTP (nd.array): 3D nd.array (z,y,x) with delay-corrected time to peak in the
          same units as time_index.
    """
    # Convert the list of 3D arrays to one 4D array
    ctc_volumes = np.stack(ctc_volumes, axis=0)
    time_index = np.asarray(time_index, dtype=float)

    if ctc_volumes.shape[0] != len(time_index):
        raise ValueError(
            f"ctc_volumes has {ctc_volumes.shape[0]} time points but time_index has {len(time_index)} entries."
        )
    if not (0 <= s0_index < len(time_index)):
        raise ValueError(f"s0_index={s0_index} is out of bounds for time_index of length {len(time_index)}.")

    # Use only post-bolus frames for the peak search, but keep absolute times available.
    ctc_post = ctc_volumes[s0_index:, :, :, :]
    time_post = time_index[s0_index:]

    # Find the time of maximum enhancement for each voxel.
    peak_time = time_post[ctc_post.argmax(axis=0)]

    # Determine the reference delay to subtract.
    if delay_reference is None:
        delay = 0.0
    elif delay_reference == "s0":
        delay = float(time_index[s0_index])
    else:
        delay = float(delay_reference)

    # Delay-corrected TTP.
    ttp = peak_time - delay

    # Set voxels outside brain mask to specified outside value.
    ttp = ttp.astype(np.float64)
    ttp[mask == 0] = outside_value
    
    return ttp



def generate_perfusion_maps(ctc_volumes, time_index, mask, aif_properties, method='bcSVD1', SVD_truncation_threshold=0.1, oSVD_OI_threshold=0.035, outside_value=-1, rho=1.05, hcf=0.73):
    """
    Generate perfusion maps (MTT, CBV, CBF, Tmax) from contrast time curves (CTC) via deconvolution with the arterial input function (AIF).
    This function supports multiple SVD-based deconvolution methods.
    Additionally, there is the option to use the box-shaped model with non-linear regression optimization,
    as described in Bennink et al. (2004) (https://doi.org/10.1117/1.JMI.3.2.026003). Though this method is still a work in progress.

    Parameters: 
        - ctc_volumes (list): List of 3D nd.arrays (z,y,x) representing contrast time curves.
        - time_index (list): list of time indexes corresponding to the ctc_volumes.
        - mask (nd.array): 3D binary brain mask (z,y,x).
        - aif_properties (nd.array): 1D array with 4 elements representing the parameters of the fitted gamma variate function for the AIF.
        - method (str, optional): Which deconvolution method to use, either 'bcSVD1', 'bcSVD2', 'SVD', 'oSVD', or 'boxNLR'
        - SVD_truncation_threshold (float, optional): threshold for svd regularization as fraction of maximum singular value
        - oSVD_OI_threshold (float, optional): threshold for oscillation index in oSVD method 
        - outside_value (float, optional): Value assigned to voxels outside the brain mask 
        - rho (float, optional): Tissue density in g/ml 
        - hcf (float, optional): Hematocrit correction factor 
    Returns:
        - mtt (nd.array): 3D array (z,y,x) containing the Mean Transit Time in seconds
        - cbv (nd.array): 3D array (z,y,x) containing the Cerebral Blood Volume in ml/100g 
        - cbf (nd.array): 3D array (z,y,x) containing the Cerebral Blood Flow in ml/100g/min
        - tmax (nd.array): 3D array (z,y,x) containing the Time to maximum of residue function in seconds
    """
        
    if method not in ['SVD', 'bcSVD1', 'bcSVD2', 'oSVD', 'boxNLR']:
        raise ValueError("Invalid method. Choose either 'SVD', 'bcSVD1', 'bcSVD2', 'oSVD', or 'boxNLR'.")

    # Generate AIF with the gamma variate function and the provided parameters
    aif = gamma_variate(time_index, *aif_properties)
    
    # Calculate time step for numerical integration
    deltaT = np.mean(np.diff(time_index))

    # Get number of time points
    nr_timepoints = len(time_index)  

    # Construct convolution matrix G based on selected deconvolution method
    if method == 'SVD':
        # Original SVD method using standard Toeplitz matrix
        G = toeplitz(aif, np.zeros(nr_timepoints))
        ctc_volumes_pad = ctc_volumes

    if method == 'bcSVD1':
        # Block-circulant SVD method 1 with Simpson's rule integration
        colG = np.zeros(2 * nr_timepoints)
        colG[0] = aif[0]
        
        # Apply Simpson's rule for numerical integration at boundaries
        colG[nr_timepoints - 1] = (aif[nr_timepoints - 2] + 4 * aif[nr_timepoints - 1]) / 6
        colG[nr_timepoints] = aif[nr_timepoints - 1] / 6
        
        # Apply Simpson's rule for interior points
        for k in range(1, nr_timepoints - 1):
            colG[k] = (aif[k - 1] + 4 * aif[k] + aif[k + 1]) / 6

        # Construct row vector for circulant matrix
        rowG = np.zeros(2 * nr_timepoints)
        rowG[0] = colG[0]
        for k in range(1, 2 * nr_timepoints):
            rowG[k] = colG[2 * nr_timepoints - k]

        # Create block-circulant matrix
        G = toeplitz(colG, rowG)
   
        # Pad contrast data by doubling temporal dimension
        ctc_volumes_pad = np.pad(ctc_volumes, [(0, len(ctc_volumes)),] + [(0, 0)] * 3)
   
    if method == 'bcSVD2':
        # Block-circulant SVD method 2 with manual matrix construction
        cmat = np.zeros([nr_timepoints, nr_timepoints])
        B = np.zeros([nr_timepoints, nr_timepoints])
        
        # Build circulant and anti-circulant blocks
        for i in range(nr_timepoints):
            for j in range(nr_timepoints):
                if i == j:
                    cmat[i, j] = aif[0]
                elif i > j:
                    cmat[i, j] = aif[(i - j)]
                else:
                    B[i, j] = aif[nr_timepoints - (j - i)]
        
        # Construct 2x2 block matrix
        G = np.vstack([np.hstack([cmat, B]), np.hstack([B, cmat])])
        
        # Pad contrast data by doubling temporal dimension
        ctc_volumes_pad = np.pad(ctc_volumes, [(0, len(ctc_volumes)),] + [(0, 0)] * 3)
    
    if method == 'oSVD':
        # Oscillation index SVD method with adaptive regularization
        # Uses block-circulant matrix construction similar to bcSVD1
        colG = np.zeros(2 * nr_timepoints)
        colG[0] = aif[0]
        
        # Apply Simpson's rule for numerical integration at boundaries
        colG[nr_timepoints - 1] = (aif[nr_timepoints - 2] + 4 * aif[nr_timepoints - 1]) / 6
        colG[nr_timepoints] = aif[nr_timepoints - 1] / 6
        
        # Apply Simpson's rule for interior points
        for k in range(1, nr_timepoints - 1):
            colG[k] = (aif[k - 1] + 4 * aif[k] + aif[k + 1]) / 6

        # Construct row vector for circulant matrix
        rowG = np.zeros(2 * nr_timepoints)
        rowG[0] = colG[0]
        for k in range(1, 2 * nr_timepoints):
            rowG[k] = colG[2 * nr_timepoints - k]

        # Create block-circulant matrix
        G = toeplitz(colG, rowG)
   
        # Pad contrast data by doubling temporal dimension
        ctc_volumes_pad = np.pad(ctc_volumes, [(0, len(ctc_volumes)),] + [(0, 0)] * 3)
        
        # Use oSVD-specific processing instead of standard SVD approach
        mtt, cbv, cbf, tmax = oSVD(ctc_volumes_pad, G, deltaT, mask, oSVD_OI_threshold, nr_timepoints, outside_value, rho, hcf, time_index)
        return mtt, cbv, cbf, tmax

    if method == 'boxNLR':
        mtt, cbv, cbf, tmax = boxNLR(ctc_volumes, aif, deltaT, mask, outside_value=-1)
        return mtt, cbv, cbf, tmax


    # Perform SVD decomposition on scaled convolution matrix
    U, S, V = np.linalg.svd(G * deltaT)
    
    # Apply threshold-based regularization to singular values
    thres = SVD_truncation_threshold * np.max(S)
    filteredS = 1 / (S + 1e-5)  # Add small epsilon to avoid division by zero
    filteredS[S < thres] = 0  # Zero out small singular values below threshold
    
    # Reconstruct pseudo-inverse matrix using filtered singular values
    Ginv = V.T @ np.diag(filteredS) @ U.T
    
    # Perform deconvolution to obtain residue function R
    R = relu_abs(np.einsum('ab, bcde->acde', Ginv, ctc_volumes_pad))
    
    # Truncate residue function to original temporal length
    R = R[:nr_timepoints] 
    
    # Calculate perfusion parameters from residue function
    # CBF: Maximum of residue function scaled by physiological constants (ml/100g/min)
    cbf = hcf / rho * R.max(axis=0) * 60 * 100
    # CBV: Area under residue function scaled by physiological constants (ml/100g)
    cbv = hcf / rho * R.sum(axis=0) * 100
    # MTT: Mean transit time calculated as CBV/CBF ratio (seconds)
    mtt = np.divide(cbv, cbf, out=np.zeros_like(cbv), where=cbf!=0) * 60

    # Calculate time to maximum of residue function (tmax)
    time_index = np.asarray(time_index, dtype=float)
    tmax = time_index[R.argmax(axis=0)]
    tmax = tmax.astype(np.float64)
    
    # Apply brain mask to set outside values for all perfusion maps
    tmax[mask == 0] = outside_value
    cbv[mask == 0] = outside_value
    cbf[mask == 0] = outside_value
    mtt[mask == 0] = outside_value

    return mtt, cbv, cbf, tmax


def oSVD(ctc_volumes_pad, G, deltaT, mask, oSVD_OI_threshold, nr_timepoints, outside_value, rho, hcf, time_index):
    """
    Helper function to generate perfusion maps using the oSVD method.
    
    This function implements the oscillation index SVD method which adaptively selects
    the optimal SVD truncation threshold for each voxel based on minimizing oscillations
    in the residue function.
    
    Parameters:
        - ctc_volumes_pad (np.array): 4D array of padded contrast time curves
        - G (np.array): Block-circulant convolution matrix 
        - deltaT (float): Time step for numerical integration
        - mask (np.array): 3D binary brain mask
        - oSVD_OI_threshold (float): Oscillation index threshold
        - nr_timepoints (int): Number of original timepoints
        - outside_value (float): Value for voxels outside mask
        - rho (float): Tissue density
        - hcf (float): Hematocrit correction factor
        - time_index (list): Time indices
        
    Returns:
        - mtt, cbv, cbf, tmax: Perfusion parameter maps
    """
    
    # Perform SVD decomposition on scaled convolution matrix
    U, S, V = np.linalg.svd(G * deltaT)
    
    # Initialize output arrays
    z, y, x = mask.shape
    cbf = np.zeros((z, y, x))
    cbv = np.zeros((z, y, x))
    mtt = np.zeros((z, y, x))
    tmax = np.zeros((z, y, x))
    
    # Process each voxel individually for adaptive threshold selection
    pixel_count = 0
    total_pixels = np.sum(mask)
    
    for zi in range(z):
        for yi in range(y):
            for xi in range(x):
                if mask[zi, yi, xi]:
                    pixel_count += 1
                    
                    # Print progress every 1000 pixels
                    if pixel_count % 1000 == 0:
                        percentage = (pixel_count / total_pixels) * 100
                        print(f"Processing pixel {pixel_count}/{total_pixels} ({percentage:.1f}%)")
                    
                    # Extract concentration time curve for current voxel
                    vett_conc = ctc_volumes_pad[:, zi, yi, xi]
                    
                    # Find optimal threshold using oscillation index
                    best_residue = None
                    
                    # Test thresholds from 5% to 95% of maximum singular value
                    for threshold_percent in range(5, 100, 5):
                        threshold = (threshold_percent / 100.0) * S[0]
                        
                        # Create filtered inverse matrix
                        filtered_S = 1.0 / (S + 1e-5)
                        filtered_S[S < threshold] = 0
                        G_inv = V.T @ np.diag(filtered_S) @ U.T
                        
                        # Calculate residue function
                        residue = G_inv @ vett_conc
                        residue = relu_abs(residue)
                        
                        # Calculate oscillation index
                        oscillation = 0.0
                        L = len(residue)
                        for j in range(2, L):
                            oscillation += abs(residue[j] - 2*residue[j-1] + residue[j-2])
                        
                        max_residue = np.max(residue)
                        if max_residue > 0:
                            OI = (1.0 / L) * (1.0 / max_residue) * oscillation
                        else:
                            OI = float('inf')
                        
                        # Use this threshold if oscillation index is below threshold
                        if OI < oSVD_OI_threshold:
                            best_residue = residue
                            break
                    
                    # If no threshold met criteria, use the most restrictive one
                    if best_residue is None:
                        threshold = 0.95 * S[0]
                        filtered_S = 1.0 / (S + 1e-5)
                        filtered_S[S < threshold] = 0
                        G_inv = V.T @ np.diag(filtered_S) @ U.T
                        best_residue = relu_abs(G_inv @ vett_conc)
                    
                    # Truncate residue function to original temporal length
                    residue_truncated = best_residue[:nr_timepoints]
                    
                    # Calculate perfusion parameters for this voxel
                    cbf[zi, yi, xi] = hcf / rho * np.max(residue_truncated) * 60 * 100
                    cbv[zi, yi, xi] = hcf / rho * np.sum(residue_truncated) * 100
                    if cbf[zi, yi, xi] != 0:
                        mtt[zi, yi, xi] = (cbv[zi, yi, xi] / cbf[zi, yi, xi]) * 60
                    
                    # Calculate time to maximum
                    time_index_array = np.asarray(time_index[:nr_timepoints], dtype=float)
                    tmax[zi, yi, xi] = float(time_index_array[np.argmax(residue_truncated)])
    
    # Apply brain mask to set outside values
    tmax[mask == 0] = outside_value
    cbv[mask == 0] = outside_value
    cbf[mask == 0] = outside_value
    mtt[mask == 0] = outside_value
    
    return mtt, cbv, cbf, tmax