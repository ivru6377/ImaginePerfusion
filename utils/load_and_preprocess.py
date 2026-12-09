import SimpleITK as sitk
import numpy as np
import ants
from config import MOTION_CORRECTION
from scipy.ndimage import gaussian_filter

def load_and_preprocess_raw_perf(perf_path, gaussian_sigma=0.75):
    """ 
    Load and preprocess raw 4D perfusion data from a NIfTI file.
    Parameters:
        - perf_path (str): Path to the .nii.gz perfusion image file. Expected input image shape is (t, z, y, x).
        - gaussian_sigma (float): Standard deviation for Gaussian kernel used in smoothing.
    Returns:
        - volume_list (list): List of 3D numpy arrays, each representing a volume at a specific timepoint.
        - time_index (list): List of time indices in seconds corresponding to each volume. 
    """
  
    image = sitk.ReadImage(perf_path)
    spacing = image.GetSpacing()
    size = image.GetSize()
    dt = spacing[3]
    SCAN_INTERVAL = dt
    #print("\Shape before conversion:", size)   
    #print(f"\nTemporal spacing: {dt}")

    image_array = sitk.GetArrayFromImage(image)
    #print("Shape after array conversion:", image_array.shape)
    # Create time index (in seconds) based on the number of timepoints and scan interval
    time_index = [i * SCAN_INTERVAL for i in range(image_array.shape[0])] 

    volumes = image_array
    if MOTION_CORRECTION:
        print("Performing motion correction on the 4D perfusion data...")
        volumes = motion_correction(volumes)

    # Convert the 4D array into a list of 3D arrays and corresponding time indices for easier processing
    volume_list = []
    for timepoint in range(volumes.shape[0]):
        volume = volumes[timepoint, :, :, :]
        volume_list.append(volume)
    
    # Smooth the input volumes to reduce noise and make results more stable
    volume_list = [gaussian_filter(volume, sigma=gaussian_sigma) for volume in volume_list]
        
    return volume_list, time_index


def load_and_preprocess_perf_map(perf_path):
    """ 
    Load and preprocess 3D perfusion maps (or brain mask) from a NIfTI file.
    Parameters:
        - perf_path (str): Path to the .nii.gz perfusion map file. Expected input image shape is (z, y, x).
    Returns:
        - volume (nd.array): 3D numpy array of the perfusion map (or brain mask)
    """
    image = sitk.ReadImage(perf_path)
    image_array = sitk.GetArrayFromImage(image)
    volume = image_array

    return volume

def motion_correction(image_array, type_of_transform='QuickRigid'):
    """
    Perform motion correction on a 4D image array by registering all 3D volumes to the first 3D volume.
    Registration is done using ANTsPy with the specified transformation type.
    
    Parameters:
        - image_array (nd.array): 4D numpy array with shape (t, z, y, x) representing the image sequence to be motion corrected
        - type_of_transform (str, optional): Type of transformation for registration.
    Returns:
        - motion_corrected_array (nd.array): Motion-corrected 4D numpy array with the same shape as input,
            where all volumes are aligned to the first volume as reference
    """
    
    # Convert the 4D numpy array a list of 3D ANTs images
    ants_images = []
    for t in range(image_array.shape[0]):
        volume = image_array[t, :, :, :]
        ants_img = ants.from_numpy(volume)
        ants_images.append(ants_img)
    
    # Use first volume as reference
    reference = ants_images[0]
    
    # Align all other volumes to the reference
    aligned_volumes = []
    aligned_volumes.append(ants_images[0])  # The first volume is already aligned to itself
    
    # Apply motion correction to all subsequent volumes
    for t in range(1, len(ants_images)):
        print(f"Motion correcting volume {t+1}/{len(ants_images)}")
        moving = ants_images[t]
        
        # Perform rigid registration
        registration = ants.registration(
            fixed=reference,
            moving=moving,
            type_of_transform=type_of_transform
        )
        
        # Apply transformation to get aligned volume
        aligned_volume = registration['warpedmovout']
        aligned_volumes.append(aligned_volume)
    
    # Convert list of aligned 3D ANTs images back to a 4D numpy array
    motion_corrected_array = np.zeros_like(image_array)
    for t, aligned_vol in enumerate(aligned_volumes):
        motion_corrected_array[t, :, :, :] = aligned_vol.numpy()
    
    return motion_corrected_array