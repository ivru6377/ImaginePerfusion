import os 
import SimpleITK as sitk
from utils.generate_perfusion_maps import *
from utils.load_and_preprocess import *
from utils.generate_mask import *
from utils.determine_aif import *
from viewers.mask_editor import *
from viewers.view_4d_img import *
from viewers.view_contrast_curve import *
from viewers.view_perfusion_map import *
from viewers.view_mask import *
from viewers.view_aif import *
from viewers.aif_select import *
from config import *

def core(perf_path, mask_path=None):
    """
    Core function to process perfusion scans and generate perfusion maps.
    This function performs the complete processing pipeline, by calling on different modular functions.

    Parameters
    ----------
    perf_path : str
        Path to the raw 4D perfusion data .nii.gz file.
    mask_path : str, optional
        Path to a brain mask file. If None, a brain mask will be
        automatically generated and saved.
    
    Returns
    -------
        The function saves the following perfusion maps as NIfTI files in a 
        'perfusion-maps' subdirectory:
        - generated_ttp.nii.gz: Time-to-peak map
        - generated_mtt.nii.gz: Mean transit time map
        - generated_cbv.nii.gz: Cerebral blood volume map
        - generated_cbf.nii.gz: Cerebral blood flow map
        - generated_tmax.nii.gz: Time to maximum of residue function map
        The brain mask is saved to the perfusion directory if it was generated automatically.
    """

    # ---------------------------------------------------------------------------------
    # Step 1: Load and Preprocess the Input Data
    # ---------------------------------------------------------------------------------
    
    volume_list, time_index = load_and_preprocess_raw_perf(perf_path)

    """
    if DEBUG:
        view_4d_img(volume_list, title=f"Input {IMAGE_TYPE.upper()} After Preprocessing", projection=PROJECTION, vmin=2, vmax=98)
    """

    # ---------------------------------------------------------------------------------
    # Step 2: Brain Mask Generation
    # ---------------------------------------------------------------------------------

    # Either load a pre-existing brain mask or generate a one automatically
    if mask_path is None:
        if IMAGE_TYPE == 'ctp':
            mask, mask_path = generate_mask_ctp(volume_list[0], perf_path)
        if IMAGE_TYPE == 'mrp':
            mask, mask_path = generate_mask_mrp(volume_list[0], perf_path)
    else:
        print("Using existing brain mask")
        mask = load_and_preprocess_perf_map(mask_path)

    if SUPERVISED == True:
        view_mask(mask, volume_list)
        mask = manual_mask_edition(mask, mask_path)
    
    if DEBUG == True:
        view_mask(mask, volume_list)
    # ---------------------------------------------------------------------------------
    # Step 3: Contrast Time Curve (CTC) Generation
    # ---------------------------------------------------------------------------------
    
    ctc_volumes, s0_index, bolus_data = extract_ctc(volume_list, mask) 
  
    if DEBUG == True:
            view_contrast_curve(bolus_data, time_index, s0_index)

    # ---------------------------------------------------------------------------------
    # Step 4: TTP (time-to-peak) map generation
    # ---------------------------------------------------------------------------------
    
    ttp = generate_ttp(ctc_volumes, time_index, s0_index, mask)

    """    
    if DEBUG == True:
        view_perfusion_map(ttp, "TTP (Before Post-Processing)", vmin=0, vmax=98)
    """
    
    # ---------------------------------------------------------------------------------    
    # Step 5: Arterial input function (AIF) fitting
    # ---------------------------------------------------------------------------------
    if SUPERVISED == True:
        aif_properties = None
        while aif_properties is None:
            # Step A: Show 4D and let user select artery position
            artery_roi = select_artery_region(ctc_volumes, volume_list)
            # Step B: Run automatic detection constrained to that region  
            aif_properties, aif_candidate_segmentations = determine_aif(ctc_volumes, time_index, mask, ttp, artery_roi=artery_roi)
            # Step C: Show result and ask if user is satisfied
            ok = view_aif(time_index, ctc_volumes, aif_properties, aif_candidate_segmentations, mask, vmin=1, vmax=98)
            
            # Ask user if they want to keep this or try again
            if not ok:
                aif_properties = None
    else:
        aif_properties, aif_candidate_segmentations = determine_aif(ctc_volumes, time_index, mask, ttp)
    
    if DEBUG == True:
        view_aif(time_index, ctc_volumes, aif_properties, aif_candidate_segmentations, mask, vmin=1, vmax=98)
   
    # ---------------------------------------------------------------------------------
    # Step 6: Generate perfusion maps via deconvolution
    # ---------------------------------------------------------------------------------
    
    mtt, cbv, cbf, tmax = generate_perfusion_maps(ctc_volumes, time_index, mask, aif_properties)
 
    # ---------------------------------------------------------------------------------
    # Step 7: Save output as nii files
    # ---------------------------------------------------------------------------------
    original_image = sitk.ReadImage(perf_path)

    # Make image objects from the arrays
    ttp = sitk.GetImageFromArray(ttp)
    ttp.SetSpacing(original_image.GetSpacing())
    mtt = sitk.GetImageFromArray(mtt)
    mtt.SetSpacing(original_image.GetSpacing())
    cbv = sitk.GetImageFromArray(cbv)
    cbv.SetSpacing(original_image.GetSpacing())
    cbf = sitk.GetImageFromArray(cbf)
    cbf.SetSpacing(original_image.GetSpacing())
    tmax = sitk.GetImageFromArray(tmax)
    tmax.SetSpacing(original_image.GetSpacing())

    # Save the images to the 'perfusion-maps' subdirectory
    os.makedirs(os.path.join(os.path.dirname(perf_path), "perfusion-maps"), exist_ok=True)
    sitk.WriteImage(ttp, os.path.join(os.path.dirname(perf_path), "perfusion-maps", 'generated_ttp.nii.gz'))
    sitk.WriteImage(mtt, os.path.join(os.path.dirname(perf_path), "perfusion-maps", 'generated_mtt.nii.gz'))
    sitk.WriteImage(cbv, os.path.join(os.path.dirname(perf_path), "perfusion-maps", 'generated_cbv.nii.gz'))
    sitk.WriteImage(cbf, os.path.join(os.path.dirname(perf_path), "perfusion-maps", 'generated_cbf.nii.gz'))
    sitk.WriteImage(tmax, os.path.join(os.path.dirname(perf_path), "perfusion-maps", 'generated_tmax.nii.gz'))
