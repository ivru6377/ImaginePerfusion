import glob
import os
from core import *
from config import *
from viewers.view_multiple_maps import *
from viewers.histograma import histogram_viewer
from pathlib import Path
"""
This main script loops over all patients in a perfusion imaging dataset.
For each patient, it generates perfusion maps (CBF, CBV, MTT, TTP, TMAX) from the raw 4D perfusion data.
It then compares the generated maps to provided reference maps.
In case reference maps are not available, the comparison step can be skipped by setting the `SHOW_COMPARISONS` flag to `True`.
The main options can be set in the config.py file.
Smaller adjustments such as thresholds and kernel sizes can be adjusted in the respective utility files.
PyPeT assumes a specific directory structure for the dataset. The required structure is described in the README file.
"""

print("\nStarted processing...")

# Store similarity metrics for every scan in the dataset that was compared to a reference map
all_metrics = []

# Loop over all directories in the dataset
for root, dirs, files in os.walk(r"working_data/nifti"):
    for dir in dirs:
        print("\n\n")
        print("="*60)
        print(f"Processing directory: {dir}")    
        print("="*60)

        # Define paths to input files
        dir_path = os.path.join(root, dir)
        perf_path = next(Path(dir_path).glob("*.nii.gz"), None)
        if perf_path is None or not perf_path.exists():
            print("Check the directory structure. No .nii.gz file found in the directory.")
            break
        print(f"Perfusion data path: {perf_path}")
        
        mask_path = os.path.join(dir_path, "brain_mask.nii.gz") 
        
        if not os.path.exists(mask_path):
            mask_path=None
        print(f"Brain mask path: {mask_path}")
        
        if GENERATE_PERFUSION_MAPS:
            core(perf_path, mask_path)
            print("\nFinished Processing!")
    
        if DISPLAY_MAPS:
            
            maps = ["ttp", "tmax", "mtt", "cbv", "cbf"]
            volumes = []
            titles = []

            for m in maps:

                path = os.path.join(dir_path, "perfusion-maps", f"generated_{m}.nii.gz")
                img = sitk.ReadImage(path)
                arr = sitk.GetArrayFromImage(img)
#               histogram_viewer(
#                   arr,
#                   title=m.upper(),
#               )
                volumes.append(arr)
                titles.append(m.upper())

            view_multiple_maps(volumes, titles, vmin=2, vmax=98)
    
    
    break

