from utils.user_options import get_pipeline_options

#DATASET_PATH = r"working_data"             # Path to the dataset directory containing CTP scans
#IMAGE_TYPE = 'mrp'                      # Either 'mrp' or 'ctp'. NOTE: CTP implementation is based in iodine contrast scans, MRP on gadolinium contrast DSC scans.
#SCAN_INTERVAL = 1                       # Time between two 3D consecutive volumes in seconds
ECHO_TIME = 0.03                        # Echo time in seconds (only for MRP)
MOTION_CORRECTION = False                       # If True, performs motion correction on the 4D perfusion data before processing
#--------------------------------------------------------------------------
 
config = get_pipeline_options()

IMAGE_TYPE = config["IMAGE_TYPE"]       # Either 'mrp' or 'ctp'.
DEBUG = config["DEBUG"]                 # If True, activates debug mode which shows plots during processing to visualize intermediate results.
SUPERVISED = config["SUPERVISED"]       # If True, activates supervised mode which allows user to select the AIF and edit the brain mask. Recommended for best results.
DISPLAY_MAPS = config["DISPLAY_MAPS"]   # If True, displays the generated perfusion maps after processing is complete
if DEBUG or SUPERVISED == True:
    GENERATE_PERFUSION_MAPS = True      # If True, generates perfusion maps from the inputted raw 4D perfusion data
else:
    GENERATE_PERFUSION_MAPS = False
    
# --------------------------------------------------------------------------

assert IMAGE_TYPE in ['ctp', 'mrp'], "IMAGE_TYPE must be either 'ctp' or 'mrp'"
if DEBUG == True:
    assert GENERATE_PERFUSION_MAPS == True, "DEBUG mode only applies when you are generating the perfusion maps."
if IMAGE_TYPE == 'ctp':
    PROJECTION = 'max'
elif IMAGE_TYPE == 'mrp':
    PROJECTION = 'min'
    
# --------------------------------------------------------------------------

