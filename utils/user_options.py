import tkinter as tk
from tkinter import ttk
from utils.dicom_to_nifti import convert_all_dicoms

def get_pipeline_options():
    root = tk.Tk()
    root.title("Perfusion Settings")
    root.geometry("500x500")
    info = tk.Label(root, text="This assumes .nii.gz files are in working_data/nifti folder. If they are in DICOM format please paste patient's 4D DICOM series to working_data/dicom folder and click convert DICOM to NIfTI to begin.", wraplength=350, justify="left")
    info.pack(padx=20, pady=(10, 2))
    ttk.Button(root, text="Convert DICOM to NIfTI", command=convertion_utility).pack(pady=15)

    debug_var = tk.BooleanVar(value=False)
    supervised_var = tk.BooleanVar(value=False)
    display_maps_var = tk.BooleanVar(value=False)
    image_type_var = tk.StringVar(value="ctp")

    result = {}

    def accept():
        result["DEBUG"] = debug_var.get()
        result["SUPERVISED"] = supervised_var.get()
        result["DISPLAY_MAPS"] = display_maps_var.get()
        result["IMAGE_TYPE"] = image_type_var.get()
        root.destroy()

    ttk.Label(root, text="Imaging modality").pack(anchor="w", padx=20, pady=(10, 2))
    ttk.Radiobutton(root, text="CT", variable=image_type_var, value="ctp").pack(anchor="w", padx=35)
    ttk.Radiobutton(root, text="RM", variable=image_type_var, value="mrp").pack(anchor="w", padx=35)

    info = tk.Label(root, text="For MRI is recomemended to create mask manually", wraplength=250, justify="left")
    info.pack(anchor="w", padx=20, pady=(10, 2))

    ttk.Checkbutton(
        root,
        text="Automatic",
        variable=debug_var
    ).pack(anchor="w", padx=20, pady=5)

    ttk.Checkbutton(
        root,
        text="Supervised",
        variable=supervised_var
    ).pack(anchor="w", padx=20, pady=5)

    ttk.Checkbutton(
        root,
        text="Display Perfusion Maps",
        variable=display_maps_var
    ).pack(anchor="w", padx=20, pady=5)

    ttk.Button(root, text="Start", command=accept).pack(pady=15)

    root.mainloop()

    return result

def convertion_utility():
    root = tk.Tk()
    root.title("Convert DICOM to NIfTI")
    root.geometry("500x260")
    result = {}
    result["DEBUG"] = False
    result["SUPERVISED"] = False
    result["DISPLAY_MAPS"] = False
    result["IMAGE_TYPE"] = "ctp"
    root.destroy()
    path=r"working_data/dicom"
    convert_all_dicoms(path)    