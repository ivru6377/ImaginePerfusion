import subprocess
from pathlib import Path

def dicom_to_nifti(dicom_dir: Path, output_dir: Path):
    """
    Convierte un estudio DICOM (una carpeta) a NIfTI usando dcm2niix.
    """

    output_dir.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            "dcm2niix",
            "-y",
            "n",
            "-z",
            "y",
            "-o", str(output_dir),
            str(dicom_dir)
        ],
        check=True
    )


def convert_all_dicoms(DICOM_PATH=None):
    """
    Recorre working_data/dicom y convierte cada paciente.
    """

    dicom_root = Path(DICOM_PATH)

    if not dicom_root.exists():
        print("No se encontró la carpeta 'dicom'.")
        return

    for patient_dir in sorted(dicom_root.iterdir()):

        if not patient_dir.is_dir():
            continue

        print("=" * 60)
        print(f"Procesando {patient_dir.name}")
        print("=" * 60)

        # Salida donde tu pipeline espera encontrar perf_path
        output_dir = Path(r"working_data/nifti") / patient_dir.name

        dicom_to_nifti(patient_dir, output_dir)
