# ImaginePerfusion
This working protect takes a 4d volume (dicom/nifti) of a CT or MRI perfusion, and creates the various perfusion maps (mtt, cbv, cbf, tmax). I consider this project a side branch from PyPeT arXiv:2511.13310. Most core functions are thanks to their project but here we have some modifications for making the tool a little bit more clinical.

## MANUAL SETUP:
**Previous requirements**
1. Python 3.10.x
2. anaconda (managment of virtual environments)

1. **Create and activate a venv**<br>
```
conda create --name $pypet python==3.10
conda activate $pypet
```

2. **Clone this repository**<br> 
```
git clone https://github.com/ivru6377/ImaginePerfusion.git
```

3. **Install requirements**<br>
```
cd ImaginePerfusion
pip3 install -r requirements.txt
```
## HOW TO USE IT: 
1.**Folder Strcture**

./ImaginePerfusión/working_data is the folder where 4d perfusions are meant to be dicoms or nifti have their folder

```
python3 core.py
```
![main screen](./main.png)

1.1 Dicom to NiftI toolis based on dcm2niix==1.0.20240616

1.2 Please select the current modality. This tool is capable of line procesing (various patients one after the other) but all from the same modality

1.3.1 **Automatic** is mostly the pypeline from pypet it will not ask for your supervision.
1.3.2 **Supervised** will ask for the mask and the AIF supervision. Right now is the recommended way to use this tool.
1.3.3 **Display Perfusión Maps** Is intended for just previously created maps.

**Supervised pipeline**

1. First set the mask.
Program will propose a mask
![proposed mask](./mask.png)

2. Another pop up will como up with an editable mask 
![manual mask](./maskedit.png)

3. Close both for continue

4. Time density curve is presented for bolus start manual correction if necesary (close for continue)

5. Window for selecting AIF pops-up, please be generouse with rectangle size. If gamma-variable is not really fitting you can modify determine_aif.py (This step need further verification if someone is willing to help i would apreciate it)

6. maps are displayed if checked option on start
![maps display](./maps.png)