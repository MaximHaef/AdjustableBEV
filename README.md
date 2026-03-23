# AdjustableBEV
This repository can be used to create your own adjustable Birds-Eye-View transformation. To calibrate it, follow the instructions from the scripts in the `calibration` directory in the following order:
1. `intrinsic_calibration.py`
2. `extrinsic_calibration.py`
3. `malual_calibration.py`
You can find examples for the images of each step in the `calibration_images` directory. 
Once calibrated, you can use the `Warper` class from `warper_new.py` for your BEV-transformation.