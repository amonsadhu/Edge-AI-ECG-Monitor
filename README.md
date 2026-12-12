# An Edge AI-Based Single-Lead ECG Monitoring System

## Dataset → Preprocessing → Model Development → Training → TFLite Conversion → INT8 Quantization → ESP32 Deployment → Real-Time ECG Classification.

An Edge AI-based ECG monitoring prototype using a single-lead ECG sensor, ESP32 microcontroller and lightweight deep learning for heartbeat classification.

The project explores real-time ECG signal acquisition, signal processing, deep learning-based arrhythmia classification and deployment of a quantized model on an embedded device.

**Developed by:** Amon Sadhu 

---

## Overview

Cardiovascular conditions are often associated with abnormalities in the electrical activity of the heart. Electrocardiography (ECG) is a widely used technique for recording this electrical activity.

This project aims to develop a low-cost, portable ECG monitoring prototype that can acquire a single-lead ECG signal and perform heartbeat classification using a lightweight deep learning model deployed directly on an ESP32 microcontroller.

Unlike cloud-dependent systems, Edge AI allows model inference to take place locally on the embedded device.

## Prototype
![Prototype Wiring](ECG_Prototype.jpg)

## Objectives

- Acquire single-lead ECG signals using the AD8232 ECG sensor.
- Process and prepare ECG signals for heartbeat analysis.
- Train a lightweight deep learning model using the MIT-BIH Arrhythmia Database.
- Explore classification of different heartbeat categories.
- Convert the trained model into TensorFlow Lite format.
- Apply INT8 quantization to reduce model memory requirements.
- Deploy the model on an ESP32 using TensorFlow Lite Micro.
- Explore real-time heartbeat detection and classification on embedded hardware.

## System Architecture

The project follows the workflow below:

```text
       AD8232 ECG Sensor
                |
                v
       ECG Signal Acquisition
                |
                v
       Signal Processing
                |
                v
        R-Peak Detection
                |
                v
       Heartbeat Segmentation
                |
                v
       Feature Preparation
                |
                v
       INT8 Quantized Model
                |
                v
       ESP32 Inference
                |
                v
       Classification Output
```

The model development and training pipeline is performed separately in Google Colab, while the exported quantized model is deployed on the ESP32.

## Hardware Components

| Component | Purpose |
|---|---|
| ESP32 DevKit V1 | Embedded processing and model inference |
| AD8232 ECG Sensor | Single-lead ECG signal acquisition |
| ECG Electrodes | ECG signal sensing |
| OLED Display | Intended output display |
| Connecting Wires | Hardware connections |
| Breadboard | Prototype assembly |

## Software and Technologies

- Python
- Google Colab
- TensorFlow / Keras
- TensorFlow Lite
- TensorFlow Lite Micro
- NumPy
- Scikit-learn
- WFDB
- Arduino IDE
- C/C++

## Dataset

The model development uses the **MIT-BIH Arrhythmia Database**, available through PhysioNet.

Dataset link: https://physionet.org/content/mitdb/1.0.0/

The dataset contains annotated ECG recordings that are used for heartbeat segmentation, preprocessing, model training and evaluation.

The project explores five heartbeat categories:

| Class | Description |
|---|---|
| N | Normal |
| S | Supraventricular |
| V | Ventricular |
| F | Fusion |
| Q | Other |

## Model Development

The model development workflow includes:

1. Loading ECG recordings using WFDB.
2. Selecting a single ECG lead where available.
3. Extracting heartbeat segments around annotated beats.
4. Applying signal normalization.
5. Preparing training, validation and testing datasets.
6. Training lightweight 1D deep learning models.
7. Evaluating model performance using accuracy and F1-score.
8. Converting the selected model into TensorFlow Lite format.

Class imbalance was an important challenge because normal heartbeat samples significantly outnumbered some abnormal heartbeat categories.

## Model Quantization and Deployment

The trained model is converted into TensorFlow Lite format and quantized using INT8 representation.

Quantization reduces the numerical precision of model parameters and operations, helping reduce memory requirements for embedded deployment.

The deployment workflow is:

```text
TensorFlow / Keras Model
          |
          v
TensorFlow Lite Conversion
          |
          v
       INT8 Model
          |
          v
     model.tflite
          |
          v
   model_data.h Header
          |
          v
      ESP32 Flash
          |
          v
 TensorFlow Lite Micro
          |
          v
   Local Inference
```

The ESP32 performs inference locally without requiring a continuous cloud connection.

## Hardware Connections

### AD8232 to ESP32

| AD8232 Pin | ESP32 Pin |
|---|---|
| 3.3V | 3V3 |
| GND | GND |
| OUTPUT | GPIO 34 |
| LO+ | GPIO 32 |
| LO- | GPIO 33 |

### OLED to ESP32 

| OLED Pin | ESP32 Pin |
|---|---|
| GND | GND |
| VDD | 3V3 |
| SCK / SCL | GPIO 22 |
| SDA | GPIO 21 |

OLED integration is currently pending hardware communication verification.

## Results and Evaluation

The project involved multiple experiments with lightweight deep learning architectures and class imbalance handling.

One experimental model achieved:

- Test Accuracy: Approximately 93.4%

**Note:** These results are experimental and should be interpreted carefully. The low macro F1-score and limited representation of minority classes indicate that classification performance is not uniform across all heartbeat categories.

On-device testing demonstrated successful execution of TensorFlow Lite Micro inference on the ESP32. However, the observed heartbeat detection and classification outputs still require further validation and improvement.

## Challenges

- Imbalanced heartbeat categories in the dataset.
- Improving classification performance for minority classes.
- ECG signal noise and electrode contact issues.
- Reliable R-peak detection.
- Memory constraints on the ESP32.
- Converting and deploying the quantized model.
- Hardware communication and display integration.

## Limitations

- This is an academic prototype, not a medical-grade ECG monitoring device.
- The model has not been clinically validated.
- Classification results are experimental and should not be used for medical diagnosis.
- Reliable real-time heartbeat detection and classification require further testing.
- OLED integration is not yet complete.

## Future Scopes

- Improve R-peak detection and signal filtering.
- Improve classification performance for minority heartbeat classes.
- Optimize the deep learning model for embedded hardware.
- Complete OLED display integration.
- Add reliable heart-rate monitoring.
- Explore explainable AI techniques for ECG classification.
- Evaluate the system using more representative ECG data and independent validation.

## Applications

- Academic research in Edge AI and biomedical signal processing.
- Embedded machine learning experimentation.
- ECG signal processing and visualization.
- Development of low-cost ECG monitoring prototypes.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/amonsadhu/edge-ai-ecg-monitor.git
cd edge-ai-ecg-monitor
```

### 2. Model development

Open the notebook in the `notebooks/` directory using Google Colab.

Install the required Python dependencies:

```bash
pip install -r requirements.txt
```

Obtain the MIT-BIH Arrhythmia Database from PhysioNet and follow the notebook instructions.

### 3. ESP32 deployment

1. Install Arduino IDE.
2. Install the ESP32 board package.
3. Install the required TensorFlow Lite Micro Arduino library.
4. Open the firmware sketch from `firmware/`.
5. Ensure `model_data.h` is available in the sketch directory.
6. Select the ESP32 Dev Module board.
7. Connect the ESP32 and upload the firmware.

Refer to `hardware/` for wiring information.

## References

1. MIT-BIH Arrhythmia Database — PhysioNet: https://physionet.org/content/mitdb/1.0.0/
2. TensorFlow Lite: https://www.tensorflow.org/lite
3. TensorFlow Lite for Microcontrollers: https://www.tensorflow.org/lite/microcontrollers
4. ESP32 Documentation: https://docs.espressif.com/projects/esp-idf/en/stable/esp32/

## License

This project is intended for educational and research purposes. See the `LICENSE` file for licensing terms.

---

**Disclaimer:** This project is an experimental academic prototype and is not intended for clinical use, medical diagnosis or treatment decisions.
