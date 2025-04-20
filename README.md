# 🧠 Anomaly Detection Notebook Series

A hands-on, premium-quality notebook series to teach practical anomaly detection with Autoencoders, designed for software engineers, SMEs, and data science learners.

---

## 📂 Dataset: AITEX Fabric Dataset (AFID)

This notebook series is designed to work with the **AITEX Fabric Dataset (AFID)**, which contains high-resolution fabric images with and without anomalies. These images are ideal for training and evaluating anomaly detection models.

### 🔗 Download the Dataset

The AITEX dataset is **not included** in this package due to potential licensing restrictions.  
To use it, please download the dataset manually from the official AITEX project page:

👉 [https://www.aitex.es/afid/](https://www.aitex.es/afid/)

> ⚠️ **Important Licensing Note:**  
> According to the information available on [Kaggle](https://www.kaggle.com/datasets/veeranjaniraju/fabric-anomaly-detection), the AITEX dataset may be subject to a **non-commercial use license**. The official AITEX website does **not explicitly specify** the terms of use.  
>  
> Therefore, this notebook series uses the dataset **strictly for educational and research purposes**.  
> **Please consult the AITEX source directly** to confirm that your intended use complies with any licensing restrictions before applying this material in commercial settings.

---

### 🧰 Dataset Preparation

Once you have downloaded the dataset, follow the instructions in the `notebooks/Dataset Setup.ipynb` notebook to:

- Extract the files to the `data/` folder
- Organize the subfolders as expected (e.g., `Defect`, `NoDefect`, `Mask`)

---

## 📚 Notebooks Included

| Notebook | Topic                                          |
|----------|------------------------------------------------|
| `01_vae` | Development of an autoencoder solution |
| `02_patch_core` | Introducing and trying out PatchCore       |
| `03_draem` | Complete working solution for AITEX dataset     |
| `04_mlops` | How to operationalize a fully trained model     |

---

## 📦 What's Inside

- ✅ Modular utilities for image + mask preprocessing
- ✅ Dynamic cropping with pixel-intensity analysis
- ✅ Reusable PyTorch `Dataset` and `DataLoader` setup
- ✅ Evaluation framework for defect localization and scoring
- ✅ Interactive visualizations and intuitive toy examples

---

## 🚀 Getting Started

Please follow the **getting started** secion in `Starting the Journey.ipynb`.

---

## 📜 License

This repository is licensed for **educational and personal use only**.  
Commercial use (e.g. workshops, resale, redistribution) requires a separate license.  
Contact: [premium-notebooks@grausoft.com]

---

## 🙌 Acknowledgments

Thanks to AITEX for providing the public fabric dataset.  
Special thanks to the open-source PyTorch community.
