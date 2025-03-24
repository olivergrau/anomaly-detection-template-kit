# 🧠 Anomaly Detection Notebook Series

A hands-on, premium-quality notebook series to teach practical anomaly detection with Autoencoders, designed for software engineers, SMEs, and data science learners.

---

## 📚 Notebooks Included

| Notebook | Topic                                          |
|----------|------------------------------------------------|
| `1_Autoencoders with PyTorch.ipynb` | Development of a complete autoencoder solution |
| `2_X.ipynb` | X                                              |
| `3_Y.ipynb` | Y                                              |
| `4_Z.ipynb` | Z                                              |

---

## 📦 What's Inside

- ✅ Modular utilities for image + mask preprocessing
- ✅ Dynamic cropping with pixel-intensity analysis
- ✅ Reusable PyTorch `Dataset` and `DataLoader` setup
- ✅ Evaluation framework for defect localization and scoring
- ✅ Interactive visualizations and intuitive toy examples

---

## 🚀 Getting Started

```bash
# Clone this repository
git clone https://github.com/olivergrau/anomaly-detection-notebook-series.git
cd anomaly-detection-notebook-series

# Create environment and install dependencies
conda create -n anomaly-det-env python=3.10
conda activate anomaly-det-env
pip install -r requirements.txt
```

---

## 🧩 Dataset Preparation

You’ll need to download and extract the [AITEX Fabric Defect Dataset](https://www.aitex.es/afid/) into the `datasets/` directory.

Use the `dataset_utils/` scripts to:
- Crop and tile the fabric images
- Align masks
- Prepare training and evaluation-ready patches

---

## 🏁 Example Entry Point

```bash
python run_pipeline.py --input datasets/NODefect_images --output processed_patches --size 256
```

---

## 📜 License

This repository is licensed for **educational and personal use only**.  
Commercial use (e.g. workshops, resale, redistribution) requires a separate license.  
Contact: [premium-notebooks@grausoft.net]

---

## 🙌 Acknowledgments

Thanks to AITEX for providing the public fabric dataset.  
Special thanks to the open-source PyTorch community.

```
