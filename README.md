# Anomaly Detection Template Kit

This is a production-ready, modular AI Template Kit for building anomaly detection systems in repetitive visual domains such as textiles, surfaces, or materials.  
It includes full implementations of three advanced deep learning methods — VAE, PatchCore, and DRAEM — designed to help you move quickly from experimentation to deployment.

While everything is thoroughly documented in Jupyter Notebooks to support learning and understanding, the primary goal is **practical use in real-world scenarios** — not just academic exploration.

---

## 📦 What’s Included

✔️ Complete model implementations:
- Variational Autoencoders (VAE)
- PatchCore (with customizable feature extractors)
- DRAEM (reconstruction-based segmentation)

✔️ Deployment & MLOps:
- Inference-ready
- REST API via FastAPI
- MLflow tracking + Render CI/CD pipeline

✔️ Jupyter Notebooks:
- Step-by-step workflows for training, evaluation, and deployment
- Visualizations, loss design strategies, augmentation methods
- Modular codebase with reusability in mind

✔️ Source Code:
- Fully modular Python code in `codebase/` and `inference/`
- Usable independently of the notebooks
- Designed for adaptation to your own datasets and environments

---

## 📂 Dataset: AITEX Fabric Dataset (AFID)

This kit is tailored to the **AITEX Fabric Dataset**, which includes high-resolution grayscale images of fabric rolls, both with and without defects — ideal for testing real-world anomaly detection pipelines.

### 🔗 Download the Dataset

Due to licensing restrictions, the dataset is **not included**.

👉 Download from: [https://www.aitex.es/afid/](https://www.aitex.es/afid/)

> ⚠️ **Important Licensing Note:**  
> The AITEX dataset may be subject to a **non-commercial use license**.  
> This kit uses it **strictly for educational and evaluation purposes**.  
> Please verify that your intended use complies with AITEX's licensing before applying it in a commercial setting.

---

### 🧰 Dataset Preparation

After downloading, follow the steps in `notebooks/00_Dataset_Setup.ipynb`:

- Extract the dataset into the `data/` folder
- Ensure subfolders match expected structure: `Defect/`, `NoDefect/`, `Mask/`

---

## 📚 Notebook Overview

| Notebook File                           | Description                                    |
|----------------------------------------|------------------------------------------------|
| `Kit_Introduction_and_Usage_Guide`  | How this kit works, setup instructions         |
| `01_vae`                               | Autoencoder-based anomaly detection            |
| `02_patch_core`                        | Efficient one-class anomaly detection          |
| `03_draem`                             | Reconstruction-based segmentation              |
| `04_mlops`                             | Model deployment with FastAPI and MLflow       |
| `Next_Steps_and_Recommendations`    | How to extend and adapt this kit               |

---

## 🚀 Getting Started

Begin with `Kit Introduction and Usage Guide.ipynb`, which walks you through:

- Environment setup
- Dataset download and preparation
- Project structure and customization tips

GPU support is recommended for training and inference.

---

## 📜 License

See `LICENSE.txt` for full license terms.

- ✅ Source code is provided for personal and internal organizational use.
- ❌ Notebooks are licensed for **personal, non-commercial use only**.
- 🔒 Redistribution, resale, or derivative educational use is prohibited.

For commercial licensing or integration into a workshop or product, contact:  
📩 [premium-notebooks@grausoft.com]

---

## 🙌 Acknowledgments

This kit builds on the open-source PyTorch ecosystem and relies on the public AITEX dataset for realistic benchmarking.

Special thanks to the PyTorch and anomaly detection research communities.
