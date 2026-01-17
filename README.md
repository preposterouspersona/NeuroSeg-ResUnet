# NeuroSeg – ResUNet Based Brain Tumor Segmentation

NeuroSeg is a deep learning project for brain tumor segmentation from MRI images using a ResUNet architecture. It performs pixel-wise classification to generate accurate tumor masks and provides both quantitative metrics and visual comparisons for evaluation.

---

## 🔬 Project Overview
This project combines the localization power of U-Net with residual connections to improve feature learning and training stability. The model predicts binary segmentation masks highlighting tumor regions from MRI scans.

---

## 🧠 ResUNet Architecture  


<img width="574" height="1048" alt="Resunet_Architecture" src="https://github.com/user-attachments/assets/518c7980-fd6c-4ccc-b740-e9b652763a4e" />

NeuroSeg-ResUNet implements a symmetrical encoder–decoder backbone optimized for medical image segmentation. The architecture replaces standard convolutional blocks with Residual Units, utilizing identity shortcut connections to mitigate the vanishing gradient problem and enable deeper feature learning.

High-resolution spatial information is preserved through long-range skip connections that concatenate encoder feature maps with the up-sampled decoder outputs. The model ends with a Sigmoid activation layer, performing pixel-wise probabilistic mapping to accurately separate tumoral lesions from healthy anatomical structures.


---

## 📊 Model Performance  

| Metric            | Score |
|------------------|-------|
| F1 Score         | 0.77434 |
| IoU (Jaccard)    | 0.63177 |
| Recall           | 0.74918 |
| Precision        | 0.80124 |




---

## 🗂 Dataset  
- https://figshare.com/articles/dataset/brain_tumor_dataset/1512427
- MRI brain images with corresponding tumor masks  
- Image size: `256 × 256`  
- Input images: `(256, 256, 3)`  
- Masks: `(256, 256, 1)`

---

## ⚙️ Model Input & Output  
- **Input:** `(256, 256, 3)` MRI image  
- **Output:** `(256, 256, 1)` binary tumor mask  

---
## 📌 Future Improvements  
- **CUDA Integration !!!:** Enable GPU acceleration to significantly reduce training and inference time, allowing faster experimentation and handling of larger datasets. (Crashed my laptop twice)
- **BraTS Dataset Evaluation:** Test and validate the model on the BraTS benchmark dataset to compare performance with standardized brain tumor segmentation methods.  
- **Improved Loss Functions:** Use hybrid losses such as Dice + Binary Cross-Entropy for better metrics.


