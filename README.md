🛰️ RDASNet: Satellite Image Denoising using Deep Learning
📌 Overview

This project presents RDASNet (Residual Dense Attention-based Network) for removing noise from satellite images. The model is designed to handle Gaussian and Speckle noise, while preserving important image details such as edges and textures.

Unlike traditional filters (Median, Gaussian), RDASNet learns noise patterns using deep learning and produces high-quality denoised images.

🎯 Objectives
Remove noise from satellite images
Preserve structural details and textures
Improve image quality using deep learning
Compare performance with traditional methods
🧠 Methodology
Dataset: RESISC45 satellite dataset
Preprocessing: Resize (128×128), normalization, augmentation
Noise Modeling: Gaussian & Speckle noise added
Model: RDASNet with Residual Dense Blocks + Attention
Training:
Optimizer: Adam
Loss: Mean Squared Error (MSE)
Evaluation: PSNR, SSIM, MSE, RMSE, UQI
🏗️ Model Architecture
Convolution layers for feature extraction
Residual Dense Blocks for feature reuse
Attention mechanism for important regions
Reconstruction layer for final output
⚙️ Installation
git clone https://github.com/your-username/rdasnet-denoising.git
cd rdasnet-denoising
pip install -r requirements.txt
▶️ Usage
1. Train the Model
2. python train.py
2. Test / Denoise Image
python test.py --image path/to/image.png
📊 Results
Method	PSNR ↑	SSIM ↑
Median Filter	Low	Low
Gaussian Filter	Medium	Medium
RDASNet	High	High

✔ Better noise removal
✔ Preserves edges and textures
✔ Less blurring compared to traditional methods

📈 Key Features
Handles multiple noise types
Efficient feature learning using residual + dense connections
Attention-based enhancement
Better generalization
⚠️ Limitations
Requires training time and GPU for faster performance
Works best on trained noise types
Performance may reduce on unseen noise distributions
🔮 Future Work
Extend to real-world noisy datasets
Improve lightweight model for faster inference
Deploy as web application
Explore advanced attention mechanisms
📚 References
RESISC45 Dataset
Deep Learning for Image Denoising
CNN-based Residual Networks
🙌 Acknowledgment

This project is developed as part of MCA final year work.

📬 Contact

For queries: bandanavamsi1@gmail.com
