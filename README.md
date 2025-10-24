# Parallelism in PyTorch: Data, Model, and Hybrid Approaches

This repository provides three hands-on examples demonstrating how to implement **parallelism techniques in PyTorch** for deep learning models using MNIST as a sample dataset. Each notebook focuses on a different approach to distribute computation across one or more GPUs.

---

## 📁 Repository Contents

| File | Description |
|------|--------------|
| **`data_parallelism.ipynb`** | Demonstrates **data parallelism** using `torch.nn.DataParallel`. The input data (mini-batches) are split across available GPUs, and gradients are aggregated after each backward pass. |
| **`model_parallelism.ipynb`** | Shows **model parallelism**, where different parts (layers) of the model are placed on different GPUs. Useful when the model is too large to fit in a single GPU. |
| **`model_data_parallelism.ipynb`** | Combines **model parallelism** and **data parallelism** to achieve better utilization of multiple GPUs — splitting both the model and input data across devices. |

---

## 🧠 Concepts Covered

- **Data Parallelism:**  
  Distributes mini-batches of data across GPUs and averages gradients during backpropagation.
  
- **Model Parallelism:**  
  Distributes model layers or blocks across GPUs. Each GPU holds a part of the model and processes intermediate activations.

- **Hybrid (Model + Data) Parallelism:**  
  Combines both strategies — different model parts on different GPUs while also splitting batches across them.

---

## ⚙️ Requirements

- Python ≥ 3.8  
- PyTorch ≥ 2.0  
- torchvision  
- CUDA-enabled GPU(s) with proper drivers installed  
- Jupyter Notebook or JupyterLab

Install the required libraries using:
```bash
pip install torch torchvision jupyter
```

---

## 🚀 How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/<your-username>/<repository-name>.git
   cd <repository-name>
   ```

2. Launch Jupyter Notebook:
   ```bash
   jupyter notebook
   ```

3. Open any of the following notebooks:
   - `data_parallelism.ipynb`
   - `model_parallelism.ipynb`
   - `model_data_parallelism.ipynb`

4. Run all cells sequentially to train and test on the MNIST dataset.

---

## 💡 Notes

- All examples are compatible with **single-GPU setups** and automatically scale to **multi-GPU systems** when available.
- The MNIST dataset is automatically downloaded on first run.
- Modify `batch_size` or `epochs` inside the notebooks for performance testing.

---

## 📊 Example Output

Each notebook prints training loss and final test accuracy for MNIST classification.  
Accuracy typically ranges between **97–99%** after a few epochs.
