# scGraphAlign

**scGraphAlign** (Functional Graph Structure Learning and Domain Adaptation for Robust Cross-Patient Cell Type Annotation in Tumor Microenvironments) is a graph-based framework designed for accurate cell type annotation and interpretable tumor microenvironment (TME) analysis using single-cell RNA-seq (scRNA-seq) data. The framework integrates KEGG-7–guided Graph Structure Learning (GSL) with topology-preserving Graph Domain Adaptation (GDA) to construct biologically meaningful cell–cell graphs and enable stable label transfer across patients. By refining graph topology under pathway-informed functional constraints and performing propagation-aware cross-patient alignment, scGraphAlign improves annotation robustness while preserving biologically interpretable interaction structures in heterogeneous single-cell datasets.

---

## Project Structure
```
scGraphAlign/
│
├── data/                     # Input scRNA-seq datasets (expression matrices, labels)
├── GSL/                      # Graph Structure Learning module
│   ├── GSL.py          # Main entry point for GSL
│   └── ...
├── GDA/                      # Graph Domain Adaptation module
│   ├── GSE132509/            # Dataset-specific GDA scripts
│   │   └── PBMMC_1-PBMMC_2/    # GDA experiments for PBMMC_1-> PBMMC_2
│   │       └── run_gda.py    # Main script for GDA
│   └── ...
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

---

## Installation
1. Clone this repository:
   ```bash
   git clone https://github.com/YourUsername/scGraphAlign.git
   cd scGraphAlign
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python3 -m venv venv
   source venv/bin/activate    # Linux / Mac
   venv\Scripts\activate       # Windows

   pip install -r requirements.txt
   ```

---

## Usage

### Step 1: Graph Structure Learning (GSL)
Run the following command to generate an optimized graph:
```bash
cd GSL
python GSL.py
```
This step constructs and refines a cell–cell graph using KEGG-7-guided pseudo-labels.

---

### Step 2: Graph Domain Adaptation (GDA)
Use the GSL output along with reference data for cell type annotation:
```bash
cd ../GDA/PBMMC_1-PBMMC_2
python run_gda.py
```
This step applies the **ACDNE** algorithm to transfer knowledge from the reference dataset to the query dataset.

---

## Example Workflow
```
1. Prepare your dataset in the data/ directory.
2. Run the GSL module to generate a refined cell–cell graph.
3. Use the GSL results as input to the GDA module.
4. Obtain final annotated labels for the query dataset.
```

---

## Requirements
The required packages are listed in `requirements.txt`:
```
python>=3.8
numpy>=1.21.0
scipy>=1.7.0
pandas>=1.3.0
scikit-learn>=0.24.2
matplotlib>=3.4.0
tqdm>=4.62.0
torch>=1.13.1
torchvision>=0.14.0
torchaudio>=0.13.0
torch-geometric>=2.4.0
torch-scatter>=2.1.0
torch-sparse>=0.6.15
torch-cluster>=1.6.0
torch-spline-conv>=1.2.1
networkx>=2.6
numba>=0.53.0
texttable>=1.6.2
Pillow>=8.3.0
cvxpy>=1.2.1
scanpy>=1.9.1
seaborn>=0.11.2
```


## scGraphAlign: Functional Graph Structure Learning and Domain Adaptation for Robust Cross-Patient Cell Type Annotation in Tumor Microenvironments

Yue-Chao Li1, Hai-Ru You1, Xin-Fei Wang3, Meng-Meng Wei4, Lei Wang4, Zheng Wang5, Yu-An Huang1,2, *, Zhi-An Huang6, *, Zhu-Hong You1, *
```
1School of Computer Science, Northwestern Polytechnical University, Xi'an, China. 
2College of Life Sciences, Northwest University, Xi'an, 710069, China. 
3College of Computer Science and Technol-ogy, Jilin University, Changchun, 130012, China. 
4School of Computer Science and Technology, China University of Mining and Technology, Xuzhou 221116, China. 
5School of Computer Science and Engineering, Xi’an University of Technology, Xi’an 710048, China. 
6City University of Hong Kong (Dongguan), Dongguan 523000, China.
Yu-An Huang , Zhi-An Huang and Zhu-Hong You are corresponding authors

```


