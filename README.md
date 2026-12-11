# Quantum Machine Learning Classifier: QSVC and VQC (Qiskit)

Quantum Computing Virtual Internship (1M1B / IBM SkillsBuild), individual project.
Author: Thandra Rajalaxmi, B.Tech CSE, SVPEC, Visakhapatnam.

## What it does
- Encodes classical data into qubits with a ZZ feature map.
- QSVC: quantum kernel matrix K(xi, xj) = |<phi(xi)|phi(xj)>|^2 fed to a classical SVM.
- VQC: feature map + RealAmplitudes ansatz trained with COBYLA.
- Compares with Linear and RBF SVM on Moons, Circles (2 qubits) and Wine (4 qubits, PCA).
- Verifies the kernel with compute-uncompute circuits on AerSimulator and studies depolarizing noise.

## Files
- Quantum_ML_Classifier_QSVC_VQC.ipynb: notebook with outputs (open on GitHub or Google Colab)
- qml_project.py: same code as a script
- requirements.txt: Python libraries needed

## Run
pip install -r requirements.txt
python qml_project.py
(about 30 seconds, simulators only, no real hardware)

## Results (test accuracy)
| Dataset | Linear SVM | RBF SVM | QSVC | VQC |
|---|---|---|---|---|
| Moons | 0.92 | 1.00 | 1.00 | 0.61 |
| Circles | 0.44 | 1.00 | 1.00 | 0.89 |
| Wine (4 qubits) | 1.00 | 1.00 | 1.00 | 0.95 |

Test sets are small (36 to 39 points). The QSVC feature scale was chosen by 5-fold cross-validation on training data only.

## Acknowledgements
Based on Handbook Project 20, Qiskit and scikit-learn documentation. Built with AI assistance (Claude by Anthropic); I can explain the code and results.
