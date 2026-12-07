# NLP-Death-Records-Cancer-Registry

Classification of Spanish-language death records using rules, hierarchical SVM and RoBERTa.

## Files
- Modelo_Reglas_articulo.py: rule-based classifier (local Python, medSpaCy and Spanish QuickUMLS sample).
- Modelo_svm_articulo.ipynb: hierarchical SVM (Google Colab).
- Modelo_roberta_articulo.ipynb: biomedical-clinical RoBERTa (Google Colab, GPU recommended).

## Execution
Run the notebook cells in order in an authorized environment. For training use the original labeled file `base etiquetada limpia.xlsx`. For inference use the saved fitted model artifacts required by each notebook; these are not included in this package. Do not train on the held-out test dataset. The rules script also uses training labels to derive profile-to-class mappings in the experimental workflow. Follow its local path and dependency configuration.

The clinical data and individual predictions are restricted. Do not upload them to a public repository or an unauthorized computing environment.
