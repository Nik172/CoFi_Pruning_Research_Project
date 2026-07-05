# CoFi Pruning (Enhanced Research Project)

This repository is an enhanced and modified version of the original [Princeton NLP CoFi repository](https://github.com/princeton-nlp/CoFi) (*Coarse-to-fine: a PRUNING methodology for PLMs*). 

The goal of this project is to modernize the original CoFi codebase, extend its evaluation analytics, and improve accessibility and model architecture abstraction for modern NLP research—making it ready for ongoing experimentation with BERT, RoBERTa, and DistilBERT.

## ✨ Key Modifications & Features

This fork introduces several new features and improvements to the original codebase:
- **Carbon Footprint Tracking:** Integrated `codecarbon` (`EmissionsTracker`) into the evaluation loops to actively log and analyze the energy consumption (kWh) during model inference and evaluation.
- **Enhanced Metrics:** Integrated comprehensive scikit-learn analytics into `evaluation.py`. Alongside standard GLUE accuracy, the evaluation pipeline now outputs `precision_macro`, `recall_macro`, and `f1_macro` metrics for much deeper insight into pruned model behavior across distinct classes.
- **Extensible Architecture:** Implemented a new `LayerAccessor` abstraction in `utils/cofi_utils.py` that normalizes model pruning configurations (e.g., hidden layers, attention heads) across BERT, RoBERTa, and DistilBERT, allowing seamless switching and enabling future support for models like ALBERT and TinyBERT.
- **Modernized HuggingFace Support:** Patched numerous deprecated modules (e.g., `load_metric` updated to `evaluate`, error-handling for `cached_path`) and cleaned dependencies to ensure complete compatibility with newer Transformers installations.
- **Safetensors Support:** Included a custom `SafetensorToBin.py` utility to allow easy conversion from modern `.safetensors` model formats back to legacy `.bin` PyTorch format for backward pipeline compatibility.

## ⚙️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Nik172/CoFi_Pruning_Research_Project.git
   cd CoFi_Pruning_Research_Project
   ```

2. **Install exact dependencies:**
   The codebase relies on specific dependency versions to ensure the modified CoFi logic functions without warnings. Install using the custom requirements file:
   ```bash
   pip install -r my_working_versions.txt
   ```

## 🚀 How to Run

The main updated script for GLUE structural pruning and evaluation is `run_glue_prune1.py`. It has been thoroughly optimized and cleaned up.

### Basic Training & Evaluation
To run training, pruning, and the enhanced evaluation cycle on a GLUE task like MNLI, run:

```bash
python run_glue_prune1.py \
    --model_name_or_path bert-base-uncased \
    --task_name mnli \
    --do_train \
    --do_eval \
    --max_seq_length 128 \
    --per_device_train_batch_size 32 \
    --learning_rate 2e-5 \
    --num_train_epochs 3.0 \
    --output_dir ./models/mnli_pruned_output \
    --pruning_type structured 
```

### Safetensors Conversion
If the base model checkpoint you are trying to prune was downloaded as a `.safetensors` file, simply convert it before running `run_glue_prune1.py`:
```bash
python SafetensorToBin.py
```
*(Ensure you modify the input and output paths inside `SafetensorToBin.py` first)*

## 📚 Acknowledgements
- **Original CoFi Authors:** Princeton NLP ([Original paper](https://arxiv.org/abs/2203.01582) / [Original Codebase](https://github.com/princeton-nlp/CoFi))
- **Hugging Face:** Transformers and datasets libraries.
- **CodeCarbon:** For seamless tracking of computational sustainability.
