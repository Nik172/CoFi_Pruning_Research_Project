import sys
import numpy as np
import torch
from transformers import AutoTokenizer
from datasets import load_dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from codecarbon import EmissionsTracker
from torch.utils.data import DataLoader

# Import CoFi's custom architecture directly
from models.modeling_bert import BertForSequenceClassification

print("Loading CoFi sparse model and tokenizer...")
model_path = "D:/games/qnli_pruned_best"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = BertForSequenceClassification.from_pretrained(model_path)

# Force the model onto your RTX 4060 GPU cleanly
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# 1. Calculate Memory Size (Total active parameters in Millions)
total_params = sum(p.numel() for p in model.parameters())
memory_size_m = total_params / 1_000_000

# 2. Calculate Exact Sparsity (Compared to standard 109M parameter BERT-base)
base_bert_params = 109482240
sparsity_pct = (1 - (total_params / base_bert_params)) * 100

print("Loading and tokenizing QNLI dataset...")
dataset = load_dataset("glue", "qnli")
def tokenize_function(examples):
    return tokenizer(examples["question"], examples["sentence"], padding="max_length", truncation=True, max_length=128)

tokenized_eval = dataset["validation"].map(tokenize_function, batched=True)
tokenized_eval.set_format(type="torch", columns=["input_ids", "token_type_ids", "attention_mask", "label"])

# Use a clean PyTorch DataLoader with a comfortable batch size for your 8GB VRAM
eval_dataloader = DataLoader(tokenized_eval, batch_size=32)

print("Starting energy tracker and evaluation...")
# CodeCarbon tracker (Fixed version)
tracker = EmissionsTracker(project_name="qnli_eval")
tracker.start()

all_preds = []
all_labels = []

# Set up CUDA events to measure exact execution hardware latency
start_event = torch.cuda.Event(enable_timing=True)
end_event = torch.cuda.Event(enable_timing=True)

start_event.record()

print("Running ultra-fast native evaluation loop...")
# Pure PyTorch inference loop (no tracking gradients, no hidden state accumulation)
with torch.no_grad():
    for batch in eval_dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        labels = batch["label"]
        
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        
        # Pull out logits cleanly based on how the custom model returns them
        logits = outputs[0] if isinstance(outputs, tuple) else getattr(outputs, "logits", outputs)
        preds = torch.argmax(logits, dim=-1)
        
        # Only move the final small prediction integers to CPU memory
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

end_event.record()
torch.cuda.synchronize()
total_latency_ms = start_event.elapsed_time(end_event)

emissions = tracker.stop()

# Compute final metric math
all_preds = np.array(all_preds)
all_labels = np.array(all_labels)

acc = accuracy_score(all_labels, all_preds)
precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='macro')

num_samples = len(all_labels)
throughput = num_samples / (total_latency_ms / 1000)
latency_per_sample_ms = total_latency_ms / num_samples

print("\n" + "="*60)
print("📊 FINAL SPREADSHEET METRICS 📊")
print("="*60)
print(f"Memory Size:        {memory_size_m:.2f} M")
print(f"Latency:            {latency_per_sample_ms:.3f} ms")
print(f"Accuracy:           {acc*100:.2f}%")
print(f"Throughput:         {throughput:.1f} samples/s")
print(f"% of Sparsity:      {sparsity_pct:.2f}%")
print(f"Precision:          {precision*100:.2f}%")
print(f"Recall:             {recall*100:.2f}%")
print(f"F1 Score:           {f1*100:.2f}%")
print("="*60)
print("Note: Check the generated 'emissions.csv' file for your Energy Consumption value.")