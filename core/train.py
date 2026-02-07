# train.py - 100% WORKING VERSION (MEMORY CORRECTED)
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, Trainer, TrainingArguments, DataCollatorForSeq2Seq
import pandas as pd
from datasets import Dataset
import torch
import gc
import warnings
warnings.filterwarnings('ignore')

## Limitation of GPU
print("Clearing GPU Memory before start...")
try:
    del model
    del trainer
    del train_dataloader
except NameError:
    pass
gc.collect()
torch.cuda.empty_cache()
print("Memory Cleared\n")

# LOADING DATASET

df = pd.read_csv("dataset_v2.csv")
print(f"Dataset loaded: {len(df)} samples")

dataset = Dataset.from_pandas(df)

# TOKENIZER + MODEL

model_name = "google/mt5-small"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# ------------------------------
# 3. PREPROCESSING
# ------------------------------
def preprocess_function(examples):
    inputs = ["hindi correct: " + text for text in examples["input"]]
    targets = examples["target"]

    model_inputs = tokenizer(
        inputs, max_length=128, truncation=True, padding="max_length"
    )

    labels = tokenizer(
        targets, max_length=128, truncation=True, padding="max_length"
    ).input_ids

    labels = [
        [(l if l != tokenizer.pad_token_id else -100) for l in label]
        for label in labels
    ]

    model_inputs["labels"] = labels
    return model_inputs

tokenized_dataset = dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=["input", "target"],
    desc="Tokenizing"
)

# CUSTOM DATA COLLATOR
def custom_data_collator(features):
    batch = {}
    keys = [k for k in features[0].keys() if k != "labels"]
    for key in keys:
        batch[key] = torch.tensor([f[key] for f in features])
    batch["labels"] = torch.tensor([f["labels"] for f in features], dtype=torch.long)
    return batch

# DEBUG CHECK
print("🔍 Quick check on first batch...")
dummy_batch = custom_data_collator([tokenized_dataset[0], tokenized_dataset[1]])
print(f"   Batch shape: {dummy_batch['input_ids'].shape}")
outputs = model(
    input_ids=dummy_batch["input_ids"][:1],
    attention_mask=dummy_batch["attention_mask"][:1],
    labels=dummy_batch["labels"][:1]
)
print(f"   ✓ Initial Loss: {outputs.loss.item():.4f}")


#TRAINING (FINAL CORRECTED VERSION)
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,

    # Batch 16 crashes with fp16=False. Batch 4 fits comfortably.
    per_device_train_batch_size=4,

    learning_rate=5e-5,
    warmup_steps=100,
    weight_decay=0.01,
    logging_steps=300,
    save_steps=5000,
    save_total_limit=2,
    fp16=False,
    report_to="none",
    dataloader_num_workers=0,
    remove_unused_columns=False,
    max_grad_norm=1.0,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=custom_data_collator,
)

if __name__ == "__main__":
    print("Starting training...")
    trainer.train()

    # SAVE
    model.save_pretrained("./hindi_correction_model")
    tokenizer.save_pretrained("./hindi_correction_model")
    print("Model saved successfully!")