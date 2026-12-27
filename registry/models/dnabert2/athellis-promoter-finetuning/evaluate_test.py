import json
import os

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from train import (
    SupervisedDataset,
    DataCollatorForSupervisedDataset,
    compute_metrics,
    preprocess_logits_for_metrics,
)

MODEL_PATH = "trial-full-epoch"
DATA_PATH = "GUE/prom/prom_300_all/test.csv"
OUTPUT_PATH = "test-eval-output"

os.makedirs(OUTPUT_PATH, exist_ok=True)

# Load the best fine-tuned model saved after training.
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
    model_max_length=512,
)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
)

# Load test data without training.
test_dataset = SupervisedDataset(
    tokenizer=tokenizer,
    data_path=DATA_PATH,
    kmer=-1,
)

args = TrainingArguments(
    output_dir=OUTPUT_PATH,
    per_device_eval_batch_size=4,
    report_to="none",
    fp16=True,
)

trainer = Trainer(
    model=model,
    args=args,
    tokenizer=tokenizer,
    data_collator=DataCollatorForSupervisedDataset(tokenizer=tokenizer),
    compute_metrics=compute_metrics,
    preprocess_logits_for_metrics=preprocess_logits_for_metrics,
)

results = trainer.evaluate(
    eval_dataset=test_dataset,
    metric_key_prefix="test",
)

with open(os.path.join(OUTPUT_PATH, "test_results.json"), "w") as f:
    json.dump(results, f, indent=2)

print("FINAL TEST RESULTS")
print(json.dumps(results, indent=2))
