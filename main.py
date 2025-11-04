from datasets import load_dataset
from transformers import GPT2Tokenizer, GPT2ForSequenceClassification, TrainingArguments, Trainer
import evaluate
import numpy as np

dataset = load_dataset("mteb/tweet_sentiment_extraction")

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

tokenizer.pad_token = tokenizer.eos_token

def tokenize(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True)

tokenized_dataset = dataset.map(tokenize, batched=True)

train_subset = tokenized_dataset['train'].shuffle(seed=44).select(range(500))
test_subset = tokenized_dataset['test'].shuffle(seed=44).select(range(500))

# 3 labels: negative, neutral, and positive
model = GPT2ForSequenceClassification.from_pretrained("gpt2", num_labels=3)

metric = evaluate.load('accuracy')

def compute_metrics(eval_pred):
   logits, labels = eval_pred
   predictions = np.argmax(logits, axis=-1)
   return metric.compute(predictions=predictions, references=labels)


training_args = TrainingArguments(
   output_dir="test_trainer",
   per_device_train_batch_size=1,  # Reduce batch size here
   per_device_eval_batch_size=1,    # Optionally, reduce for evaluation as well
   gradient_accumulation_steps=4
)


trainer = Trainer(
   model=model,
   args=training_args,
   train_dataset=train_subset,
   eval_dataset=test_subset,
   compute_metrics=compute_metrics,
)

trainer.train()

trainer.evaluate()

trainer.save_model(output_dir="fine_tuned_gpt2")