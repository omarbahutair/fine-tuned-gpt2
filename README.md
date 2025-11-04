# Fine-tuning GPT-2 for Sentiment Extraction

## Introduction
This project was my practical application of my theoretical study of 
transformers and LLMs. My primary goal is to understand how LLMs and 
transformers work. After which, to gain some practical experience in LLMs, I
fine-tuned gpt-2 for sentiment extraction

## What's the difference between fine-tuning and RAG?
After learning how transformer work, I wanted to build an LLM related project
that was not a from-scratch implementation. So, I was presented with two 
options, fine-tuning, and Retrieval-Augmented Generation (or RAG). The primary
difference between fine-tuning and RAG is fine-tuning consists of training the
entire LLM (or adding trainable parts to it) over a specialized dataset. A 
RAG system on the other hand, The context (or dataset), which can be in the 
form of text, pdf files, or a website, is split into chunks, each chunk is then
embedded into a vector, using a pre-trained embedding model, and saved in a 
vector index. When the user prompts the model, the prompts is then also 
embedded into the vector, using the same embedding model used for the vector
index, and then retrieves the closest vectors in the vector index. After it 
finds relevant context it adds the context to the original prompt in a 
predefined template. Finally, the new prompt is then passed on to the LLM to 
start text generation.

## Fine-tuning, How it works
Fine-tuning a model can be done in two primary methods:
1. Full fine-tuning: this is where you adjust all the weights in the original
   model by training the model on specialized dataset.
2. Parameter efficient fine-tuning (PEFT): This can be done in two ways:
   1. LoRA: This is done by adding two low-rank matrices to the attention and 
      MLP layers. They have the same effect as attention in MLP in which they
      will produce displacements to the original embeddings that will be added
      in parallel to the original attention and MLP displacements.
   2. Adapter: These are small FFNs that are plugged in after the attention and
      MLP layers.

## What I did in the project
For this project I used full fine-tuning for sequence classification. The special thing 
about sequence classification fine-tuning is that we add in another 
classification head, which is just a simple FFN, that takes in the output of 
the transformer and maps it to one of the three labels we provided (positive, 
negative, and neutral).