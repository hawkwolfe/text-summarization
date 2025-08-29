from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

'''
Class to instantiate a tokenizer and model for text summarization
Accepts a model name (hugging face repo id) as a string
Model must be downloaded to local folder in ./models/{model name}
'''
class Summarizer:
  def __init__(self, model):
    self.tokenizer = AutoTokenizer.from_pretrained(f'./models/{model}', local_files_only=True)
    self.model = AutoModelForSeq2SeqLM.from_pretrained(f'./models/{model}', local_files_only=True)
  
  def summarize(self, text):
    inputs = self.tokenizer(text, return_tensors='pt').input_ids
    outputs = self.model.generate(inputs, max_new_tokens=100, do_sample=False)
    return self.tokenizer.decode(outputs[0], skip_special_tokens=True)