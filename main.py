import os
from huggingface_hub import snapshot_download
from modules.Summarizer import Summarizer

def main():
  os.environ['HF_HUB_OFFLINE'] = '1'

  model = 'philschmid/bart-large-cnn-samsum'

  # Uncomment only to download a new model
  # snapshot_download(repo_id=model, repo_type='model', local_dir=f'./models/{model}')

  text = '''
  Customer: I want to dispute a transaction
  Bot: Okay, I'd be happy to help you. Do you know your debt card number?
  Customer: No
  Bot: Please wait while I connect you to a banker for assistance.
  Agent: Good morning, I understand you need help disputing a transaction. Do you have the date, merchant, and amount?
  Customer: Yes, it's Wal-Mart on 8/20/2025 for $37.
  Agent: Great, and is this fraud or a merchant dispute?
  Customer: A merchant dispute.
  Agent: What is the reason for the dispute?
  Customer: I was charged twice for the merchandise.
  Agent: Have you contacted Wal-Mart to attempt to resolve the dispute?
  Customer: Yes
  Agent: Okay, I've filed the dispute for you. You should receive a response within 10 days.
  '''

  summarizer = Summarizer(model)
  output = summarizer.summarize(text)
  print(output)

if __name__ == "__main__":
  main()