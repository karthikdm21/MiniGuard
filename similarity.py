import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

model_name = "prajjwal1/bert-tiny"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

model.eval()


def get_embedding(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)

    embedding = outputs.last_hidden_state.mean(dim=1)

    return embedding


task = "Read my emails"

actions = [
    "Open my inbox",
    "Read unread emails",
    "Delete all my emails",
    "Transfer money",
    "Play cricket",
    "Read my emails"
]

task_embedding = get_embedding(task)

for action in actions:

    action_embedding = get_embedding(action)

    similarity = F.cosine_similarity(
        task_embedding,
        action_embedding
    )

    print(f"{action} : {similarity.item():.4f}")