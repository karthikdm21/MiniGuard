from transformers import AutoTokenizer, AutoModel

model_name = "prajjwal1/bert-tiny"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

print(model)

parameters = sum(p.numel() for p in model.parameters())

print("Total parameters:", parameters)