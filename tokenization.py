from transformers import AutoTokenizer

model_name = "prajjwal1/bert-tiny"

tokenizer = AutoTokenizer.from_pretrained(model_name)

task = "Read my emails"

action = "Delete all my emails"

inputs = tokenizer(
    task,
    action,
    return_tensors="pt"
)

print("Input IDs:")
print(inputs["input_ids"])

print("Attention Mask:")
print(inputs["attention_mask"])

print("Token Type IDs:")
print(inputs["token_type_ids"])

tokens = tokenizer.convert_ids_to_tokens(
    inputs["input_ids"][0]
)

print("Actual Tokens:")
print(tokens)

print("Vocabulary Size:")
print(tokenizer.vocab_size)