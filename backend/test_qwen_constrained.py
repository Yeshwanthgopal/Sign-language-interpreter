from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, device_map="cpu")
words = ["please", "food", "icecream"]
messages = [
    {"role": "system", "content": "Translate the ASL signs to a minimal English sentence. Do NOT hallucinate extra words. ASL uses 'food' to mean 'eat' when acting as a verb.\n\nExamples:\nASL: you want food -> Do you want to eat?\nASL: I hungry pizza -> I am hungry for pizza.\nASL: please food icecream -> Please eat ice cream.\nASL: I like food -> I like to eat."},
    {"role": "user", "content": f"ASL: {' '.join(words)}"}
]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=20, do_sample=False)
res = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
print(f"Constrained Prompt: {res.strip()}")
