import time
from transformers import AutoModelForCausalLM, AutoTokenizer

print("Loading Qwen2.5-0.5B-Instruct...")
model_name = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")

test_cases = [
    ["I", "hungry", "pizza"],
    ["hello", "mom", "I", "home"],
    ["where", "bathroom", "please"],
    ["you", "want", "food"],
    ["I", "like", "food"]
]

for words in test_cases:
    words_str = " ".join(words)
    messages = [
        {"role": "system", "content": "You are an ASL to English translator. Convert the ASL signs into a natural, grammatically correct English sentence. Do not add any extra text."},
        {"role": "user", "content": f"ASL Signs: {words_str}"}
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    
    t0 = time.time()
    outputs = model.generate(**inputs, max_new_tokens=30, do_sample=False)
    t1 = time.time()
    
    res = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    print(f"Words: {words} -> {res.strip()} (Time: {t1-t0:.2f}s)")
