import time
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

print("Loading FLAN-T5-Small...")
tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")

test_cases = [
    ["I", "hungry", "pizza"],
    ["hello", "mom", "I", "home"],
    ["where", "bathroom", "please"],
    ["you", "want", "food"],
    ["I", "like", "food"],
    ["I", "eat", "food"]
]

few_shot_prompt = """Translate the ASL signs into a perfect English sentence. 
Context: ASL uses 'food' to mean 'eat'.

ASL: I hungry pizza
English: I am hungry for pizza.

ASL: hello mom I home
English: Hello mom, I am home.

ASL: where bathroom please
English: Where is the bathroom, please?

ASL: you want food
English: Do you want to eat?

ASL: I like food
English: I like to eat.

ASL: {words}
English:"""

print("\n--- Advanced Few-Shot Test ---")
for words in test_cases:
    words_str = " ".join(words)
    
    fs_prompt = few_shot_prompt.format(words=words_str)
    inputs = tokenizer(fs_prompt, return_tensors="pt")
    
    t0 = time.time()
    out = model.generate(**inputs, max_new_tokens=30, num_beams=4, early_stopping=True)
    t1 = time.time()
    
    fs_res = tokenizer.decode(out[0], skip_special_tokens=True)
    
    print(f"Words: {words} -> {fs_res} (Time: {t1-t0:.2f}s)")
