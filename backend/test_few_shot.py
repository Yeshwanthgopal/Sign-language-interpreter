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
    ["I", "like", "food"]
]

few_shot_prompt = """Translate ASL words to English grammar.
Words: I hungry pizza
English: I am hungry for pizza.
Words: hello mom I home
English: Hello mom, I am home.
Words: where bathroom please
English: Where is the bathroom, please?
Words: you want food
English: Do you want to eat?
Words: I like food
English: I like to eat.
Words: {words}
English:"""

print("\n--- Testing Zero-Shot vs Few-Shot (Karpathy Prompting Skills) ---")
for words in test_cases:
    words_str = " ".join(words)
    
    # Zero shot
    zs_prompt = f"Fix grammar: {words_str}"
    inputs = tokenizer(zs_prompt, return_tensors="pt")
    out = model.generate(**inputs, max_new_tokens=30)
    zs_res = tokenizer.decode(out[0], skip_special_tokens=True)
    
    # Few shot
    fs_prompt = few_shot_prompt.format(words=words_str)
    inputs = tokenizer(fs_prompt, return_tensors="pt")
    out = model.generate(**inputs, max_new_tokens=30)
    fs_res = tokenizer.decode(out[0], skip_special_tokens=True)
    
    print(f"\nWords: {words}")
    print(f"Zero-Shot -> {zs_res}")
    print(f"Few-Shot  -> {fs_res}")
