from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")

test_cases = [
    ["I", "hungry", "pizza"],
    ["hello", "mom", "I", "home"],
    ["where", "bathroom", "please"]
]

prompts = [
    lambda w: "Rewrite these ASL words into a grammatically correct natural English sentence. Words: " + " ".join(w) + ". Sentence:",
    lambda w: "Fix grammar: " + " ".join(w),
    lambda w: "Grammar correction: " + " ".join(w),
    lambda w: "Make a complete sentence: " + " ".join(w),
    lambda w: "Translate into a normal English sentence: " + " ".join(w),
    lambda w: "Sentence: " + " ".join(w)
]

for words in test_cases:
    print(f"\n--- Words: {words} ---")
    for i, p_func in enumerate(prompts):
        prompt = p_func(words)
        inputs = tokenizer(prompt, return_tensors="pt")
        outputs = model.generate(**inputs, max_new_tokens=30, num_beams=4, early_stopping=True)
        res = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"[{i}] -> {res}")
