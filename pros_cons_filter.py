import re
import json
from transformers import pipeline

# ---------- STEP 1: Filter irrelevant content ----------
def is_relevant(text):
    """
    Simple filter to drop off-topic or junk content
    """
    if not text or len(text.split()) < 5:
        return False
    # remove meme/emoji heavy posts
    if re.search(r"😂|🤣|lol|meme|tiktok", text.lower()):
        return False
    # remove links-only or promotional spam
    if re.match(r"http\S+", text.strip()):
        return False
    return True


# ---------- STEP 2: Load LLM ----------
# You can switch model here (mistral, llama, etc.)
model_name = "mistralai/Mistral-7B-Instruct-v0.2"
pipe = pipeline("text-generation", model=model_name, device=0)

# ---------- STEP 3: Extract Pros and Cons ----------
def extract_pros_cons(text):
    """
    Send cleaned review text to LLM to extract structured pros and cons
    """
    prompt = f"""
    You are analyzing a product review.
    Review: "{text}"

    Task: Identify clear Pros and Cons from this review.
    Answer strictly in JSON format:
    {{
        "pros": ["list of positive points"],
        "cons": ["list of negative points"]
    }}
    """

    response = pipe(prompt, max_new_tokens=256, do_sample=False)
    try:
        # extract JSON safely
        output_text = response[0]["generated_text"]
        json_start = output_text.find("{")
        json_end = output_text.rfind("}") + 1
        return json.loads(output_text[json_start:json_end])
    except Exception:
        return {"pros": [], "cons": []}


# ---------- STEP 4: Process a dataset ----------
def process_reviews(input_file, output_file):
    results = []
    with open(input_file, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            review = obj.get("cleaned_text", "")
            if is_relevant(review):
                pros_cons = extract_pros_cons(review)
                obj.update(pros_cons)
                results.append(obj)

    with open(output_file, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"✅ Processed {len(results)} reviews with Pros/Cons -> {output_file}")


if __name__ == "__main__":
    # Example run
    process_reviews("processed_data/stream_clean.jsonl",
                    "processed_data/pros_cons.jsonl")






# import re
# import json
# import torch
# from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

# # ---------- STEP 1: Filter irrelevant content ----------
# def is_relevant(text):
#     """
#     Simple filter to drop off-topic or junk content
#     """
#     if not text or len(text.split()) < 5:
#         return False
#     # remove meme/emoji heavy posts
#     if re.search(r"😂|🤣|lol|meme|tiktok", text.lower()):
#         return False
#     # remove links-only or promotional spam
#     if re.match(r"http\S+", text.strip()):
#         return False
#     return True


# # ---------- STEP 2: Load LLaMA 3.1 8B ----------
# MODEL_NAME = "meta-llama/Meta-Llama-3-8B-Instruct"

# print("🚀 Loading model... (first run will download ~15GB)")

# tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# model = AutoModelForCausalLM.from_pretrained(
#     MODEL_NAME,
#     device_map="auto",        # auto-detect GPU or CPU
#     torch_dtype=torch.float16,
#     load_in_4bit=True         # quantization (saves VRAM)
# )

# pipe = pipeline(
#     "text-generation",
#     model=model,
#     tokenizer=tokenizer,
#     device_map="auto"
# )


# # ---------- STEP 3: Extract Pros and Cons ----------
# def extract_pros_cons(text):
#     """
#     Send cleaned review text to LLaMA to extract structured pros and cons
#     """
#     prompt = f"""
#     You are analyzing a product review.
#     Review: "{text}"

#     Task: Identify clear Pros and Cons from this review.
#     Answer strictly in JSON format only:
#     {{
#         "pros": ["list of positive points"],
#         "cons": ["list of negative points"]
#     }}
#     """

#     response = pipe(prompt, max_new_tokens=256, do_sample=False)

#     output_text = response[0]["generated_text"]

#     # Try to extract JSON safely
#     try:
#         json_start = output_text.find("{")
#         json_end = output_text.rfind("}") + 1
#         parsed = json.loads(output_text[json_start:json_end])
#         return parsed
#     except Exception:
#         return {"pros": [], "cons": [], "raw_output": output_text}


# # ---------- STEP 4: Process a dataset ----------
# def process_reviews(input_file, output_file):
#     results = []
#     with open(input_file, "r", encoding="utf-8") as f:
#         for line in f:
#             obj = json.loads(line)
#             review = obj.get("cleaned_text", "")
#             if is_relevant(review):
#                 pros_cons = extract_pros_cons(review)
#                 obj.update(pros_cons)
#                 results.append(obj)

#     with open(output_file, "w", encoding="utf-8") as f:
#         for r in results:
#             f.write(json.dumps(r, ensure_ascii=False) + "\n")

#     print(f"✅ Processed {len(results)} reviews with Pros/Cons -> {output_file}")


# if __name__ == "__main__":
#     # Example run
#     process_reviews(
#         "processed_data/stream_clean.jsonl",
#         "processed_data/pros_cons.jsonl"
#     )
