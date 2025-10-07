# product_pipeline.py
import os
from reddit_fetcher import fetch_historical
from preprocess import preprocess_data
from sentiment_pipeline import run_sentiment
from product_search import search_product, extract_pros_cons

def run_full_pipeline(product_name, limit=300):
    print(f"\n🚀 Running pipeline for: {product_name}\n")

    # 1. Fetch Reddit posts
    print("📥 Fetching Reddit data...")
    df = search_product(product_name, limit=limit)
    if df is None or df.empty:
        print("❌ No data found!")
        return None

    raw_file = f"processed_data/{product_name}_raw.csv"
    df.to_csv(raw_file, index=False)
    print(f"✅ Saved raw data → {raw_file}")

    # 2. Preprocess
    print("🧹 Preprocessing data...")
    clean_file = f"processed_data/{product_name}_clean.csv"
    df_clean = preprocess_data(raw_file, clean_file)
    if df_clean is None or df_clean.empty:
        print("❌ Preprocessing failed")
        return None
    print(f"✅ Clean data → {clean_file}")

    # 3. Sentiment + emotion
    print("💡 Running sentiment + emotion analysis...")
    advanced_file = f"processed_data/{product_name}_advanced.csv"
    run_sentiment(clean_file, advanced_file)
    print(f"✅ Sentiment + emotion results → {advanced_file}")

    # 4. Pros & cons extraction
    print("📊 Extracting pros and cons...")
    pros, cons = extract_pros_cons(df_clean)

    print("\n=== RESULTS SUMMARY ===")
    print(f"Product: {product_name}")
    print("\n✅ Pros:")
    for p in pros: print(" +", p)
    print("\n❌ Cons:")
    for c in cons: print(" -", c)

    print("\n📂 All results stored in processed_data/")

    return {
        "product": product_name,
        "raw_file": raw_file,
        "clean_file": clean_file,
        "advanced_file": advanced_file,
        "pros": pros,
        "cons": cons
    }

if __name__ == "__main__":
    product = input("🔎 Enter a product to analyze: ").strip()
    run_full_pipeline(product)




# import os
# import sys
# from reddit_fetcher import fetch_historical, start_streaming
# from preprocess import preprocess_data
# from sentiment_pipeline import run_sentiment
# from pros_cons_filter import process_reviews   # NEW IMPORT

# def run_full_pipeline(product, mode="historical"):
#     """
#     Full pipeline for Reddit product analysis:
#     1. Fetch Reddit data
#     2. Preprocess
#     3. Sentiment + emotion analysis
#     4. Pros & Cons filtering (via LLM)
#     """

#     # --------------------
#     # Step 1: Data Fetch
#     # --------------------
#     if mode == "historical":
#         print(f"\n📥 Fetching historical data for '{product}'...")
#         fetch_historical(limit_per_sub=100)
#         raw_file = f"processed_data/{product}_raw.csv"  # optional placeholder
#     elif mode == "stream":
#         print(f"\n📡 Streaming live data for '{product}'...")
#         start_streaming(limit=50, duration=60)
#         raw_file = f"processed_data/{product}_raw.csv"
#     else:
#         raise ValueError("Mode must be 'historical' or 'stream'.")

#     # --------------------
#     # Step 2: Preprocess
#     # --------------------
#     print("\n🧹 Preprocessing data...")
#     clean_file = f"processed_data/{product}_clean.csv"
#     df_clean = preprocess_data("stream_data" if mode=="stream" else "historical_data",
#                                clean_file)
#     if df_clean is None:
#         print("❌ No data found after preprocessing. Exiting.")
#         return

#     # --------------------
#     # Step 3: Sentiment + Emotions
#     # --------------------
#     print("\n📊 Running sentiment + emotion analysis...")
#     advanced_file = f"processed_data/{product}_advanced.csv"
#     df_final = run_sentiment(clean_file, advanced_file)

#     # --------------------
#     # Step 4: Pros & Cons Filtering
#     # --------------------
#     print("\n🔎 Extracting Pros & Cons using LLM...")
#     pros_cons_file = f"processed_data/{product}_pros_cons.jsonl"
#     process_reviews(advanced_file, pros_cons_file)
#     print(f"✅ Pros & Cons extracted -> {pros_cons_file}")

#     print("\n🎉 Pipeline completed successfully!")


# if __name__ == "__main__":
#     print("\n=== Reddit Product Analysis Pipeline ===")
#     product = input("Enter product name (e.g. iPhone 17, Tesla Model 3): ").strip()
#     print("1. Historical fetch → preprocess → analyze → pros/cons")
#     print("2. Real-time streaming → preprocess → analyze → pros/cons")
#     choice = input("Enter 1 or 2: ").strip()

#     if choice == "1":
#         run_full_pipeline(product, mode="historical")
#     elif choice == "2":
#         run_full_pipeline(product, mode="stream")
#     else:
#         print("❌ Invalid choice. Exiting.")

