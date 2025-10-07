# # sentiment_emoberta_roberta.py
# import os
# import pandas as pd
# from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

# # ==========================
# # Load Models
# # ==========================

# print("🚀 Loading EmoBERTa (GoEmotions fine-grained emotions)...")
# emo_model_id = "joeddav/distilbert-base-uncased-go-emotions-student"
# emo_classifier = pipeline("text-classification", model=emo_model_id, return_all_scores=True)

# print("🚀 Loading RoBERTa (sentiment polarity)...")
# roberta_model_id = "cardiffnlp/twitter-roberta-base-sentiment"
# roberta_classifier = pipeline("sentiment-analysis", model=roberta_model_id)

# # ==========================
# # Load Preprocessed Data
# # ==========================

# input_file = "processed_data/all_stream_data_clean.csv"
# output_file = "processed_data/all_stream_data_advanced.csv"

# print(f"📂 Checking input file: {input_file}")
# if not os.path.exists(input_file):
#     raise FileNotFoundError(f"⚠️ File not found: {input_file}. Run preprocess.py first.")

# df = pd.read_csv(input_file)
# print("✅ Rows loaded:", len(df))
# print(df.head(3))

# if len(df) == 0:
#     raise ValueError("⚠️ The input CSV is empty. Please check preprocess.py output.")

# # ==========================
# # Run Inference
# # ==========================

# def analyze_text(text):
#     if not isinstance(text, str) or not text.strip():
#         return {}, {}
    
#     text = text[:512]  # avoid truncation issues
    
#     # EmoBERTa emotions
#     emo_scores = emo_classifier(text)[0]
#     emo_dict = {item["label"]: item["score"] for item in emo_scores}
    
#     # RoBERTa sentiment
#     sentiment = roberta_classifier(text)[0]
#     sent_dict = {sentiment["label"]: sentiment["score"]}
    
#     return emo_dict, sent_dict

# results = []
# for i, text in enumerate(df["cleaned_text"], 1):
#     emo_dict, sent_dict = analyze_text(text)
#     results.append((emo_dict, sent_dict))
    
#     if i % 10 == 0:
#         print(f"🔍 Processed {i}/{len(df)} rows...")

# df["emotions"], df["sentiment"] = zip(*results)

# # Expand dictionary columns
# emo_df = df["emotions"].apply(pd.Series).fillna(0)
# sent_df = df["sentiment"].apply(pd.Series).fillna(0)

# # Merge everything
# df_final = pd.concat([df, emo_df, sent_df], axis=1)

# # ==========================
# # Save Output
# # ==========================

# os.makedirs("processed_data", exist_ok=True)
# df_final.to_csv(output_file, index=False, encoding="utf-8")

# print(f"\n✅ Advanced model results saved at {output_file}")
# print("📁 Files in processed_data directory:", os.listdir("processed_data"))
# print(df_final.head()[['cleaned_text', 'sentiment', 'emotions']])





# sentiment_emoberta_roberta.py
# import os
# import pandas as pd
# from transformers import pipeline
# from sklearn.metrics import classification_report, accuracy_score

# # ==========================
# # Load Models
# # ==========================

# print("🚀 Loading EmoBERTa (GoEmotions fine-grained emotions)...")
# emo_model_id = "joeddav/distilbert-base-uncased-go-emotions-student"
# emo_classifier = pipeline("text-classification", model=emo_model_id, return_all_scores=True)

# print("🚀 Loading RoBERTa (sentiment polarity)...")
# roberta_model_id = "cardiffnlp/twitter-roberta-base-sentiment"
# roberta_classifier = pipeline("sentiment-analysis", model=roberta_model_id)

# # ==========================
# # Load Preprocessed Data
# # ==========================

# input_file = "processed_data/all_stream_data_clean.csv"
# output_file = "processed_data/all_stream_data_advanced.csv"

# print(f"📂 Checking input file: {input_file}")
# if not os.path.exists(input_file):
#     raise FileNotFoundError(f"⚠️ File not found: {input_file}. Run preprocess.py first.")

# df = pd.read_csv(input_file)
# print("✅ Rows loaded:", len(df))
# print(df.head(3))

# if len(df) == 0:
#     raise ValueError("⚠️ The input CSV is empty. Please check preprocess.py output.")

# # ==========================
# # Run Inference
# # ==========================

# def analyze_text(text):
#     if not isinstance(text, str) or not text.strip():
#         return {}, {}
    
#     text = text[:512]  # avoid truncation issues
    
#     # EmoBERTa emotions
#     emo_scores = emo_classifier(text)[0]
#     emo_dict = {item["label"]: item["score"] for item in emo_scores}
    
#     # RoBERTa sentiment
#     sentiment = roberta_classifier(text)[0]
#     sent_dict = {sentiment["label"]: sentiment["score"]}
    
#     return emo_dict, sent_dict

# results = []
# pred_labels = []  # for accuracy calculation

# for i, text in enumerate(df["cleaned_text"], 1):
#     emo_dict, sent_dict = analyze_text(text)
#     results.append((emo_dict, sent_dict))
    
#     # store predicted sentiment label (highest prob)
#     if sent_dict:
#         pred_label = max(sent_dict, key=sent_dict.get)
#         pred_labels.append(pred_label)
#     else:
#         pred_labels.append("neutral")
    
#     if i % 10 == 0:
#         print(f"🔍 Processed {i}/{len(df)} rows...")

# df["emotions"], df["sentiment"] = zip(*results)
# df["predicted_sentiment"] = pred_labels

# # Expand dictionary columns
# emo_df = df["emotions"].apply(pd.Series).fillna(0)
# sent_df = df["sentiment"].apply(pd.Series).fillna(0)

# # Merge everything
# df_final = pd.concat([df, emo_df, sent_df], axis=1)

# # ==========================
# # Accuracy Calculation (if ground truth exists)
# # ==========================

# if "true_sentiment" in df_final.columns:
#     print("\n📊 Evaluating Accuracy against ground truth...")
#     acc = accuracy_score(df_final["true_sentiment"], df_final["predicted_sentiment"])
#     print(f"✅ Sentiment Accuracy: {acc*100:.2f}%")
#     print("\nDetailed Report:")
#     print(classification_report(df_final["true_sentiment"], df_final["predicted_sentiment"]))
# else:
#     print("\n⚠️ No ground truth column (true_sentiment) found. Skipping accuracy calculation.")

# # ==========================
# # Save Output
# # ==========================

# os.makedirs("processed_data", exist_ok=True)
# df_final.to_csv(output_file, index=False, encoding="utf-8")

# print(f"\n✅ Advanced model results saved at {output_file}")
# print("📁 Files in processed_data directory:", os.listdir("processed_data"))
# print(df_final.head()[['cleaned_text', 'predicted_sentiment', 'emotions']])











# sentiment_bert_roberta.py
# import os
# import pandas as pd
# import torch
# from transformers import pipeline
# from sklearn.metrics import classification_report, accuracy_score

# # ==========================
# # Device Setup (CPU/GPU)
# # ==========================
# print("🔍 Checking device...")
# if torch.cuda.is_available():
#     device = 0  # GPU
#     print("✅ CUDA Available: True")
#     print("🖥️ GPU Name:", torch.cuda.get_device_name(0))
# else:
#     device = -1  # CPU
#     print("⚠️ CUDA Available: False, using CPU")

# # ==========================
# # Load Models
# # ==========================
# print("🚀 Loading BERT-GoEmotions (fine-grained emotions)...")
# emo_model_id = "bhadresh-savani/bert-base-go-emotion"
# emo_classifier = pipeline("text-classification", model=emo_model_id, return_all_scores=True, device=device)

# print("🚀 Loading RoBERTa (sentiment polarity)...")
# roberta_model_id = "cardiffnlp/twitter-roberta-base-sentiment"
# roberta_classifier = pipeline("sentiment-analysis", model=roberta_model_id, device=device)

# # ==========================
# # Load Preprocessed Data
# # ==========================
# input_file = "processed_data/all_stream_data_clean.csv"
# output_file = "processed_data/all_stream_data_bert_roberta.csv"

# print(f"📂 Checking input file: {input_file}")
# if not os.path.exists(input_file):
#     raise FileNotFoundError(f"⚠️ File not found: {input_file}. Run preprocess.py first.")

# df = pd.read_csv(input_file)
# print("✅ Rows loaded:", len(df))
# print(df.head(3))

# if len(df) == 0:
#     raise ValueError("⚠️ The input CSV is empty. Please check preprocess.py output.")

# # ==========================
# # Run Inference
# # ==========================
# def analyze_text(text):
#     if not isinstance(text, str) or not text.strip():
#         return {}, {}
    
#     text = text[:512]  # avoid truncation issues
    
#     # BERT emotions
#     emo_scores = emo_classifier(text)[0]
#     emo_dict = {item["label"]: item["score"] for item in emo_scores}
    
#     # RoBERTa sentiment
#     sentiment = roberta_classifier(text)[0]
#     sent_dict = {sentiment["label"]: sentiment["score"]}
    
#     return emo_dict, sent_dict

# results = []
# pred_labels = []  # for accuracy calculation

# for i, text in enumerate(df["cleaned_text"], 1):
#     emo_dict, sent_dict = analyze_text(text)
#     results.append((emo_dict, sent_dict))
    
#     # store predicted sentiment label (highest prob)
#     if sent_dict:
#         pred_label = max(sent_dict, key=sent_dict.get)
#         pred_labels.append(pred_label)
#     else:
#         pred_labels.append("neutral")
    
#     if i % 10 == 0:
#         print(f"🔍 Processed {i}/{len(df)} rows...")

# df["emotions"], df["sentiment"] = zip(*results)
# df["predicted_sentiment"] = pred_labels

# # Expand dictionary columns
# emo_df = df["emotions"].apply(pd.Series).fillna(0)
# sent_df = df["sentiment"].apply(pd.Series).fillna(0)

# # Merge everything
# df_final = pd.concat([df, emo_df, sent_df], axis=1)

# # ==========================
# # Accuracy Calculation (if ground truth exists)
# # ==========================
# if "true_sentiment" in df_final.columns:
#     print("\n📊 Evaluating Accuracy against ground truth...")
#     acc = accuracy_score(df_final["true_sentiment"], df_final["predicted_sentiment"])
#     print(f"✅ Sentiment Accuracy: {acc*100:.2f}%")
#     print("\nDetailed Report:")
#     print(classification_report(df_final["true_sentiment"], df_final["predicted_sentiment"]))
# else:
#     print("\n⚠️ No ground truth column (true_sentiment) found. Skipping accuracy calculation.")

# # ==========================
# # Save Output
# # ==========================
# os.makedirs("processed_data", exist_ok=True)
# df_final.to_csv(output_file, index=False, encoding="utf-8")

# print(f"\n✅ Advanced model results saved at {output_file}")
# print("📁 Files in processed_data directory:", os.listdir("processed_data"))
# print(df_final.head()[['cleaned_text', 'predicted_sentiment', 'emotions']])







# import os
# import pandas as pd
# import torch
# from transformers import pipeline
# from sklearn.metrics import classification_report, accuracy_score
# from packaging import version

# # ==========================
# # Device Setup (CPU/GPU)
# # ==========================
# print("🔍 Checking device...")
# if torch.cuda.is_available():
#     device = 0  # GPU
#     print("✅ CUDA Available: True")
#     print("🖥️ GPU Name:", torch.cuda.get_device_name(0))
# else:
#     device = -1  # CPU
#     print("⚠️ CUDA Available: False, using CPU")

# # ==========================
# # Load Models
# # ==========================
# print("🚀 Loading BERT-GoEmotions (fine-grained emotions)...")
# emo_model_id = "bhadresh-savani/bert-base-go-emotion"
# emo_classifier = pipeline(
#     "text-classification",
#     model=emo_model_id,
#     top_k=None,  # replaces return_all_scores=True
#     device=device
# )

# print("🚀 Loading RoBERTa (sentiment polarity)...")
# # Auto-switch to safetensors model if torch < 2.6
# if version.parse(torch.__version__) < version.parse("2.6"):
#     roberta_model_id = "cardiffnlp/twitter-roberta-base-sentiment-latest"
#     print(f"⚠️ Torch {torch.__version__} < 2.6 → using safetensors model: {roberta_model_id}")
# else:
#     roberta_model_id = "cardiffnlp/twitter-roberta-base-sentiment"
#     print(f"✅ Torch {torch.__version__} → using standard model: {roberta_model_id}")

# roberta_classifier = pipeline("sentiment-analysis", model=roberta_model_id, device=device)

# # ==========================
# # Load Preprocessed Data
# # ==========================
# input_file = "processed_data/all_stream_data_clean.csv"
# output_file = "processed_data/all_stream_data_bert_roberta.csv"

# print(f"📂 Checking input file: {input_file}")
# if not os.path.exists(input_file):
#     raise FileNotFoundError(f"⚠️ File not found: {input_file}. Run preprocess.py first.")

# df = pd.read_csv(input_file)
# print("✅ Rows loaded:", len(df))
# print(df.head(3))

# if len(df) == 0:
#     raise ValueError("⚠️ The input CSV is empty. Please check preprocess.py output.")

# # ==========================
# # Run Inference
# # ==========================
# def analyze_text(text):
#     if not isinstance(text, str) or not text.strip():
#         return {}, {}

#     text = text[:512]  # avoid truncation issues

#     # BERT emotions
#     emo_scores = emo_classifier(text)[0]
#     emo_dict = {item["label"]: item["score"] for item in emo_scores}

#     # RoBERTa sentiment
#     sentiment = roberta_classifier(text)[0]
#     sent_dict = {sentiment["label"]: sentiment["score"]}

#     return emo_dict, sent_dict

# results = []
# pred_labels = []  # for accuracy calculation

# for i, text in enumerate(df["cleaned_text"], 1):
#     emo_dict, sent_dict = analyze_text(text)
#     results.append((emo_dict, sent_dict))

#     # store predicted sentiment label (highest prob)
#     if sent_dict:
#         pred_label = max(sent_dict, key=sent_dict.get)
#         pred_labels.append(pred_label)
#     else:
#         pred_labels.append("neutral")

#     if i % 10 == 0:
#         print(f"🔍 Processed {i}/{len(df)} rows...")

# df["emotions"], df["sentiment"] = zip(*results)
# df["predicted_sentiment"] = pred_labels

# # Expand dictionary columns
# emo_df = df["emotions"].apply(pd.Series).fillna(0)
# sent_df = df["sentiment"].apply(pd.Series).fillna(0)

# # Merge everything
# df_final = pd.concat([df, emo_df, sent_df], axis=1)

# # ==========================
# # Accuracy Calculation (if ground truth exists)
# # ==========================
# if "true_sentiment" in df_final.columns:
#     print("\n📊 Evaluating Accuracy against ground truth...")
#     acc = accuracy_score(df_final["true_sentiment"], df_final["predicted_sentiment"])
#     print(f"✅ Sentiment Accuracy: {acc*100:.2f}%")
#     print("\nDetailed Report:")
#     print(classification_report(df_final["true_sentiment"], df_final["predicted_sentiment"]))
# else:
#     print("\n⚠️ No ground truth column (true_sentiment) found. Skipping accuracy calculation.")

# # ==========================
# # Save Output
# # ==========================
# os.makedirs("processed_data", exist_ok=True)
# df_final.to_csv(output_file, index=False, encoding="utf-8")

# print(f"\n✅ Advanced model results saved at {output_file}")
# print("📁 Files in processed_data directory:", os.listdir("processed_data"))
# print(df_final.head()[['cleaned_text', 'predicted_sentiment', 'emotions']])







# import os
# import pandas as pd
# import torch
# from transformers import pipeline
# from sklearn.metrics import classification_report, accuracy_score

# # ==========================
# # Device Setup (CPU/GPU)
# # ==========================
# print("🔍 Checking device...")
# device = 0 if torch.cuda.is_available() else -1
# if device == 0:
#     print("✅ CUDA Available: True")
#     print("🖥️ GPU Name:", torch.cuda.get_device_name(0))
#     print("⚡ CUDA Runtime Version:", torch.version.cuda)
#     print("🧩 cuDNN Version:", torch.backends.cudnn.version())
# else:
#     print("⚠️ CUDA Available: False, using CPU")

# # ==========================
# # Load Models
# # ==========================
# print("🚀 Loading Emotion Model (RoBERTa-GoEmotions)...")
# emo_model_id = "SamLowe/roberta-base-go_emotions"  # ✅ safe version
# emo_classifier = pipeline(
#     "text-classification",
#     model=emo_model_id,
#     device=device,
#     top_k=None,       # returns all emotions with scores
#     truncation=True
# )

# print("🚀 Loading Sentiment Model (BERTweet Sentiment)...")
# sentiment_model_id = "finiteautomata/bertweet-base-sentiment-analysis"  # ✅ safe version
# roberta_classifier = pipeline(
#     "sentiment-analysis",
#     model=sentiment_model_id,
#     device=device,
#     truncation=True
# )

# # ==========================
# # Load Preprocessed Data
# # ==========================
# input_file = "processed_data/all_stream_data_clean.csv"
# output_file = "processed_data/all_stream_data_bert_roberta.csv"

# print(f"📂 Checking input file: {input_file}")
# if not os.path.exists(input_file):
#     raise FileNotFoundError(f"⚠️ File not found: {input_file}. Run preprocess.py first.")

# df = pd.read_csv(input_file)
# print("✅ Rows loaded:", len(df))
# print(df.head(3))

# if len(df) == 0:
#     raise ValueError("⚠️ The input CSV is empty. Please check preprocess.py output.")

# # ==========================
# # Run Inference (Batch Mode)
# # ==========================
# texts = df["cleaned_text"].astype(str).tolist()

# print("🔍 Running emotion analysis...")
# emo_preds = emo_classifier(texts, batch_size=16)

# print("🔍 Running sentiment analysis...")
# sent_preds = roberta_classifier(texts, batch_size=16)

# results = []
# pred_labels = []

# for emo, sent in zip(emo_preds, sent_preds):
#     # Emotion predictions
#     emo_dict = {item["label"]: item["score"] for item in emo}
    
#     # Sentiment predictions
#     sent_dict = {sent["label"]: sent["score"]}
    
#     results.append((emo_dict, sent_dict))
    
#     # Predicted sentiment = highest score
#     pred_labels.append(max(sent_dict, key=sent_dict.get))

# df["emotions"], df["sentiment"] = zip(*results)
# df["predicted_sentiment"] = pred_labels

# # ==========================
# # Expand Dictionary Columns
# # ==========================
# # Ensure consistent emotion columns
# all_emo_labels = set().union(*df["emotions"].apply(dict.keys))
# emo_df = pd.DataFrame(df["emotions"].tolist()).reindex(columns=sorted(all_emo_labels)).fillna(0)

# # Ensure consistent sentiment columns
# all_sent_labels = set().union(*df["sentiment"].apply(dict.keys))
# sent_df = pd.DataFrame(df["sentiment"].tolist()).reindex(columns=sorted(all_sent_labels)).fillna(0)

# # Merge everything
# df_final = pd.concat([df, emo_df, sent_df], axis=1)

# # ==========================
# # Accuracy Calculation (if ground truth exists)
# # ==========================
# if "true_sentiment" in df_final.columns:
#     print("\n📊 Evaluating Accuracy against ground truth...")
#     acc = accuracy_score(df_final["true_sentiment"], df_final["predicted_sentiment"])
#     print(f"✅ Sentiment Accuracy: {acc*100:.2f}%")
#     print("\nDetailed Report:")
#     print(classification_report(df_final["true_sentiment"], df_final["predicted_sentiment"]))
# else:
#     print("\n⚠️ No ground truth column (true_sentiment) found. Skipping accuracy calculation.")

# # ==========================
# # Save Output
# # ==========================
# os.makedirs("processed_data", exist_ok=True)
# df_final.to_csv(output_file, index=False, encoding="utf-8")

# print(f"\n✅ Advanced model results saved at {output_file}")
# print("📁 Files in processed_data directory:", os.listdir("processed_data"))
# print(df_final.head()[['cleaned_text', 'predicted_sentiment', 'emotions']])





# # sentiment_emoberta_roberta_safe.py

# import os
# import pandas as pd
# import torch
# from transformers import pipeline

# # ==========================
# # Device setup
# # ==========================
# device = 0 if torch.cuda.is_available() else -1
# print("🔍 Checking device...")
# if device == 0:
#     print(f"✅ CUDA Available: {torch.cuda.get_device_name(0)}")
# else:
#     print("⚡ Using CPU")

# # ==========================
# # Load Models
# # ==========================
# print("\n🚀 Loading EmoBERTa (GoEmotions fine-grained emotions)...")
# emo_model_id = "joeddav/distilbert-base-uncased-go-emotions-student"
# emo_classifier = pipeline(
#     "text-classification",
#     model=emo_model_id,
#     return_all_scores=False,  # updated for transformers warning
#     device=device
# )

# print("🚀 Loading DistilBERT (sentiment polarity)...")
# roberta_model_id = "distilbert-base-uncased-finetuned-sst-2-english"  # replaced model
# roberta_classifier = pipeline(
#     "sentiment-analysis",
#     model=roberta_model_id,
#     device=device
# )

# # ==========================
# # Load Preprocessed Data
# # ==========================
# input_file = "processed_data/all_stream_data_clean.csv"
# output_file = "processed_data/all_stream_data_advanced.csv"

# print(f"\n📂 Checking input file: {input_file}")
# if not os.path.exists(input_file):
#     raise FileNotFoundError(f"⚠️ File not found: {input_file}. Run preprocess.py first.")

# df = pd.read_csv(input_file)
# print("✅ Rows loaded:", len(df))
# print(df.head(3))

# if len(df) == 0:
#     raise ValueError("⚠️ The input CSV is empty. Please check preprocess.py output.")

# # ==========================
# # Run Inference
# # ==========================
# def analyze_text(text):
#     if not isinstance(text, str) or not text.strip():
#         return {}, {}
    
#     text = text[:512]  # truncate long text

#     # EmoBERTa emotions
#     emo_scores = emo_classifier(text)
#     if isinstance(emo_scores, list) and isinstance(emo_scores[0], dict):
#         emo_dict = {emo_scores[0]["label"]: emo_scores[0]["score"]}
#     else:
#         emo_dict = {}

#     # DistilBERT sentiment
#     sentiment = roberta_classifier(text)[0]
#     sent_dict = {sentiment["label"]: sentiment["score"]}

#     return emo_dict, sent_dict

# results = []
# for i, text in enumerate(df["cleaned_text"], 1):
#     emo_dict, sent_dict = analyze_text(text)
#     results.append((emo_dict, sent_dict))
    
#     if i % 10 == 0 or i == len(df):
#         print(f"🔍 Processed {i}/{len(df)} rows...")

# df["emotions"], df["sentiment"] = zip(*results)

# # Expand dictionary columns
# emo_df = df["emotions"].apply(pd.Series).fillna(0)
# sent_df = df["sentiment"].apply(pd.Series).fillna(0)

# # Merge everything
# df_final = pd.concat([df, emo_df, sent_df], axis=1)

# # ==========================
# # Save Output
# # ==========================
# os.makedirs("processed_data", exist_ok=True)
# df_final.to_csv(output_file, index=False, encoding="utf-8")

# print(f"\n✅ Advanced model results saved at {output_file}")
# print("📁 Files in processed_data directory:", os.listdir("processed_data"))
# print(df_final.head()[['cleaned_text', 'sentiment', 'emotions']])






# # sentiment_emoberta_roberta_safe_updated.py

# import os
# import pandas as pd
# import torch
# from transformers import pipeline

# # ==========================
# # Device setup
# # ==========================
# device = 0 if torch.cuda.is_available() else -1
# print("🔍 Checking device...")
# if device == 0:
#     print(f"✅ CUDA Available: {torch.cuda.get_device_name(0)}")
# else:
#     print("⚡ Using CPU")

# # ==========================
# # Load Models
# # ==========================
# print("\n🚀 Loading EmoBERTa (DistilBERT GoEmotions student)...")
# emo_model_id = "joeddav/distilbert-base-uncased-go-emotions-student"
# emo_classifier = pipeline(
#     "text-classification",
#     model=emo_model_id,
#     top_k=None,  # replace deprecated return_all_scores
#     device=device
# )

# print("🚀 Loading RoBERTa (sentiment analysis, safetensors)...")
# roberta_model_id = "arpanghoshal/EmoRoBERTa"  # safetensors safe
# roberta_classifier = pipeline(
#     "sentiment-analysis",
#     model=roberta_model_id,
#     device=device
# )

# # ==========================
# # Load Preprocessed Data
# # ==========================
# input_file = "processed_data/all_stream_data_clean.csv"
# output_file = "processed_data/all_stream_data_advanced.csv"

# print(f"\n📂 Checking input file: {input_file}")
# if not os.path.exists(input_file):
#     raise FileNotFoundError(f"⚠️ File not found: {input_file}. Run preprocess.py first.")

# df = pd.read_csv(input_file)
# print("✅ Rows loaded:", len(df))
# print(df.head(3))

# if len(df) == 0:
#     raise ValueError("⚠️ The input CSV is empty. Please check preprocess.py output.")

# # ==========================
# # Run Inference
# # ==========================
# def analyze_text(text):
#     if not isinstance(text, str) or not text.strip():
#         return {}, {}

#     text = text[:512]  # truncate long text

#     # EmoBERTa emotions
#     emo_scores = emo_classifier(text)[0]
#     emo_dict = {item["label"]: item["score"] for item in emo_scores}

#     # RoBERTa sentiment
#     sentiment = roberta_classifier(text)[0]
#     sent_dict = {sentiment["label"]: sentiment["score"]}

#     return emo_dict, sent_dict

# results = []
# for i, text in enumerate(df["cleaned_text"], 1):
#     emo_dict, sent_dict = analyze_text(text)
#     results.append((emo_dict, sent_dict))

#     if i % 10 == 0 or i == len(df):
#         print(f"🔍 Processed {i}/{len(df)} rows...")

# df["emotions"], df["sentiment"] = zip(*results)

# # Expand dictionary columns
# emo_df = df["emotions"].apply(pd.Series).fillna(0)
# sent_df = df["sentiment"].apply(pd.Series).fillna(0)

# # Merge everything
# df_final = pd.concat([df, emo_df, sent_df], axis=1)

# # ==========================
# # Save Output
# # ==========================
# os.makedirs("processed_data", exist_ok=True)
# df_final.to_csv(output_file, index=False, encoding="utf-8")

# print(f"\n✅ Advanced model results saved at {output_file}")
# print("📁 Files in processed_data directory:", os.listdir("processed_data"))
# print(df_final.head()[['cleaned_text', 'sentiment', 'emotions']])






# # sentiment_emoberta_roberta_safe.py

# import os
# import pandas as pd
# import torch
# from transformers import pipeline

# # ==========================
# # Device setup
# # ==========================
# device = 0 if torch.cuda.is_available() else -1
# print("🔍 Checking device...")
# if device == 0:
#     print(f"✅ CUDA Available: {torch.cuda.get_device_name(0)}")
# else:
#     print("⚡ Using CPU")

# # ==========================
# # Load Models (public, safe)
# # ==========================
# print("\n🚀 Loading EmoBERTa (GoEmotions fine-grained emotions)...")
# emo_model_id = "joeddav/distilbert-base-uncased-go-emotions-student"  # public model
# emo_classifier = pipeline(
#     "text-classification",
#     model=emo_model_id,
#     return_all_scores=False,
#     device=device
# )

# print("🚀 Loading DistilBERT (sentiment polarity)...")
# roberta_model_id = "distilbert-base-uncased-finetuned-sst-2-english"  # public sentiment model
# roberta_classifier = pipeline(
#     "sentiment-analysis",
#     model=roberta_model_id,
#     device=device
# )

# # ==========================
# # Load Preprocessed Data
# # ==========================
# input_file = "processed_data/all_stream_data_clean.csv"
# output_file = "processed_data/all_stream_data_advanced.csv"

# print(f"\n📂 Checking input file: {input_file}")
# if not os.path.exists(input_file):
#     raise FileNotFoundError(f"⚠️ File not found: {input_file}. Run preprocess.py first.")

# df = pd.read_csv(input_file)
# print("✅ Rows loaded:", len(df))
# print(df.head(3))

# if len(df) == 0:
#     raise ValueError("⚠️ The input CSV is empty. Please check preprocess.py output.")

# # ==========================
# # Run Inference
# # ==========================
# def analyze_text(text):
#     if not isinstance(text, str) or not text.strip():
#         return {}, {}

#     text = text[:512]  # truncate long text

#     # EmoBERTa emotions
#     emo_scores = emo_classifier(text)
#     if isinstance(emo_scores, list) and isinstance(emo_scores[0], dict):
#         emo_dict = {emo_scores[0]["label"]: emo_scores[0]["score"]}
#     else:
#         emo_dict = {}

#     # DistilBERT sentiment
#     sentiment = roberta_classifier(text)[0]
#     sent_dict = {sentiment["label"]: sentiment["score"]}

#     return emo_dict, sent_dict

# results = []
# for i, text in enumerate(df["cleaned_text"], 1):
#     emo_dict, sent_dict = analyze_text(text)
#     results.append((emo_dict, sent_dict))

#     if i % 10 == 0 or i == len(df):
#         print(f"🔍 Processed {i}/{len(df)} rows...")

# df["emotions"], df["sentiment"] = zip(*results)

# # Expand dictionary columns
# emo_df = df["emotions"].apply(pd.Series).fillna(0)
# sent_df = df["sentiment"].apply(pd.Series).fillna(0)

# # Merge everything
# df_final = pd.concat([df, emo_df, sent_df], axis=1)

# # ==========================
# # Save Output
# # ==========================
# os.makedirs("processed_data", exist_ok=True)
# df_final.to_csv(output_file, index=False, encoding="utf-8")

# print(f"\n✅ Advanced model results saved at {output_file}")
# print("📁 Files in processed_data directory:", os.listdir("processed_data"))
# print(df_final.head()[['cleaned_text', 'sentiment', 'emotions']])





# import os
# import pandas as pd
# import torch
# from transformers import pipeline
# from tqdm import tqdm

# # ==========================
# # Device setup
# # ==========================
# device = 0 if torch.cuda.is_available() else -1
# print("🔍 Checking device...")
# if device == 0:
#     print(f"✅ CUDA Available: {torch.cuda.get_device_name(0)}")
# else:
#     print("⚡ Using CPU")

# # ==========================
# # Load Models
# # ==========================
# print("\n🚀 Loading EmoBERTa (GoEmotions fine-grained emotions)...")
# emo_model_id = "joeddav/distilbert-base-uncased-go-emotions-student"
# emo_classifier = pipeline(
#     "text-classification",
#     model=emo_model_id,
#     return_all_scores=True,  # get full emotion distribution
#     device=device
# )

# print("🚀 Loading DistilBERT (sentiment polarity)...")
# roberta_model_id = "distilbert-base-uncased-finetuned-sst-2-english"
# roberta_classifier = pipeline(
#     "sentiment-analysis",
#     model=roberta_model_id,
#     device=device
# )

# # ==========================
# # Load Data
# # ==========================
# input_file = "processed_data/all_stream_data_clean.csv"
# output_file = "processed_data/all_stream_data_advanced.csv"

# if not os.path.exists(input_file):
#     raise FileNotFoundError(f"⚠️ File not found: {input_file}")

# df = pd.read_csv(input_file)
# print(f"✅ Loaded {len(df)} rows")
# if len(df) == 0:
#     raise ValueError("⚠️ Input CSV is empty")

# # ==========================
# # Advanced Inference
# # ==========================
# def analyze_text(text):
#     if not isinstance(text, str) or not text.strip():
#         return {}, {}

#     text = text[:512]  # truncate to avoid overflow

#     # Emotions
#     emo_scores = emo_classifier(text)
#     emo_dict = {item["label"]: item["score"] for item in emo_scores} if emo_scores else {}

#     # Sentiment
#     sentiment = roberta_classifier(text)[0]
#     sent_dict = {sentiment["label"]: sentiment["score"]}

#     return emo_dict, sent_dict

# # Use tqdm for a progress bar
# results = []
# for text in tqdm(df["cleaned_text"], desc="Processing texts"):
#     emo_dict, sent_dict = analyze_text(text)
#     results.append((emo_dict, sent_dict))

# df["emotions"], df["sentiment"] = zip(*results)

# # Expand dictionaries to columns
# emo_df = pd.json_normalize(df["emotions"]).fillna(0)
# sent_df = pd.json_normalize(df["sentiment"]).fillna(0)

# df_final = pd.concat([df, emo_df, sent_df], axis=1)

# # ==========================
# # Save Output
# # ==========================
# os.makedirs("processed_data", exist_ok=True)
# df_final.to_csv(output_file, index=False, encoding="utf-8")

# print(f"\n✅ Advanced model results saved at {output_file}")
# print(df_final.head()[['cleaned_text', 'sentiment', 'emotions']])








import os
import pandas as pd
import torch
from transformers import pipeline
from tqdm import tqdm

def run_sentiment(input_csv="processed_data/all_stream_data_clean.csv",
                  output_csv="processed_data/all_stream_data_advanced.csv"):
    # Device setup
    device = 0 if torch.cuda.is_available() else -1
    print("🔍 Checking device...")
    if device == 0:
        print(f"✅ CUDA Available: {torch.cuda.get_device_name(0)}")
    else:
        print("⚡ Using CPU")

    # Load Models
    print("\n🚀 Loading EmoBERTa (GoEmotions fine-grained emotions)...")
    emo_model_id = "joeddav/distilbert-base-uncased-go-emotions-student"
    emo_classifier = pipeline("text-classification", model=emo_model_id, return_all_scores=True, device=device)

    print("🚀 Loading DistilBERT (sentiment polarity)...")
    roberta_model_id = "distilbert-base-uncased-finetuned-sst-2-english"
    roberta_classifier = pipeline("sentiment-analysis", model=roberta_model_id, device=device)

    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"⚠️ File not found: {input_csv}")

    df = pd.read_csv(input_csv)
    if len(df) == 0:
        raise ValueError("⚠️ Input CSV is empty")

    print(f"✅ Loaded {len(df)} rows for analysis")

    # Inference
    results = []
    for text in tqdm(df["cleaned_text"], desc="Analyzing"):
        if not isinstance(text, str) or not text.strip():
            results.append(({}, {}))
            continue

        text = text[:512]
        emo_scores = emo_classifier(text)[0]
        emo_dict = {item["label"]: item["score"] for item in emo_scores}
        sentiment = roberta_classifier(text)[0]
        sent_dict = {sentiment["label"]: sentiment["score"]}
        results.append((emo_dict, sent_dict))

    df["emotions"], df["sentiment"] = zip(*results)

    # Expand JSON into columns
    emo_df = pd.json_normalize(df["emotions"]).fillna(0)
    sent_df = pd.json_normalize(df["sentiment"]).fillna(0)
    df_final = pd.concat([df, emo_df, sent_df], axis=1)

    os.makedirs("processed_data", exist_ok=True)
    df_final.to_csv(output_csv, index=False, encoding="utf-8")

    print(f"\n✅ Advanced model results saved -> {output_csv}")
    print(df_final.head()[['cleaned_text', 'sentiment', 'emotions']])
    return df_final

if __name__ == "__main__":
    run_sentiment()





