# test_labse.py

from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="../models/LaBSE"   # go up from /scripts to /models
)

# Test English + Urdu
texts = [
    "The Senate is the upper house of the Parliament of Pakistan.",
    "سینیٹ پاکستان کی پارلیمنٹ کا ایوان بالا ہے۔"
]

for text in texts:
    vector = embeddings.embed_query(text)
    print(f"\nText: {text}")
    print(f"Vector length: {len(vector)}")
    print(f"First 5 dims: {vector[:5]}")
