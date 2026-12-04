from dotenv import load_dotenv
from google import genai
import numpy as np

load_dotenv()
client = genai.Client()

sentences = [
    "The patient had a heart attack",
    "Myocardial infarction occurred in the patient",
    "The patient's heart stopped suddenly",
    "I love eating pizza with cheese",
    "Burgers and fries are my favourite food",
    "The dog is sleeping on the sofa",
    "A cat is napping on the couch",
]

# 1. Turn every sentence into an embedding (a list of 3,072 numbers)
result = client.models.embed_content(model="gemini-embedding-001", contents=sentences)
vectors = np.array([e.values for e in result.embeddings])
print("Shape:", vectors.shape)          # (7 sentences, 3072 numbers each)
print("First 5 numbers of sentence 1:", vectors[0][:5])

# 2. Cosine similarity: make every arrow length 1, then multiply
vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
similarity = vectors @ vectors.T        # 7 x 7 table of scores

# 3. For each sentence, show its most similar other sentence
for i, s in enumerate(sentences):
    scores = similarity[i].copy()
    scores[i] = -1                       # ignore itself
    best = scores.argmax()
    print(f"\n'{s}'\n   most similar → '{sentences[best]}'  (score {scores[best]:.2f})")