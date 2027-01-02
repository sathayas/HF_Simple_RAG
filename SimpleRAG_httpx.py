import ollama
import httpx
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


# Models for vector database
OLLAMA_EMBED = 'http://localhost:11434/api/embed'
OLLAMA_CHAT = 'http://localhost:11434/api/chat'
EMBEDDING_MODEL = 'nomic-embed-text:latest'
LANGUAGE_MODEL = 'llama3.2:latest'
#LANGUAGE_MODEL = 'gemma4:26b'


# Loading the dataset
dataset = []
with open('cat-facts.txt', 'r') as file:
   dataset = file.readlines()
   print(f'Loaded {len(dataset)} entries')


# Calling embedding model via httpx
res = httpx.post(
    OLLAMA_EMBED,
    json={'model': EMBEDDING_MODEL, 'input': dataset},
    timeout=60,
)
embedding = np.array(res.json()['embeddings'])


# Each element in the VECTOR_DB will be a tuple (chunk, embedding)
# The embedding is a list of floats, for example: [0.1, 0.04, -0.34, 0.21, ...]
VECTOR_DB = [(chunk, vec.tolist()) for chunk, vec in zip(dataset, embedding)]


# the retrieval function
def retrieve(query, top_n=3):
  # Let's embed the query into vector space
  q_res = httpx.post(
                      OLLAMA_EMBED,
                      json={"model": EMBEDDING_MODEL, "input": query},
                      timeout=60,
                    )
  query_embedding = q_res.json()['embeddings'][0]
  # temporary list to store (chunk, similarity) pairs
  similarities = []
  for chunk, embedding in VECTOR_DB:
    similarity = cosine_similarity(np.array([query_embedding]), np.array([embedding]))[0][0]
    similarities.append((chunk, similarity))
  # sort by similarity in descending order, because higher similarity means more relevant chunks
  similarities.sort(key=lambda x: x[1], reverse=True)
  # finally, return the top N most relevant chunks
  return similarities[:top_n]


# retrieving knowledge from the vector db
input_query = input('Ask me a question: ')
retrieved_knowledge = retrieve(input_query)

# let's check what knowledge had been retrieved
print('Retrieved knowledge:')
for chunk, similarity in retrieved_knowledge:
  print(f' - (similarity: {similarity:.2f}) {chunk}')

# now here is the instruction prompot
instruction_prompt = f'''You are a helpful chatbot.
Use only the following pieces of context to answer the question. Don't make up any new information:
{'\n'.join([f' - {chunk}' for chunk, similarity in retrieved_knowledge])}
'''

# Generate the answer through a chat model
chat_res = httpx.post(
                      OLLAMA_CHAT,
                      json={
                            'model': LANGUAGE_MODEL,
                            'messages': [{'role': 'system', 'content': instruction_prompt},
                                         {"role": "user", "content": input_query}],
                            'stream': False,
                            'options': {"temperature": 0.1},
                            },
                      timeout=120,
                      )
answer = chat_res.json()['message']['content']
print(f'Chatbot response: {answer}')

