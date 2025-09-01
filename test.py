from langchain_google_genai import GoogleGenerativeAIEmbeddings
import os
import asyncio

# Make sure your API key is set here or in env variables
os.environ["GOOGLE_API_KEY"] = "AIzaSyAHbBp9r-icVj12T4P0IV-xRjEqUUgh-no"

try:
    asyncio.get_running_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())

embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

texts = ["Hello world", "This is a test"]

print(embeddings.embed_documents(texts))
