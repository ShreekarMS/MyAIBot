import os
from openai import OpenAI
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter

load_dotenv()
token = os.getenv("GITHUB_TOKEN")
if not token:
    raise ValueError("Please set GITHUB_TOKEN in environment variables")

client = OpenAI(
    base_url="https://models.github.ai/inference",
    api_key=token,
)


class GitHubEmbeddings(OpenAIEmbeddings):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.client = client  # use GitHub proxy
        self.model = "openai/text-embedding-3-small"

    def embed_documents(self, texts):
        """Override to call GitHub API instead of OpenAI directly."""
        embeddings = []
        for text in texts:
            response = self.client.embeddings.create(
                model=self.model,
                input=text,
            )
            embeddings.append(response.data[0].embedding)
        return embeddings

    def embed_query(self, text):
        response = self.client.embeddings.create(
            model=self.model,
            input=text,
        )
        return response.data[0].embedding

# Small test query
response = client.chat.completions.create(
    model="openai/gpt-4.1",
    messages=[{"role": "user", "content": "Whats the capital of India?!"}]
)

print(" Connection successful!")
print("Response:", response.choices[0].message.content)