import streamlit as st
from PyPDF2 import PdfReader
from dotenv import load_dotenv
import os
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain.vectorstores import FAISS
from openai import OpenAI
from langchain.chains.question_answering import load_qa_chain


###############################Setting GitHub OpenAI Proxy#################################
load_dotenv()
token = os.getenv("GITHUB_TOKEN")
if not token:
    raise ValueError("Please set GITHUB_TOKEN in environment variables")

client = OpenAI(
    base_url="https://models.github.ai/inference",
    api_key=token,
)


class GitHubEmbeddings:
    def __init__(self, model="openai/text-embedding-3-small", token_env="GITHUB_TOKEN"):
        self.client = OpenAI(
            base_url="https://models.github.ai/inference",
            api_key=token,
        )
        self.model = model

    def embed_documents(self, texts):
        resp = self.client.embeddings.create(model=self.model, input=texts)
        return [d.embedding for d in resp.data]

    def embed_query(self, text):
        resp = self.client.embeddings.create(model=self.model, input=text)
        return resp.data[0].embedding
    
    
    def __call__(self, text):
        """Make class callable — LangChain expects this for FAISS queries."""
        return self.embed_query(text)
#####################################################
    
st.header("Shreekar Chat Bot")

with st.sidebar:
    st.title("Document Upload Section")
    file = st.file_uploader("Upload a pdf file",type="pdf")


if file is not None:
    pdf_reader = PdfReader(file)
    text = ""
    for page in pdf_reader.pages:
        text+=page.extract_text()
    
    texts_splitter = RecursiveCharacterTextSplitter(
        separators = "\n",
        chunk_size=1000,
        chunk_overlap =10,
        length_function = len
    )

    chunks= texts_splitter.split_text(text)
    embeddings = GitHubEmbeddings()

    # embeddings = OpenAIEmbeddings(openai_api_key=OPEN_API_KEY)   
    vector_store=FAISS.from_texts(chunks,embeddings)

    user_que = st.text_input("Ask your question here")
    if(user_que):
        similarity = vector_store.similarity_search(user_que)

        # st.write(similarity)
        llm = ChatOpenAI(
            openai_api_key=token,         # use GitHub token
            openai_api_base="https://models.github.ai/inference",
            temperature=0,
            max_tokens=1000,
            model_name = "openai/gpt-4.1"
        )
        chain = load_qa_chain(llm,chain_type="stuff")
        response = chain.run(input_documents= similarity, question=user_que)
        st.write(response)
