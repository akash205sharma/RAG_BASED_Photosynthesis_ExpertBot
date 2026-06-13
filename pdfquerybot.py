from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from  langchain_text_splitters import CharacterTextSplitter
# from langchain_core.vectorstores import InMemoryVectorStore
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
import streamlit as st
import dotenv
dotenv.load_dotenv()

model = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash",temperature=0.7)
embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001", dimensions=32)


loader = PyPDFLoader('Photosynthesis.pdf')
docs = loader.load()

# print(len(docs))
# print(docs[0].page_content)
# print(docs[1].metadata)

splitter = CharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=0,
    separator=''
)

chunks = splitter.split_documents(docs)

# print(type(chunks))
# print(f"Number of chunks: {len(chunks)}")
# print(chunks)


# vector_store = InMemoryVectorStore.from_documents(docs, embedding=embedding_model)
vectorstore = FAISS.from_documents(documents=chunks, embedding=embedding_model)

# print(vectorstore.index_to_docstore_id)

retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 5})


# question = "What is photosynthesis?"

# unrelated_question = "what is the git command to create a new branch?"

# retrieved_docs = retriever.invoke(question)

# print(retrieved_docs)

# print("Retrieved documents for the question:")
# for doc in retrieved_docs:
#     print(doc.page_content)
#     print("--------------------------------------------------")

# context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)

prompt = PromptTemplate(
    template="""
      You are a helpful assistant.
      Answer ONLY from the provided docs context.
      If the context is insufficient, just say you don't know.

      {context}
      Question: {question}
    """,
    input_variables = ['context', 'question']
)


# final_prompt = prompt.invoke({"context": context_text, "question": question})

# answer = model.invoke(final_prompt)

# print(answer.content)





############################################################

# using chains to make above process simpler

from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser


def format_docs(retrieved_docs):
  context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
  return context_text

parallel_chain = RunnableParallel({
    'context': retriever | RunnableLambda(format_docs),
    'question': RunnablePassthrough()
})

# parallel_chain.invoke(question)

parser = StrOutputParser()

main_chain = parallel_chain | prompt | model | parser



######### UI #############

st.header("RAG Based Photosynthesis Expert")
question = st.text_input("Ask a question about photosynthesis:")



if st.button('Ask'):
    result = main_chain.invoke(question)
    print(result)
    st.write(result)


