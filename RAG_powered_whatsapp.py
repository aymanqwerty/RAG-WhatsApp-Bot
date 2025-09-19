import requests
from flask import Flask, request
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFaceEmbeddings
from prompts import prompt1, prompt2, prompt3, prompt4, prompt5
from langchain_core.output_parsers import StrOutputParser
from langchain_community.utilities import SQLDatabase
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
import os

load_dotenv()

app = Flask(__name__)

load_dotenv()
VERIFY_TOKEN = os.getenv("VERIFY_TOKEN")
ACCESS_TOKEN = os.getenv("ACCESS_TOKEN")
PHONE_NUMBER_ID = os.getenv("PHONE_NUMBER_ID")

if not (VERIFY_TOKEN and ACCESS_TOKEN and PHONE_NUMBER_ID):
    raise RuntimeError("Missing one of VERIFY_TOKEN, ACCESS_TOKEN, PHONE_NUMBER_ID")

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation"
)
model = ChatHuggingFace(llm= llm)

parser = StrOutputParser()


db_uri = "mysql+pymysql://root:(Password)@127.0.0.1:3306/(Database Name)"
db = SQLDatabase.from_uri(db_uri)
schema_info = db.get_table_info()

loader = DirectoryLoader(
    path= "/Knowledge_Base",
    glob= "*.pdf",
    loader_cls=PyPDFLoader
)
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size= 500,
    chunk_overlap= 50
)

pdf_chunks = splitter.split_documents(docs)

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vector_store = FAISS.from_documents(pdf_chunks, embedding_model)



# Verify webhook
@app.route("/webhook", methods=["GET"])
def verify():
    mode = request.args.get("hub.mode")
    token = request.args.get("hub.verify_token")
    challenge = request.args.get("hub.challenge")

    if mode == "subscribe" and token == VERIFY_TOKEN:
        return challenge 
    return "Verification failed", 403

#  Receive messages
@app.route("/webhook", methods=["POST"])
def webhook():
    data = request.get_json()
    print("Incoming:", data)

    if "messages" in data["entry"][0]["changes"][0]["value"]:
        message = data["entry"][0]["changes"][0]["value"]["messages"][0]
        from_number = message["from"]  # user WhatsApp number
        user_text = message["text"]["body"]

        reply_text = ""
        
        # Prepare Reply
        classifier_chain = prompt1 | model | parser
        decision = classifier_chain.invoke({"question": user_text})
        
        if decision == "database":
            sql_chain = prompt3 | model | parser
            query = sql_chain.invoke({"schema": schema_info, "question":user_text})

            def safe_sql(query: str) -> bool:
                allowed = query.strip().lower().startswith("select")
                return allowed and all(x not in query.lower() for x in ["drop", "delete", "update", "insert", "alter"])

            if safe_sql(query):
                sql_result = db.run(query)

                if sql_result:
                    chain = prompt4 | model | parser
                    result = chain.invoke({"schema": schema_info, "question": user_text, "query": query, "response": sql_result})
                    reply_text = result
                else:
                    chain = prompt5 | model | parser
                    reply_text = chain.invoke({"question": user_text})
            else:
                reply_text = "Sorry, I cannot run this query."


        
        elif decision == "documents":
            retrieved_docs = vector_store.similarity_search_with_score(user_text, k=2)
            relevant_docs = [doc for doc, score in retrieved_docs if score < 0.75]
            details = "\n\n".join(doc.page_content for doc in relevant_docs) if relevant_docs else ""

            if details:
                chain = prompt2 | model | parser
                reply_text = chain.invoke({"context": details,"question": user_text})
            else:
                chain = prompt5 | model | parser
                reply_text = chain.invoke({"question": user_text})

        else:
            chain = prompt5 | model | parser
            reply_text = chain.invoke({"question": user_text})

        reply_text = str(reply_text)
        if not reply_text.strip():
            reply_text = "Sorry, I couldn't generate a proper response. Can you rephrase your question?"

        url = f"https://graph.facebook.com/v21.0/{PHONE_NUMBER_ID}/messages"
        headers = {
            "Authorization": f"Bearer {ACCESS_TOKEN}",
            "Content-Type": "application/json"
        }
        body = {
            "messaging_product": "whatsapp",
            "to": from_number,
            "type": "text",
            "text": {"body": reply_text}
        }

        response = requests.post(url, headers=headers, json=body)
        print("WhatsApp API response:", response.status_code, response.text)

    return "ok", 200

if __name__ == "__main__":
    app.run(port=5000, debug=True, use_reloader=False)
