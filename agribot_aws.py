import os
import logging
from langchain.docstore.document import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# --- keys---
BOT_TOKEN = "8330509280:AAGwz5-Vt2ASwpJxkEGMSUYoeB_VYbSXxHg"

logging.basicConfig(level=logging.INFO)

FILE_TYPE = "folder"

# --- loading or create vectors ---
def get_vector_store():
    persist_directory = f"faiss_index_{FILE_TYPE}"

    if os.path.exists(persist_directory):
        embeddings = HuggingFaceEmbeddings(model_name="intfloat/multilingual-e5-large")
        vector_store = FAISS.load_local(
            persist_directory, embeddings, allow_dangerous_deserialization=True
        )
        return vector_store
    else:
        try:
            folder_path = "transcribe"
            documents = []

            for file_name in os.listdir(folder_path):
                if file_name.endswith(".txt"):
                    file_path = os.path.join(folder_path, file_name)
                    with open(file_path, "r", encoding="utf-8-sig") as f:
                        text = f.read().strip()
                        documents.append(Document(page_content=text, metadata={"source": file_name}))

            embeddings = HuggingFaceEmbeddings(model_name="intfloat/multilingual-e5-large")
            vector_store = FAISS.from_documents(documents, embeddings)
            vector_store.save_local(persist_directory)
            return vector_store

        except Exception as e:
            print(f"Error while processing folder: {e}")
            raise e

# --- إعداد LLM (Qwen-4B) ---
def get_LLM():
    MODEL_NAME = "Qwen/Qwen2-4B-Instruct"  # أو Qwen/Qwen3-4B-Instruct
    print(f"⬇️ Downloading/Loading model {MODEL_NAME} ...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto"
    )

    template = """
    أنت مساعد ذكاء اصطناعي خبير في الزراعة في لبنان.  
مهمتك التحقق مما إذا كانت الإجابة المقترحة مرتبطة فعلاً بالسؤال.  

- إذا كانت مرتبطة: صحّح الأخطاء الإملائية فيها وأعد كتابتها بالعربية بطريقة منظمة ومرتبة من دون أي مقدمات أو شروحات إضافية.  
- إذا لم تكن مرتبطة: قل بصدق "❌ ما عندي جواب مناسب".

سجل المحادثة:
{history}

السؤال:
{question}

الإجابة المقترحة من قاعدة المعرفة:
{rag_answer}

الجواب النهائي:
    """
    prompt = ChatPromptTemplate.from_template(template)

    return prompt, tokenizer, model

# --- RAG + توليد جواب ---
def rag_answer_with_llm(query, retriever, prompt_template, tokenizer, model, chat_history=None):
    if chat_history is None:
        chat_history = []

    docs = retriever.get_relevant_documents(query)

    if not docs:
        return "❌ ما لقيت أي معلومة بهالموضوع."

    rag_answer = docs[0].page_content

    history_text = "\n".join([f"سؤال: {q}\nإجابة: {a}" for q, a in chat_history])

    final_prompt = prompt_template.format(
        question=query,
        rag_answer=rag_answer,
        history=history_text
    )

    inputs = tokenizer(final_prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=512)
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    return response

# --- Telegram Bot ---
chat_histories = {}

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("👋 أهلا! اسألني أي سؤال عن الزراعة في لبنان 🌾")

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.message.from_user.id
    query = update.message.text

    if user_id not in chat_histories:
        chat_histories[user_id] = []

    response = rag_answer_with_llm(query, retriever, prompt, tokenizer, model, chat_histories[user_id])

    chat_histories[user_id].append((query, response))
    await update.message.reply_text(response)

# --- Main ---
def main():
    global retriever, prompt, tokenizer, model
    vector_store = get_vector_store()
    retriever = vector_store.as_retriever(search_kwargs={"k": 1})
    prompt, tokenizer, model = get_LLM()

    app = Application.builder().token(BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    print("🤖 Bot is running...")
    app.run_polling()

if __name__ == "__main__":
    main()
