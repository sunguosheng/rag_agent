from langchain.chat_models import ChatOpenAI
from rag import retrieve

class SimpleAgent:
    def __init__(self, db):
        self.db = db
        self.llm = ChatOpenAI(temperature=0)

    def think(self, query):
        if "什么" in query or "介绍" in query:
            return "search"
        return "direct"

    def run(self, query):
        action = self.think(query)

        if action == "search":
            docs = retrieve(self.db, query)
            context = "\n".join([d.page_content for d in docs])

            prompt = f"""
你是一个智能助手，请基于以下知识回答问题：

知识：
{context}

问题：
{query}
"""
        else:
            prompt = query

        response = self.llm.predict(prompt)
        return response
