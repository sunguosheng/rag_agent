import os
from rag import build_vectorstore
from agent import SimpleAgent

os.environ["OPENAI_API_KEY"] = "your-api-key"

def main():
    print("🔄 构建向量数据库...")
    db = build_vectorstore()

    agent = SimpleAgent(db)

    print("✅ RAG Agent 已启动（输入 exit 退出）")

    while True:
        query = input("\n你：")
        if query == "exit":
            break

        answer = agent.run(query)
        print("\nAI：", answer)

if __name__ == "__main__":
    main()
