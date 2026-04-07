import os
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage
from tools import search_flights, search_hotels, calculate_budget
from dotenv import load_dotenv

load_dotenv()

# 1. Đọc System Prompt
try:
    with open("system_prompt.txt", "r", encoding="utf-8") as f:
        SYSTEM_PROMPT = f.read()
except FileNotFoundError:
    SYSTEM_PROMPT = "Bạn là trợ lý du lịch TravelBuddy."

# 2. Khai báo State
class AgentState(TypedDict):
    # add_messages giúp cộng dồn lịch sử hội thoại thay vì ghi đè
    messages: Annotated[list, add_messages]

# 3. Khởi tạo LLM và Tools
tools_list = [search_flights, search_hotels, calculate_budget]
llm = ChatOpenAI(model="gpt-4o-mini")
llm_with_tools = llm.bind_tools(tools_list)

# 4. Agent Node
def agent_node(state: AgentState):
    messages = state["messages"]
    # Nếu chưa có SystemMessage, chèn vào đầu
    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
    
    response = llm_with_tools.invoke(messages)
    
    # === LOGGING ===
    if response.tool_calls:
        for tc in response.tool_calls:
            print(f">>> Gọi tool: {tc['name']}({tc['args']})")
    else:
        print(">>> Trả lời trực tiếp")
        
    return {"messages": [response]}

# 5. Xây dựng Graph
builder = StateGraph(AgentState)

# Thêm các Node
builder.add_node("agent", agent_node)
tool_node = ToolNode(tools_list)
builder.add_node("tools", tool_node)

# Khai báo Edges
builder.add_edge(START, "agent")
# Nếu agent gọi tool -> chuyển sang node tools, nếu không -> kết thúc
builder.add_conditional_edges("agent", tools_condition)
# Sau khi tool chạy xong -> quay lại agent để tổng hợp kết quả
builder.add_edge("tools", "agent")

graph = builder.compile()

# 6. Chat loop
if __name__ == "__main__":
    print("=" * 60)
    print("TRAVELBUDDY - TRỢ LÝ DU LỊCH THÔNG MINH (LANGGRAPH)")
    print("      Gõ 'quit', 'exit' hoặc 'q' để thoát")
    print("=" * 60)
    
    while True:
        try:
            user_input = input("\nBạn: ").strip()
            if user_input.lower() in ["quit", "exit", "q"]:
                print("Tạm biệt!")
                break
            
            if not user_input:
                continue
                
            print("\nTravelBuddy đang suy nghĩ...")
            # Chạy graph với tin nhắn từ người dùng
            result = graph.invoke({"messages": [("human", user_input)]})
            
            # Lấy tin nhắn cuối cùng trong state (câu trả lời của AI)
            final_message = result["messages"][-1]
            print(f"\nTravelBuddy: {final_message.content}")
            
        except Exception as e:
            print(f"\n[Lỗi]: {e}")
            print("Đảm bảo bạn đã cấu hình OPENAI_API_KEY trong file .env")
