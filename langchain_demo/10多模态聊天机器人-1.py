from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableWithMessageHistory

from langchain_demo.my_llm import llm

# 提示词模版
prompt = ChatPromptTemplate.from_messages([
    ('system', '你是一个乐于助人的助手。尽你所能回答所有问题。提供聊天历史包含你与对话用户的相关信息'),
    MessagesPlaceholder(variable_name='chat_history', optional=True),
    ('human', '{input}')
])

chain = prompt | llm


# 存储聊天记录：（内存，关系型数据库或者redis数据库）
store = {}  # 用来保存历史聊天消息，key：会话ID  session_id

def get_session_history(session_id):
    """从内存中历史消息列表中 返回当前会话的所有聊天记录"""
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]


# langchain所有消息类型：SystemMessage， HumanMessage， AIMessage， ToolMessage

# 3. 创建带历史记录功能的处理链

chain_with_message_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key='input',
    history_messages_key='chat_history',
)

result1 = chain_with_message_history.invoke({'input': '你好，我是大玲'}, config={"configurable": {"session_id": "user123"}})
print(result1)

result2 = chain_with_message_history.invoke({'input': '你好，我的名字叫什么？'}, config={"configurable": {"session_id": "user123"}})
print(result2)
