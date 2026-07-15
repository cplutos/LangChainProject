from langchain_openai import ChatOpenAI
from env_utils import OPENAI_API_KEY, OPENAI_BASE_URL, LOCAL_BASE_URL
from langchain_demo.my_llm import llm

# openai大模型
# llm = ChatOpenAI(
#     model_name="gpt-4o-mini",
#     temperature=0.8,
#     openai_api_key=OPENAI_API_KEY,
#     openai_api_base=OPENAI_BASE_URL,
# )

# claude大模型
# llm = ChatOpenAI(
#     model_name="claude-sonnet-4-20250514",
#     temperature=0.8,
#     openai_api_key=OPENAI_API_KEY,
#     openai_api_base=OPENAI_BASE_URL,
# )


# 本地私有化部署的大模型

# llm = ChatOpenAI(
#     model='ds=qwen3-8b',
#     temperature=0.8,
#     api_key='xx',
#     base_url=LOCAL_BASE_URL,
#     extra_body={'chat_template_kwargs':{'enable_thinking': False}}
# )
#
#
# llm = ChatOpenAI(
#     model='qwen3-8b',
#     temperature=0.8,
#     api_key='xx',
#     base_url=LOCAL_BASE_URL,
#     extra_body={'chat_template_kwargs':{'enable_thinking': False}}
# )

message = [
    ('system', '你是一个智能助手。'),
    ('human', '请介绍一下什么是深度学习？')
]

resp = llm.invoke(message)

print(resp)