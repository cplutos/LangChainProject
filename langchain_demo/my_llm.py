from langchain_openai import ChatOpenAI
from env_utils import OPENAI_API_KEY, OPENAI_BASE_URL, LOCAL_BASE_URL

# openai大模型
llm = ChatOpenAI(
    model_name="qwen3-8b",
    temperature=0.8,
    openai_api_key=OPENAI_API_KEY,
    openai_api_base=OPENAI_BASE_URL,
)

# claude大模型
# llm = ChatOpenAI(
#     model_name="claude-sonnet-4-20250514",
#     temperature=0.8,
#     openai_api_key=OPENAI_API_KEY,
#     openai_api_base=OPENAI_BASE_URL,
# )


# 本地私有化部署的大模型

# llm = ChatOpenAI(
#     model='ds-qwen3-8b',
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

multiModal_llm = ChatOpenAI(  # 多模态大模型
    model='qwen-omni-3b',
    api_key='xx',
    base_url=LOCAL_BASE_URL,
)