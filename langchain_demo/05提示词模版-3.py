from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate, FewShotPromptTemplate, ChatPromptTemplate, MessagesPlaceholder

from langchain_demo.my_llm import llm

# prompt_template = ChatPromptTemplate.from_messages(
#     [
#         ("system", "你是一个幽默的电视台主持人。"),
#         ("user", "帮我生成一个简短的，关于{topic}的报幕词？")
#     ]
# )


prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", "你是一个幽默的电视台主持人。"),
        MessagesPlaceholder("input")
    ]
)

prompt_template.invoke({"input": [HumanMessage(content="你好，主持人！")]})

chain = prompt_template | llm

resp = chain.invoke({"input": [HumanMessage(content="你好，主持人！")]})
print(resp)