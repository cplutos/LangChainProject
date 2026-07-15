from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, \
    FewShotChatMessagePromptTemplate

from langchain_demo.my_llm import llm

# ICL:
#  2 🦜 9 的结果是多少？

examples = [
    {'input': '2 🦜 2', 'output': '4'},
    {"input": "2 🦜 3", "output": "6"},
]

# 单个用户输入和ai回复的模版
base_prompt = ChatPromptTemplate.from_messages(
    [
        ('human', '{input}'),
        ('ai', '{output}')
    ]
)

# 包含示例的提示词模版
few_shot_prompt = FewShotChatMessagePromptTemplate(
    examples=examples,
    example_prompt=base_prompt,
)

final_template = ChatPromptTemplate.from_messages(
    [
        ('system', "你是智能机器人AI助手！"),
        few_shot_prompt,
        MessagesPlaceholder("msgs")
    ]
)

# chain = final_template | llm
chain = final_template | llm | StrOutputParser()
# print(chain.invoke({"msgs": [HumanMessage(content='2 🦜 9 的结果是多少？')]}))
resp = chain.invoke({"msgs": [HumanMessage(content="中国最后一个皇帝是谁？")]})
print(resp)