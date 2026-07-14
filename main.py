# =============================================================================
# main.py —— 程序入口，交互式对话循环
# =============================================================================
# 这是用户直接运行的文件，负责：
#   1. 初始化对话上下文（注入 SYSTEM_PROMPT）
#   2. 提供交互式命令行循环（input → chat → 追加历史 → 循环）
#   3. 维护完整的多轮对话历史
#
# =============================================================================
# 启动方式：
#     python main.py
#   或在 IDE 中直接运行此文件
# =============================================================================
#
# =============================================================================
# 完整运行流程（站在用户视角）：
# =============================================================================
#
#  终端输出                   程序内部
#  ────────                   ────────
#                             
#  shark：                    [等待用户输入]
#  shark：你好                 user_input = "你好"
#                             messages.append({"role":"user","content":"你好"})
#                             
#  ds：                       [调用 llm.chat(messages)]
#  ds：你好！有什么可以帮...     │→ DeepSeek API 流式返回文字
#  ds：                       │→ chat() 返回完整 answer
#                             messages.append({"role":"assistant","content":answer})
#                             
#  shark：                    [等待下一轮输入...]
#  
#  shark：看一下微博热搜       user_input = "看一下微博热搜"
#                             messages.append({"role":"user",...})
#                             
#  ds：                       [调用 llm.chat(messages)]
#                             │→ DeepSeek 返回 tool_call: get_weibo_hot
#                             │→ 执行 get_weibo_hot()
#                             │→ 结果喂回模型
#  ds：当前热搜：1. xxx...     │→ 模型根据热搜数据生成回答（流式）
#                             messages.append({"role":"assistant","content":answer})
#
#  shark：exit                break → 退出循环，程序结束
#
# =============================================================================
# 关键设计：
#   - messages 列表在循环外定义，持久保存，实现多轮对话记忆
#   - 每次 chat() 返回后手动追加 assistant 消息到 messages，
#     因为 chat() 内部只负责流式输出，不修改外部 messages
#   - 后续调用 chat() 时传入的是完整的 messages（含历史），
#     模型因此能"记住"之前说了什么
# =============================================================================

from llm import chat
from config import SYSTEM_PROMPT
import os


# =============================================================================
# 启动欢迎界面 —— 打印方框显示欢迎语和当前目录
# =============================================================================

def print_welcome_box():
    """
    在终端打印一个带边框的欢迎信息，包含：
      - 欢迎语 "欢迎使用 Shark"
      - 当前工作目录路径
    方框宽度根据内容自动调整。
    """
    welcome_text = "欢迎使用 Shark"
    dir_label = "当前目录"
    cwd = os.getcwd()
    dir_text = f"{dir_label}: {cwd}"

    # 计算方框宽度：取两行文字中较长者，加上左右内边距
    padding = 4  # 左右各 2 个空格
    box_width = max(len(welcome_text), len(dir_text)) + padding

    # 文字居中或左对齐所需的空格
    left_pad_welcome = (box_width - len(welcome_text)) // 2
    right_pad_welcome = box_width - len(welcome_text) - left_pad_welcome
    left_pad_dir = 2  # 目录行左缩进 2 个空格
    right_pad_dir = box_width - len(dir_text) - left_pad_dir

    # 边框字符
    top_border    = "┌" + "─" * box_width + "┐"
    blank_line    = "│" + " " * box_width + "│"
    welcome_line  = "│" + " " * left_pad_welcome + welcome_text + " " * right_pad_welcome + "│"
    dir_line      = "│" + " " * left_pad_dir + dir_text + " " * right_pad_dir + "│"
    bottom_border = "└" + "─" * box_width + "┘"

    # 打印方框
    print()
    print(top_border)
    print(blank_line)
    print(welcome_line)
    print(dir_line)
    print(blank_line)
    print(bottom_border)
    print()


# =============================================================================
# 打印欢迎界面
# =============================================================================

print_welcome_box()


# =============================================================================
# 初始化对话历史
# =============================================================================
# 第一条消息固定为 system 角色，包含 SYSTEM_PROMPT 的行为约束 + 当前工作目录。
# messages 列表会随着每轮对话不断增长，保存完整的上下文。
# =============================================================================

messages = [
    {
        "role": "system",
        "content": (
            SYSTEM_PROMPT
            + f"""

当前工作目录:
{os.getcwd()}

"""
        )
    }
]


# =============================================================================
# 交互循环
# =============================================================================
# 无限循环等待用户输入，输入 "exit" 退出。
# 每轮对话的流程：
#   用户输入 → 追加到 messages → 调用 chat() 获取回答 → 追加回答到 messages
# =============================================================================

while True:

    # ---------- 获取用户输入 ----------
    user_input = input("\nshark：")

    if user_input == "exit":
        break

    # ---------- 追加用户消息到上下文 ----------
    messages.append({
        "role": "user",
        "content": user_input
    })

    # ---------- 调用 AI 获取回答 ----------
    # chat() 内部处理流式输出和工具调用递归，返回最终文字答案
    print("ds：")
    answer = chat(messages)

    # ---------- 追加 AI 回答到上下文 ----------
    # 只有 chat() 返回了非空内容才追加（纯工具调用轮次可能没有文字输出）
    # 这一步是维持多轮对话记忆的关键
    if answer:
        messages.append({
            "role": "assistant",
            "content": answer
        })
