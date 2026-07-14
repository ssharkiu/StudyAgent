# =============================================================================
# llm.py —— 大模型交互核心
# =============================================================================
# 本模块是项目的"大脑"，负责：
#   1. 初始化 DeepSeek API 客户端
#   2. 定义 AI 可调用的工具列表（OpenAI Function Calling 格式）
#   3. 建立工具名 → 函数实现的映射表（tool_map）
#   4. 实现 chat() 函数，通过流式请求 + 工具调用递归完成一轮对话
#
# =============================================================================
# 整体运行流程（从用户输入到 AI 回答）：
# =============================================================================
#
#  main.py 循环                          llm.chat() 递归
#  ────────────                         ────────────────
#                                                         
# 用户输入 "你好"                                           
#     │                                                     
#     ▼                                                     
#  main.py: messages.append(user)                           
#     │                                                     
#     ▼                                                     
#  llm.chat(messages)  ─────────────────────────────────►
#     │           1. 发流式请求到 DeepSeek（带 tools 定义）   
#     │           2. 逐 chunk 接收：                         
#     │              ├─ 有文字 → 实时打印（流式输出）         
#     │              └─ 有 tool_calls → 累积到 tool_calls_acc
#     │           3. 流结束后：                              
#     │              ├─ 无 tool_calls → 返回 answer，结束    
#     │              │                                         
#     │              └─ 有 tool_calls ─────────────────┐    
#     │                  4. 把 assistant 的 tool_call   │    
#     │                     消息追加到 messages         │    
#     │                  5. 逐一执行工具函数             │    
#     │                  6. 把工具结果追加到 messages    │    
#     │                  7. 递归调用 chat(messages) ────┘    
#     │                        （回到步骤 1）                
#     ◄──── 返回最终 answer ─────────────────────────────    
#     │                                                     
#     ▼                                                     
#  main.py: messages.append(assistant)                      
#     │                                                     
#     ▼                                                     
#  等待下一轮用户输入...                                     
#
# =============================================================================

import json
from openai import OpenAI
from config import get_config
from toolscalling import *


# =============================================================================
# 1. 初始化 OpenAI 客户端（对接 DeepSeek）
# =============================================================================
# 模块加载时执行一次。api_key 从 api.json 读取，base_url 指向 DeepSeek。
# DeepSeek API 兼容 OpenAI SDK，所以直接用 OpenAI 客户端即可。

config = get_config()

client = OpenAI(
    api_key=config["api_key"],
    base_url="https://api.deepseek.com"
)


# =============================================================================
# 2. 工具定义列表（OpenAI Function Calling 标准格式）
# =============================================================================
# 每个工具是一个 dict，包含：
#   type: "function"
#   function.name: 工具名称（model 返回的 tool_call 里用这个名字）
#   function.description: 工具用途说明（model 据此判断何时调用）
#   function.parameters: JSON Schema 格式的参数定义
#
# 这个列表会在每次 chat() 调用时传给 API，告诉模型它有哪些工具可用。

tools = [
    # ----- 微博热搜 -----
    {
        "type": "function",
        "function": {
            "name": "get_weibo_hot",
            "description": "获取当前微博热搜榜前20条内容",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    # ----- 读取文件 -----
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取本地文件内容，用于查看代码或文本文件",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "文件路径，例如 main.py"
                    }
                },
                "required": ["path"]
            }
        }
    },
    # ----- 列出目录 -----
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "列出指定目录下的文件和子目录，不传 path 则列出项目根目录。返回文件名列表（目录名带 / 后缀）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "要浏览的目录路径"
                    }
                }
            }
        }
    },
    # ----- 读取整个目录 -----
    {
        "type": "function",
        "function": {
            "name": "read_all",
            "description": "读取指定目录下所有文件的内容（递归包含子目录），返回 { 文件路径: 内容 } 字典。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "要读取的目录路径。"
                    }
                },
                "required": ["path"]
            }
        }
    },
    # ----- 写入文件 -----
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "修改项目文件内容。用于写入代码或文本。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "文件路径，例如 main.py"
                    },
                    "content": {
                        "type": "string",
                        "description": "要写入的完整文件内容"
                    }
                },
                "required": ["path", "content"]
            }
        }
    },
]


# =============================================================================
# 3. 工具映射表
# =============================================================================
# 把工具名（字符串）映射到 toolscalling.py 中的实际函数。
# 当模型返回 tool_call 时，用 tool_name 查此表找到对应函数并执行。

tool_map = {
    "get_weibo_hot": get_weibo_hot,
    "read_file": read_file,
    "write_file": write_file,
    "list_files": list_files,
    "read_all": read_all,
}


# =============================================================================
# 4. chat() —— 核心对话函数（支持流式 + 工具调用）
# =============================================================================

def chat(messages):
    """
    发送 messages 到 DeepSeek，处理流式响应和工具调用，返回最终答案。

    参数：
        messages: list[dict]  完整的对话历史（含 system/user/assistant/tool 角色）

    返回值：
        str  模型最终的文字回答（已通过流式打印到终端）

    ------------------------------------------------------------------
    内部流程详解：
    ------------------------------------------------------------------

    阶段 A：流式请求
    ────────────────
    向 DeepSeek 发一个 stream=True 的请求，同时带上 tools 定义。
    遍历返回的 chunk 流，同时做两件事：
      - 如果 delta.content 有内容 → 实时 print（这就是用户看到的流式输出）
      - 如果 delta.tool_calls 有内容 → 累积保存（因为 tool_call 参数可能跨多个 chunk 返回）

    阶段 B：判断是否有工具调用
    ──────────────────────────
    流结束后检查 tool_calls_acc：
      - 为空 → 纯文本回答，直接 return answer（一轮对话结束）
      - 非空 → 进入阶段 C（工具调用循环）

    阶段 C：工具调用递归（Agent Loop）
    ──────────────────────────────────
    1. 把 assistant 消息（带 tool_calls 字段）追加到 messages
    2. 逐个执行工具函数：
       a. 从 tool_calls_acc 取出 tool_name
       b. 通过 tool_map 找到对应的 Python 函数
       c. json.loads 解析函数参数
       d. 调用函数，得到结果
       e. 构造 tool 角色消息（含 tool_call_id 和 JSON 格式结果），追加到 messages
    3. 递归调用 chat(messages)，把工具结果喂回模型
       → 模型看到工具结果后，可能直接回答（回到阶段 B 的纯文本分支）
       → 也可能再次调用工具（再次进入阶段 C），形成多轮工具调用链

    阶段 D：返回结果
    ────────────────
    answer 已经通过流式 print 输出到终端，同时作为字符串返回给 main.py，
    main.py 将其追加到对话历史，保持上下文连续性。
    ------------------------------------------------------------------
    """

    # ==================== 阶段 A：流式请求 ====================
    response = client.chat.completions.create(
        model="deepseek-v4-flash",
        messages=messages,
        stream=True,      # 关键：启用流式，边生成边返回
        tools=tools        # 传入工具定义，让模型知道可以调用哪些函数
    )

    answer = ""                         # 累积纯文本回答
    tool_calls_acc = []                 # 累积所有 tool_call（可能有多个并行调用）
    current_tool_call = None            # 当前正在组装的 tool_call（跨 chunk 拼接用）

    # 逐块处理流式响应
    for chunk in response:
        delta = chunk.choices[0].delta

        # --- 子阶段 A1：处理文本增量 ---
        # 这是流式输出的核心：每收到一段文字就立即打印
        if delta.content:
            print(delta.content, end="", flush=True)
            answer += delta.content

        # --- 子阶段 A2：处理工具调用增量 ---
        # tool_call 的 name 和 arguments 可能分多个 chunk 返回，
        # 需要通过 id 来识别是同一个 tool_call 的续传还是新的 tool_call
        if delta.tool_calls:
            for tc in delta.tool_calls:
                if tc.id:
                    # 新的 tool_call 开始：创建记录项
                    current_tool_call = {
                        "id": tc.id,
                        "function": {
                            "name": tc.function.name or "",
                            "arguments": tc.function.arguments or ""
                        }
                    }
                    tool_calls_acc.append(current_tool_call)
                elif current_tool_call:
                    # 同一个 tool_call 的后续 chunk：拼接参数
                    if tc.function.name:
                        current_tool_call["function"]["name"] += tc.function.name
                    if tc.function.arguments:
                        current_tool_call["function"]["arguments"] += tc.function.arguments

    # ==================== 阶段 B：判断分支 ====================
    if tool_calls_acc:
        # ---------- 有工具调用：进入 Agent Loop ----------
        print()  # 换行，分隔工具执行的日志输出

        # 步骤 1：把 assistant 的 tool_call 请求追加到对话历史
        # 格式遵循 OpenAI 的 assistant 消息 + tool_calls 规范
        messages.append({
            "role": "assistant",
            "tool_calls": [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": tc["function"]
                }
                for tc in tool_calls_acc
            ]
        })

        # 步骤 2-5：逐一执行工具，追加结果
        for tc in tool_calls_acc:
            tool_name = tc["function"]["name"]          # 工具名
            func = tool_map[tool_name]                  # 查表找函数
            args = json.loads(tc["function"]["arguments"])  # JSON 参数 → dict
            result = func(**args)                       # 执行！

            # 追加 tool 角色消息，告知模型工具执行结果
            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": json.dumps(result, ensure_ascii=False)
            })

        # 步骤 6：递归——把带工具结果的消息发回模型
        # 模型看到结果后决定是直接回答还是继续调用工具
        return chat(messages)

    # ---------- 无工具调用：纯文本回答，直接返回 ----------
    print()  # 换行，美观
    return answer
