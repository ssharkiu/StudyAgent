# =============================================================================
# toolscalling.py —— 工具函数的实现层
# =============================================================================
# 所有可供 AI 调用的工具都在这里定义。
#
# 运行流程中的位置：
#   main.py → llm.chat() → DeepSeek API 返回 tool_calls
#   → llm.py 根据 tool_map 找到这里的对应函数 → 执行 → 结果返回给模型
#
# 安全设计（沙箱隔离）：
#   所有文件读写操作都以 BASE_DIR（本脚本所在目录）为根。
#   任何试图用 ../ 或绝对路径跳出项目目录的请求都会被拒绝。
#   这是防止 AI 读取 api.json 密钥或修改系统文件的关键防线。
# =============================================================================

import os
import requests


# =============================================================================
# BASE_DIR —— 沙箱根目录
# =============================================================================
# 取当前工作目录（用户运行 shark 时所在的目录），而不是脚本自身所在目录。
# 这样用户在 D:\\myproject 下启动 shark，Agent 操作的就是 D:\\myproject。
# 例如：用户在 D:\\test> shark → BASE_DIR = D:\\test
# =============================================================================

BASE_DIR = os.getcwd()


# =============================================================================
# 工具 1：get_weibo_hot —— 获取微博热搜
# =============================================================================

def get_weibo_hot():
    """
    调用第三方 API 获取微博热搜榜前 20 条。

    返回值：
        成功 → [{"title": "xxx", "hot": "123456"}, ...]
        失败 → 错误信息字符串

    调用链：用户说"看热搜" → DeepSeek 返回 tool_call(name="get_weibo_hot")
           → llm.py 通过 tool_map 路由到这里 → 请求第三方 API → 返回结果
    """
    print("[工具] 正在获取微博热搜...")
    url = 'https://v2.xxapi.cn/api/weibohot'
    response = requests.get(url)

    if response.status_code == 200:
        data = response.json()
        result = []
        for item in data["data"][:20]:
            result.append({
                "title": item["title"],
                "hot": item["hot"]
            })
        return result
    else:
        return "获取微博热搜失败"


# =============================================================================
# 工具 2：read_file —— 读取单个文件内容
# =============================================================================

def read_file(path):
    """
    安全地读取项目目录内的单个文件。

    参数：
        path (str)：相对于项目根目录的文件路径，如 "main.py" 或 "fenggeskill/README.md"

    安全流程：
        1. 将用户传入的相对路径拼到 BASE_DIR 后
        2. os.path.abspath 解析掉 ../ 等跳转，得到"真实的最终路径"
        3. 检查最终路径是否仍在 BASE_DIR 内（沙箱校验）
        4. 通过后才打开文件

    返回值：
        成功 → 文件文本内容
        失败 → 错误信息字符串（越权/不存在/编码错误等）
    """
    print(f"[工具] 正在读取文件: {path}")
    full_path = os.path.abspath(os.path.join(BASE_DIR, path))

    # 沙箱校验：最终路径必须在 BASE_DIR 之下
    if not full_path.startswith(BASE_DIR + os.sep):
        return "拒绝访问：只能读取项目目录内的文件"

    try:
        with open(full_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return str(e)


# =============================================================================
# 工具 3：list_files —— 列出目录内容
# =============================================================================

def list_files(path=""):
    """
    列出指定目录下的所有文件和子目录。

    参数：
        path (str)：相对于项目根目录的路径，空字符串表示项目根目录

    返回值：
        [文件名列表] — 目录名带有 "/" 后缀，如 ["main.py", "fenggeskill/", "config.py"]

    用途示例：
        AI 先调用 list_files 查看目录结构，再决定调用 read_file 读哪个文件。
    """
    display_path = path if path else "根目录"
    print(f"[工具] 正在列出目录: {display_path}")
    full_path = os.path.abspath(os.path.join(BASE_DIR, path))

    # 沙箱校验 + 允许等于 BASE_DIR（即根目录）
    if not full_path.startswith(BASE_DIR + os.sep) and full_path != BASE_DIR:
        return "拒绝访问：只能浏览项目目录内的文件"

    if not os.path.exists(full_path):
        return f"路径不存在: {path}"

    if os.path.isfile(full_path):
        return [os.path.basename(full_path)]

    results = []
    for entry in os.listdir(full_path):
        entry_path = os.path.join(full_path, entry)
        results.append(entry + ("/" if os.path.isdir(entry_path) else ""))
    return results


# =============================================================================
# 工具 4：read_all —— 递归读取整个目录的所有文件内容
# =============================================================================

def read_all(path):
    """
    递归读取指定目录下所有文件的内容。

    参数：
        path (str)：要读取的目录路径，如 "fenggeskill"

    返回值：
        { "相对路径" : "文件内容", ... }  字典
        例如：{"fenggeskill/README.md": "...", "fenggeskill/SKILL.md": "..."}

    用途：当用户说"读取 fenggeskill 目录下所有文件"时，一次性拿到全部内容，
          避免 AI 多次调用 read_file 逐个读取，减少 API 往返次数。

    注意：返回的字典可能很大，如果目录文件过多会导致工具返回内容超长，
          进而超出模型上下文窗口。适合中小型目录（几十个文件以内）。
    """
    print(f"[工具] 正在读取目录下所有文件: {path}")
    full_path = os.path.abspath(os.path.join(BASE_DIR, path))

    if not full_path.startswith(BASE_DIR + os.sep) and full_path != BASE_DIR:
        return "拒绝访问：只能读取项目目录内的文件"

    if not os.path.exists(full_path):
        return f"路径不存在: {path}"

    # 如果传的是单个文件路径，复用 read_file 的逻辑
    if os.path.isfile(full_path):
        return read_file(path)

    result = {}
    # os.walk 递归遍历所有子目录
    for root, dirs, files in os.walk(full_path):
        for fname in files:
            fpath = os.path.join(root, fname)
            # 转成相对于 BASE_DIR 的路径（统一用 / 分隔符）
            rel = os.path.relpath(fpath, BASE_DIR).replace("\\", "/")
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    result[rel] = f.read()
            except Exception as e:
                result[rel] = f"[读取失败: {e}]"

    return result


# =============================================================================
# 工具 5：write_file —— 写入/覆盖文件内容
# =============================================================================

def write_file(path, content):
    """
    安全地写入文件内容到项目目录内。

    参数：
        path    (str)：相对于项目根目录的文件路径
        content (str)：要写入的完整文件内容（会覆盖已有文件）

    安全流程与 read_file 完全一致（沙箱校验），但写入比读取更危险，
    所以校验逻辑必须同样严格，防止 AI 越权修改系统文件。
    """
    print(f"[工具] 正在写入文件: {path}")
    full_path = os.path.abspath(os.path.join(BASE_DIR, path))

    if not full_path.startswith(BASE_DIR + os.sep):
        return "拒绝访问：只能写入项目目录内的文件"

    try:
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"文件 {path} 写入成功"
    except Exception as e:
        return f"写入失败: {e}"
