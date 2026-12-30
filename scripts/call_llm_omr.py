"""LLM OMR 统一调用器:把 astra_kit 的图片发给大模型 → MusicXML 存到 results/。

支持 OpenAI 兼容(含 Astra/GPT 等)、Gemini、Anthropic 三类接口;API key 用
环境变量(OPENAI_API_KEY / GEMINI_API_KEY / ANTHROPIC_API_KEY)或 --key-file。

用法:
    python scripts/call_llm_omr.py --kit data/astra_kit --provider openai --model gpt-4o
    python scripts/call_llm_omr.py --kit data/astra_kit --provider gemini --model gemini-2.0-flash
之后运行评分:
    python scripts/astra_score.py --kit data/astra_kit
"""
import argparse
import base64
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

KEY_ENV = {"openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY",
           "anthropic": "ANTHROPIC_API_KEY"}


def b64_image(png: Path) -> str:
    return base64.b64encode(png.read_bytes()).decode()


def strip_fences(text: str) -> str:
    text = re.sub(r"```(?:xml|musicxml)?\s*", "", text)
    text = re.sub(r"```\s*$", "", text)
    start = text.find("<?xml")
    end = text.rfind("</score-partwise>")
    if start >= 0 and end > start:
        text = text[start:end + len("</score-partwise>")]
    return text.strip()


def call_openai(image_b64: str, prompt: str, model: str, key: str) -> str:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url",
             "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
        ]}],
        "temperature": 0,
    }
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(body).encode(), method="POST",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def call_gemini(image_b64: str, prompt: str, model: str, key: str) -> str:
    body = {"contents": [{"parts": [
        {"text": prompt},
        {"inline_data": {"mime_type": "image/png", "data": image_b64}}]}]}
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"{model}:generateContent?key={key}")
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["candidates"][0]["content"]["parts"][0]["text"]


def call_anthropic(image_b64: str, prompt: str, model: str, key: str) -> str:
    body = {"model": model, "max_tokens": 8192, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                     "data": image_b64}},
        {"type": "text", "text": prompt}]}]}
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(body).encode(), method="POST",
        headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                 "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["content"][0]["text"]


CALLERS = {"openai": call_openai, "gemini": call_gemini,
           "anthropic": call_anthropic}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", default="data/astra_kit")
    ap.add_argument("--provider", required=True, choices=sorted(CALLERS))
    ap.add_argument("--model", required=True)
    ap.add_argument("--key-file", default=None, help="存 key 的文本文件(可选)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--base-url", default=None,
                    help="OpenAI 兼容接口自定义 base_url(Astra 等自建网关)")
    args = ap.parse_args()

    key = None
    if args.key_file:
        key = Path(args.key_file).read_text(encoding="utf-8").strip()
    else:
        key = os.environ.get(KEY_ENV[args.provider])
    if not key:
        print(f"[error] 未找到 API key:设置 {KEY_ENV[args.provider]} 或 --key-file",
              file=sys.stderr)
        sys.exit(1)

    kit = Path(args.kit)
    index = json.loads((kit / "index.json").read_text(encoding="utf-8"))
    prompt = (kit / "prompt_template.txt").read_text(encoding="utf-8")
    items = index[: args.limit] if args.limit else index

    if args.base_url and args.provider == "openai":
        # OpenAI 兼容自定义网关(Astra 等)
        import urllib.request as _ur

        def call_openai_base(img, p, model, k):
            body = {"model": model, "messages": [{"role": "user", "content": [
                {"type": "text", "text": p},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/png;base64,{img}"}}]}],
                "temperature": 0}
            req = _ur.Request(f"{args.base_url.rstrip('/')}/chat/completions",
                              data=json.dumps(body).encode(), method="POST",
                              headers={"Authorization": f"Bearer {k}",
                                       "Content-Type": "application/json"})
            with _ur.urlopen(req, timeout=600) as r:
                return json.loads(r.read())["choices"][0]["message"]["content"]

        CALLERS["openai"] = call_openai_base

    for it in items:
        png = kit / "images" / it["image"]
        out_mxl = kit / "results" / f"{png.stem}.mxl"
        if out_mxl.is_file():
            print(f"  已存在,跳过: {it['image']}")
            continue
        try:
            text = CALLERS[args.provider](b64_image(png), prompt, args.model, key)
            xml = strip_fences(text)
            out_mxl.write_text(xml, encoding="utf-8")
            print(f"  [OK] {it['image']} ({len(xml)} 字符)")
        except Exception as e:
            print(f"  [err] {it['image']}: {e}", file=sys.stderr)
    print(f"\n完成。下一步: python scripts/astra_score.py --kit {kit}")


if __name__ == "__main__":
    main()
