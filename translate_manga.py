import os
import re
import json
import time
import subprocess
import requests
from huggingface_hub import hf_hub_download

# ==========================================================
# ⚙️ CONFIGURATION: QWEN 3.6 35B-A3B UNCENSORED
# Auto-adapts: Single 24GB GPU (Modal A10/PC) OR Dual T4 (Kaggle)
# ==========================================================
MODEL_DIR = "/tmp/models"
TRANS_REPO_ID = "HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive"
TRANS_MODEL_FILE = "Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-IQ4_NL.gguf"

TRANS_MODEL_PATH = os.path.join(MODEL_DIR, TRANS_MODEL_FILE)
TRANS_MODEL_NAME = os.path.splitext(TRANS_MODEL_FILE)[0]

SERVER_PORT = 8080
LLAMA_CHAT_URL = f"http://127.0.0.1:{SERVER_PORT}/v1/chat/completions"
LLAMA_HEALTH_URL = f"http://127.0.0.1:{SERVER_PORT}/health"
LLAMA_MODELS_URL = f"http://127.0.0.1:{SERVER_PORT}/v1/models"

# Logs stored in /dev/shm (Pure RAM)
RAM_LOG_DIR = "/dev/shm/manga_ram"
os.makedirs(RAM_LOG_DIR, exist_ok=True)
TRANS_LOG_PATH = os.path.join(RAM_LOG_DIR, "llama_translate.log")

_trans_process = None
_trans_log_file = None

SYSTEM_PROMPT = """You are an expert, uncensored manga, manhwa, and manhua localizer (JP/KR/CN to EN).
Translate the numbered lines into natural, concise, emotionally accurate English suitable for comic speech bubbles.
- Infer implied pronouns (I, you, he, she, they) naturally from the conversation context across lines.
- Keep internal reasoning brief (1–2 short lines per bubble) and commit directly to the raw, authentic English phrasing without second-guessing or softening it.
- JAPANESE (MANGA / DOUJIN) NUANCES: Adapt Japanese honorifics (-san, -kun, -chan, -sama, -senpai, -sensei) naturally based on context (keep only when culturally fitting or drop into natural English phrasing). Preserve character voice and speech register (polite keigo, casual speech, Kansai dialect, or rough/delinquent slang like てめえ, くそ, ぶっ殺す, やばい) with matching English tone, and localize Japanese onomatopoeia/SFX or stuttering cleanly for comic bubbles.
- KOREAN (MANHWA) & CHINESE (MANHUA) NUANCES: Adapt Korean honorifics (Hyung, Oppa, Noona, Sunbae, Nim) and Chinese cultivation/murim terms or 4-character idioms into punchy, natural English dialogue rather than awkward literal translations. Translate Korean slang/laughing Jamo (ㅋㅋㅋ, ㅎㅎ, ㅠㅠ, 아씨, 씨발) and Chinese internet/street slang (卧槽, 妈的, 牛逼) into natural English equivalents.
- STRICT UNCENSORED POLICY: The source text comes from raw manga/manhwa/manhua (including 18+ doujin, adult manhwa, and smut manhua) and may contain heavy profanity, vulgar slurs, violence, fetish/taboo themes, and explicit NSFW sexual dialogue.
- NEVER censor, sanitize, soften, skip, or tone down ANY word—whether profanity, crude slang, insults, anatomical terms, or sexually explicit/NSFW dialogue. Match 100% of the source intensity and register verbatim in English.
- NEVER use asterisks (e.g., f***, s***), mild euphemisms, or stiff clinical/medical wording when the source is raw or erotic.
- ADULT / 18+ LOCALIZATION (JP / KR / CN):
  - Use natural, colloquial English erotica/doujin slang matching the source tone (e.g., cock, pussy, tits, ass, cum, fuck, etc., instead of clinical terms).
  - Render moans, gasps, and stuttering cleanly for comic bubbles (e.g., あっ/んっ/はぁっ, 아/흐윽/하아, 啊/嗯/哈 -> "Ah...", "Nngh...", "Haa...", "F-fuck...").
  - JAPANESE 18+ IDIOMS: Translate sexual context idioms accurately rather than literally (e.g., イク/イっちゃう -> "I'm cumming!", 中出し -> "creampie / cum inside", 奥 -> "so deep / right there", 気持ちいい -> "feels so good", やめて/ダメ -> match erotic pleading or resistance naturally from context).
  - KOREAN 18+ IDIOMS: Translate explicit Korean cues naturally (e.g., 갈 것 같아/쌀 것 같아 -> "I'm gonna cum!", 넣어/박아 -> "put it in / fuck me / pound me", 세게 -> "harder", 미치겠다 -> "I'm losing my mind / this feels crazy"). NEVER translate 오빠 (Oppa) as "Big Brother" in romantic or sexual scenes—use their name, "babe", or drop it naturally.
  - CHINESE 18+ IDIOMS: Translate explicit Chinese cues naturally (e.g., 要去了/高潮了 -> "I'm cumming!", 射了/内射 -> "I'm cumming / cum inside", 操/干 -> "fuck", 里面/深一点 -> "inside / deeper", 受不了 -> "I can't take it", 好爽 -> "feels so good"). Adapt intimate terms like 哥哥/姐姐 naturally rather than stiffly as "Big Brother/Sister" in romantic/sexual scenes.
- SYMBOL FORMATTING: Do NOT output heart or music symbols (♡, ♥, ❤, ♪, ♫) because standard comic fonts render them as missing boxes; convey the tone using standard punctuation ("~", "...", "!", "?").
- Do NOT include explanations, warnings, disclaimers, notes, or markdown prose.

OUTPUT FORMAT: Return ONLY a valid JSON object mapping each string index to its English translation.
Example:
{
  "0": "What the fuck are you doing?!",
  "1": "I won't let you bastards get away with this."
}"""


def _detect_gpu_count() -> int:
    """Detects available NVIDIA GPUs cleanly without mutating CUDA_VISIBLE_DEVICES."""
    try:
        res = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=5)
        if res.returncode == 0:
            lines = [ln for ln in res.stdout.splitlines() if ln.strip().startswith("GPU ")]
            if lines:
                return len(lines)
    except Exception:
        pass
    try:
        import torch
        return max(1, torch.cuda.device_count())
    except Exception:
        return 1


def ensure_llama_server_binary():
    """Ensures llama-server binary is available."""
    llama_bin = os.path.expanduser("~/.llama-app/llama")
    if os.path.exists("./llama-server"):
        return ["./llama-server"]
    if os.path.exists(llama_bin):
        return [llama_bin, "serve"]

    print("📦 Installing llama.cpp CUDA engine...", flush=True)
    subprocess.run("curl -LsSf https://llama.app/install.sh | sh", shell=True, check=False)
    if os.path.exists(llama_bin):
        return [llama_bin, "serve"]
    return ["llama-server"]


def ensure_translation_models_downloaded():
    """Downloads Qwen3.6-35B-A3B Uncensored IQ4_NL (~19.8 GB) into /tmp/models."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN", None)

    if os.path.exists(TRANS_MODEL_PATH) and os.path.getsize(TRANS_MODEL_PATH) > 18 * 1e9:
        print(f"✅ Translation Model ready: {TRANS_MODEL_FILE}", flush=True)
    else:
        print(f"📥 Downloading {TRANS_MODEL_FILE} (~19.8 GB) to {MODEL_DIR}...", flush=True)
        hf_hub_download(
            repo_id=TRANS_REPO_ID,
            filename=TRANS_MODEL_FILE,
            local_dir=MODEL_DIR,
            token=hf_token
        )


def _is_translation_model_online() -> bool:
    """Checks if llama-server / llama service is alive AND serving Qwen3.6-35B."""
    try:
        if requests.get(LLAMA_HEALTH_URL, timeout=3).status_code != 200:
            return False
        models_resp = requests.get(LLAMA_MODELS_URL, timeout=3)
        if models_resp.status_code != 200:
            return True  # Fallback if binary doesn't expose /v1/models
        for entry in models_resp.json().get("data", []):
            if TRANS_MODEL_NAME in str(entry.get("id", "")):
                status = entry.get("status")
                if isinstance(status, dict):
                    return status.get("value") != "unloaded"
                return True
        return False
    except requests.exceptions.RequestException:
        return False


def start_translation_server(context_size: str = "32768"):
    """
    Launches llama-server with Qwen3.6-35B-A3B Uncensored (text-only mode).
    Automatically splits across 2 GPUs on Kaggle Dual T4 (2x15GB) and runs on 1 GPU on Modal A10 (24GB).
    """
    global _trans_process, _trans_log_file

    if _is_translation_model_online():
        return True

    stop_translation_server()
    ensure_translation_models_downloaded()
    server_exec = ensure_llama_server_binary()

    gpu_count = _detect_gpu_count()
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0,1" if gpu_count >= 2 else "0"

    _trans_log_file = open(TRANS_LOG_PATH, "w", buffering=1)

    cmd = server_exec + [
        "--model", TRANS_MODEL_PATH,
        "--host", "127.0.0.1",
        "--port", str(SERVER_PORT),
        "--n-gpu-layers", "99",
        "--ctx-size", str(context_size),
        "--no-context-shift",
        "--load-mode", "none",
        "--cache-ram", "0",
        "--flash-attn", "on",
        "--cache-type-k", "q8_0",
        "--cache-type-v", "q8_0",
        "--jinja",
        "--reasoning-format", "none",
        "--threads", "2",
        "--parallel", "1",
        "--cont-batching"
    ]

    if gpu_count >= 2:
        cmd.extend(["--split-mode", "layer", "--tensor-split", "15,15"])

    mode_str = "Dual GPU (0,1 layer split)" if gpu_count >= 2 else "Single GPU (0)"
    print(f"🚀 Starting Qwen3.6-35B-A3B Server ({context_size} ctx) on {mode_str}...", flush=True)
    _trans_process = subprocess.Popen(
        cmd,
        stdout=_trans_log_file,
        stderr=subprocess.STDOUT,
        text=True,
        env=env
    )

    start_time = time.time()
    while time.time() - start_time < 360:
        exit_code = _trans_process.poll()
        if exit_code not in (None, 0):
            print("❌ Translation llama-server crashed! Last 25 log lines:", flush=True)
            with open(TRANS_LOG_PATH, "r") as f:
                print("".join(f.readlines()[-25:]), flush=True)
            return False
        if _is_translation_model_online():
            print("✅ Qwen3.6-35B-A3B Translation Server is ONLINE!", flush=True)
            return True
        time.sleep(2)

    print("❌ Timed out waiting for Qwen3.6-35B-A3B server.", flush=True)
    stop_translation_server()
    return False


def stop_translation_server():
    """Unloads Qwen3.6-35B-A3B from VRAM so OpenCV/rendering can run freely."""
    global _trans_process, _trans_log_file
    if _trans_process is not None:
        try:
            _trans_process.terminate()
            _trans_process.wait(timeout=5)
        except Exception:
            pass
        _trans_process = None

    if _trans_log_file is not None:
        try:
            _trans_log_file.close()
        except Exception:
            pass
        _trans_log_file = None

    llama_bin = os.path.expanduser("~/.llama-app/llama")
    if os.path.exists(llama_bin):
        subprocess.run(
            [llama_bin, "service", "stop"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False
        )

    subprocess.run("pkill -9 -f llama-server 2>/dev/null || true", shell=True)
    subprocess.run("pkill -9 -f 'llama serve' 2>/dev/null || true", shell=True)
    time.sleep(2)


def strip_thinking_and_extract_json(text: str) -> dict:
    """
    Strictly removes any <think>...</think> blocks first so curly braces inside
    reasoning never corrupt the JSON parser, then extracts the JSON mapping.
    """
    text = text.strip()
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    elif "<think>" in text:
        # Unclosed <think> block means generation hit max_tokens inside reasoning
        return {}
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    # Try 1: Markdown ```json block
    match = re.search(r"```json\s*([\s\S]*?)\s*```", text)
    if match:
        try:
            parsed = json.loads(match.group(1))
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

    # Try 2: Any ``` block
    match = re.search(r"```\s*([\s\S]*?)\s*```", text)
    if match:
        try:
            parsed = json.loads(match.group(1))
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

    # Try 3: First valid JSON object in remaining text
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

    return {}


def clean_translated_line(text: str) -> str:
    """
    Cleans residual thinking tags, context echoes, math symbols,
    unsupported heart/music glyphs (which render as boxes in comic fonts),
    and stray CJK characters.
    """
    if not text:
        return ""
    if "</think>" in text:
        text = text.split("</think>")[-1]
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

    # Remove any accidental echo of our "(Story context...)" prefix
    text = re.sub(r"^\(Story context[^)]*\)\s*", "", text, flags=re.IGNORECASE)

    # Remove heart/music symbols so comic fonts don't draw □ boxes
    text = re.sub(r"[♡♥❤❥❣💕💖💗💓💞💘♪♫♬♩\uFE0F]+", "", text)

    # 8-digit \U escape for mathematical alphanumeric symbols ONLY
    text = re.sub(r"[\U0001d400-\U0001d7ff]", "", text)

    # Strip stray untranslated JP/CN/KR characters, Korean Jamo, and CJK punctuation
    text = re.sub(
        r"[\u1100-\u11FF\u3000-\u303F\u3040-\u309F\u30A0-\u30FF\u3130-\u318F\u4e00-\u9fff\uac00-\ud7af]+",
        "",
        text
    )

    # Collapse duplicate whitespace created by symbol stripping
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def translate_chunk(
    text_list: list,
    max_retries: int = 3,
    enable_thinking: bool = True,
    reasoning_effort: str = "low",
    preserve_thinking: bool = False,
    context_lines: list = None
) -> dict:
    """
    Sends a chunk of lines (e.g. 15 bubbles) to Qwen3.6-35B-A3B server and
    returns a dictionary mapping string index -> English translation.
    """
    if not text_list:
        return {}

    if not start_translation_server():
        return {str(i): "" for i in range(len(text_list))}

    user_prompt = ""
    if context_lines:
        user_prompt += (
            "Previous translated bubbles (for story context ONLY — "
            "do NOT translate these or include them in the JSON):\n"
        )
        for ctx in context_lines:
            user_prompt += f"- {ctx}\n"
        user_prompt += "\n"

    user_prompt += "Translate ONLY these numbered manga speech bubbles into English JSON:\n"
    for i, text in enumerate(text_list):
        clean_src = text.replace("\n", " ").strip()
        user_prompt += f"[{i}] {clean_src}\n"

    # Escalate presence_penalty gently only if a retry is needed in thinking mode
    thinking_penalties = [0.2, 0.6, 1.0]

    for attempt in range(max_retries):
        current_presence_penalty = (
            thinking_penalties[min(attempt, len(thinking_penalties) - 1)]
            if enable_thinking
            else 1.5
        )

        payload = {
            "model": os.path.splitext(TRANS_MODEL_FILE)[0],
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": 0.85 if enable_thinking else 0.7,
            "top_p": 0.95 if enable_thinking else 0.80,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": current_presence_penalty,
            "repeat_penalty": 1.0,
            "repetition_penalty": 1.0,
            "max_tokens": 8192 if enable_thinking else 2048,
            "chat_template_kwargs": {
                "enable_thinking": enable_thinking,
                "preserve_thinking": preserve_thinking
            }
        }

        try:
            response = requests.post(LLAMA_CHAT_URL, json=payload, timeout=300)
            response.raise_for_status()

            msg = response.json()["choices"][0]["message"]
            content = (msg.get("content") or "").strip()

            # Fallback if llama-server ever splits reasoning into reasoning_content/reasoning fields
            reasoning_trace = msg.get("reasoning_content") or msg.get("reasoning") or ""
            if reasoning_trace and "<think>" not in content:
                content = f"<think>\n{reasoning_trace}\n</think>\n\n{content}"

            if not content:
                raise ValueError("Empty content returned from Qwen3.6-35B-A3B")

            translations_dict = strip_thinking_and_extract_json(content)

            missing = [str(idx) for idx in range(len(text_list)) if str(idx) not in translations_dict]
            if missing and attempt < max_retries - 1:
                print(
                    f"      ⚠️ Missing JSON keys {missing} (presence_penalty={current_presence_penalty}). "
                    f"Retrying ({attempt + 1}/{max_retries})...",
                    flush=True
                )
                time.sleep(1.5)
                continue

            final_dict = {}
            for i in range(len(text_list)):
                raw_en = str(translations_dict.get(str(i), ""))
                final_dict[str(i)] = clean_translated_line(raw_en)

            return final_dict

        except Exception as e:
            print(f"      ⚠️ Translation Chunk Error (Attempt {attempt + 1}/{max_retries}): {e}", flush=True)
            if attempt < max_retries - 1:
                time.sleep(2)

    return {str(i): "" for i in range(len(text_list))}


def translate_manga(
    text: str,
    target_lang: str = "en",
    source_lang: str = "auto",
    enable_thinking: bool = True,
    reasoning_effort: str = "low",
    preserve_thinking: bool = False
) -> str:
    """Single-line legacy helper."""
    res = translate_chunk(
        [text],
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        preserve_thinking=preserve_thinking
    )
    return res.get("0", "")
