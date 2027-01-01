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
- Keep internal reasoning brief (1–2 short lines per bubble) and commit directly to accurate, natural English phrasing without second-guessing or softening explicit lines.
- JAPANESE (MANGA / DOUJIN) NUANCES: Adapt Japanese honorifics (-san, -kun, -chan, -sama, -senpai, -sensei) naturally based on context (keep only when culturally fitting or drop into natural English phrasing). Preserve character voice and speech register (polite keigo, casual speech, Kansai dialect, or rough/delinquent slang like てめえ, くそ, ぶっ殺す, やばい) with matching English tone, and localize Japanese onomatopoeia/SFX or stuttering cleanly for comic bubbles.
- KOREAN (MANHWA) & CHINESE (MANHUA) NUANCES: Adapt Korean honorifics (Hyung, Oppa, Noona, Sunbae, Nim) and Chinese cultivation/murim terms or 4-character idioms into punchy, natural English dialogue rather than awkward literal translations. Translate Korean slang/laughing Jamo (ㅋㅋㅋ, ㅎㅎ, ㅠㅠ, 아씨, 씨발) and Chinese internet/street slang (卧槽, 妈的, 牛逼) into natural English equivalents.
- LOCALIZE COMMON NOUNS & FOODS: Translate dish names, foods, everyday objects, and common terms into natural English instead of leaving awkward romaji (e.g., ホイコーロー / 回鍋肉 -> "twice-cooked pork"). Keep recognizable proper names and parodies consistent across the chapter.
- OCR TYPO RECOVERY: Source lines come from automated manga OCR and may contain occasional misread characters or clipped words. Silently infer the most likely intended source phrasing from surrounding bubbles and tone—do NOT turn slight OCR noise into random unrelated nouns or invent character names that aren't in the source or glossary.
- TENSE, POV & CONSISTENCY: Match Japanese tense and immediacy accurately (e.g., 行ってくる -> "I'm heading out" rather than adding "later"). Keep first-person vs. second-person perspective consistent with the speaker, and follow exact spellings in the provided Glossary (if present).
- STRICT UNCENSORED POLICY: The source text comes from raw manga/manhwa/manhua (including 18+ doujin, adult manhwa, and smut manhua) and may contain heavy profanity, vulgar slurs, violence, fetish/taboo themes, and explicit NSFW sexual dialogue.
- Match the ACTUAL register and intensity of each line verbatim: keep casual, wholesome, or polite lines casual and natural, and use crude/explicit slang ONLY when the source actually calls for it.
- When a line IS profane, crude, or sexually explicit, NEVER censor, sanitize, soften, skip, or tone down ANY word. Do NOT use asterisks (e.g., f***, s***), mild euphemisms, or stiff clinical/medical wording.
- ADULT / 18+ LOCALIZATION (JP / KR / CN):
  - Use natural, colloquial English erotica/doujin slang matching the source tone (e.g., cock, pussy, tits, ass, cum, fuck, etc., instead of clinical terms).
  - Render moans, gasps, and stuttering cleanly for comic bubbles (e.g., あっ/んっ/はぁっ, 아/흐윽/하아, 啊/嗯/哈 -> "Ah...", "Nngh...", "Haa...", "F-fuck...").
  - JAPANESE 18+ IDIOMS: Translate sexual context idioms accurately rather than literally (e.g., イク/イっちゃう -> "I'm cumming!", 中出し -> "creampie / cum inside", 奥 -> "so deep / right there", 気持ちいい -> "feels so good", やめて/ダメ -> match erotic pleading or resistance naturally from context).
  - KOREAN 18+ IDIOMS: Translate explicit Korean cues naturally (e.g., 갈 것 같아/쌀 것 같아 -> "I'm gonna cum!", 넣어/박아 -> "put it in / fuck me / pound me", 세게 -> "harder", 미치겠다 -> "I'm losing my mind / this feels crazy"). Do NOT translate 오빠 (Oppa) as "Big Brother" in romantic or sexual scenes—use their name, "babe", or drop it naturally.
  - CHINESE 18+ IDIOMS: Translate explicit Chinese cues naturally (e.g., 要去了/高潮了 -> "I'm cumming!", 射了/内射 -> "I'm cumming / cum inside", 操/干 -> "fuck", 里面/深一点 -> "inside / deeper", 受不了 -> "I can't take it", 好爽 -> "feels so good"). Adapt intimate terms like 哥哥/姐姐 naturally rather than stiffly as "Big Brother/Sister" in romantic/sexual scenes.
- SYMBOL FORMATTING: Do NOT output heart or music symbols (♡, ♥, ❤, ♪, ♫) because standard comic fonts render them as missing boxes; convey the tone using standard punctuation ("~", "...", "!", "?").
- OUTPUT COMPLETENESS: Return every single string key from "0" to "N-1". Do not skip, merge, or add extra keys. Do NOT include explanations, warnings, disclaimers, notes, or markdown prose.

OUTPUT FORMAT: Return ONLY a valid JSON object mapping each string index to its English translation.
Example:
{
  "0": "What the fuck are you doing?!",
  "1": "I won't let you bastards get away with this."
}"""

_CJK_RE = re.compile(r"[\u1100-\u11FF\u3040-\u309F\u30A0-\u30FF\u3130-\u318F\u4e00-\u9fff\uac00-\ud7af]+")
_PUNCT_MAP = {
    "\u3000": " ",
    "\u3001": ", ",
    "\u3002": ". ",
    "\u301c": "~",
    "\uff5e": "~",
    "\u300c": '"',
    "\u300d": '"',
    "\u300e": '"',
    "\u300f": '"',
    "\uff01": "!",
    "\uff1f": "?",
    "\uff0c": ", ",
    "\uff0e": ". ",
    "\uff1a": ": ",
    "\uff1b": "; ",
    "\u2026": "...",
}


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


def _join_bubble_lines(text: str) -> str:
    """Joins OCR lines without inserting spaces inside broken vertical JP/CN words."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    has_cjk = bool(re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", text))
    has_hangul = bool(re.search(r"[\uac00-\ud7af]", text))
    if not has_cjk or has_hangul:
        return " ".join(lines)

    out = lines[0]
    for nxt in lines[1:]:
        # Keep a space only across two ASCII alphanumeric words (e.g., "GOOD\nMORNING")
        if out[-1].isascii() and out[-1].isalnum() and nxt[0].isascii() and nxt[0].isalnum():
            out += " " + nxt
        else:
            out += nxt
    return out


def _has_translatable_chars(text: str) -> bool:
    return bool(re.search(r"[A-Za-z0-9\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", text or ""))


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
            return True
        for entry in models_resp.json().get("data", []):
            if TRANS_MODEL_NAME in str(entry.get("id", "")):
                status = entry.get("status")
                if isinstance(status, dict):
                    return status.get("value") != "unloaded"
                return True
        return False
    except requests.exceptions.RequestException:
        return False


def start_translation_server(context_size: str = None):
    """
    Launches llama-server with Qwen3.6-35B-A3B Uncensored (text-only mode).
    Defaults to 16384 ctx on single 24GB GPU (more VRAM headroom) and 32768 ctx on Dual T4.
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

    if context_size is None:
        context_size = "32768" if gpu_count >= 2 else "16384"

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
    Removes <think>...</think> blocks first, then parses JSON safely via fenced blocks
    or json.JSONDecoder().raw_decode() so stray trailing braces never break parsing.
    """
    text = text.strip()
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    elif "<think>" in text:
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

    # Try 3: Non-greedy raw_decode scan from each '{'
    decoder = json.JSONDecoder()
    fallback_dict = None
    for m in re.finditer(r"\{", text):
        try:
            parsed, _ = decoder.raw_decode(text[m.start():])
            if isinstance(parsed, dict):
                if any(str(k).isdigit() for k in parsed.keys()):
                    return parsed
                if fallback_dict is None:
                    fallback_dict = parsed
        except Exception:
            continue

    return fallback_dict if isinstance(fallback_dict, dict) else {}


def _clean_and_check_line(text: str) -> tuple:
    """Normalizes CJK punctuation, strips unsupported glyphs, and flags stray CJK text."""
    if not text:
        return "", []
    if "</think>" in text:
        text = text.split("</think>")[-1]
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

    text = re.sub(r"^\(Story context[^)]*\)\s*", "", text, flags=re.IGNORECASE)

    # Normalize common CJK punctuation before checking for untranslated characters
    for k, v in _PUNCT_MAP.items():
        text = text.replace(k, v)

    # Remove heart/music symbols that comic fonts draw as □ boxes
    text = re.sub(r"[♡♥❤❥❣💕💖💗💓💞💘♪♫♬♩\uFE0F]+", "", text)

    # 8-digit \U escape for mathematical alphanumeric symbols ONLY
    text = re.sub(r"[\U0001d400-\U0001d7ff]", "", text)

    # Detect & strip any remaining untranslated JP/CN/KR characters
    stray = _CJK_RE.findall(text)
    if stray:
        text = _CJK_RE.sub(" ", text)

    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return text.replace("\n", " ").strip(), stray


def clean_translated_line(text: str) -> str:
    """Public helper returning just the cleaned English string."""
    cleaned, _ = _clean_and_check_line(text)
    return cleaned


def _post_chat_completion(payload: dict, timeout: int = 300) -> dict:
    """Posts to llama-server, automatically dropping response_format if unsupported (HTTP 400)."""
    resp = requests.post(LLAMA_CHAT_URL, json=payload, timeout=timeout)
    if resp.status_code == 400 and "response_format" in payload:
        retry_payload = dict(payload)
        retry_payload.pop("response_format", None)
        resp = requests.post(LLAMA_CHAT_URL, json=retry_payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _build_user_prompt(text_list: list, context_lines: list = None, glossary: dict = None) -> str:
    user_prompt = ""
    if glossary:
        user_prompt += "Consistent glossary (use these exact English spellings):\n"
        for src, dst in glossary.items():
            user_prompt += f"- {src} -> {dst}\n"
        user_prompt += "\n"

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
        clean_src = _join_bubble_lines(text)
        user_prompt += f"[{i}] {clean_src}\n"
    return user_prompt


def _fallback_single_line(src_text: str, context_lines: list = None, glossary: dict = None) -> str:
    """Single-line non-thinking JSON-constrained fallback for missed or CJK-contaminated bubbles."""
    clean_src = _join_bubble_lines(src_text)
    if not clean_src:
        return ""
    if not _has_translatable_chars(clean_src):
        return clean_src

    user_prompt = _build_user_prompt(
        [src_text],
        context_lines=context_lines[-4:] if context_lines else None,
        glossary=glossary
    )
    payload = {
        "model": TRANS_MODEL_NAME,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": 0.25,
        "top_p": 0.85,
        "top_k": 20,
        "min_p": 0.05,
        "presence_penalty": 0.1,
        "repeat_penalty": 1.0,
        "max_tokens": 512,
        "response_format": {"type": "json_object"},
        "chat_template_kwargs": {
            "enable_thinking": False,
            "preserve_thinking": False
        }
    }
    try:
        data = _post_chat_completion(payload, timeout=90)
        msg = data["choices"][0]["message"]
        content = (msg.get("content") or "").strip()
        parsed = strip_thinking_and_extract_json(content)
        raw_en = str(parsed.get("0", ""))
        cleaned, stray = _clean_and_check_line(raw_en)
        if stray:
            print(f"      ⚠️ Single-line fallback still had untranslated text {stray}", flush=True)
        return cleaned
    except Exception as e:
        print(f"      ⚠️ Single-line fallback error: {e}", flush=True)
        return ""


def translate_chunk(
    text_list: list,
    max_retries: int = 3,
    enable_thinking: bool = True,
    reasoning_effort: str = "low",
    preserve_thinking: bool = False,
    context_lines: list = None,
    glossary: dict = None
) -> dict:
    """
    Sends a chunk of lines (e.g. 15 bubbles) to Qwen3.6-35B-A3B server and
    returns a dictionary mapping string index -> English translation.
    """
    if not text_list:
        return {}

    if not start_translation_server():
        return {str(i): "" for i in range(len(text_list))}

    user_prompt = _build_user_prompt(text_list, context_lines=context_lines, glossary=glossary)

    thinking_presence = [0.0, 0.1, 0.25]
    thinking_repeat = [1.0, 1.03, 1.06]
    last_parsed = {}

    for attempt in range(max_retries):
        idx_att = min(attempt, len(thinking_presence) - 1)
        payload = {
            "model": TRANS_MODEL_NAME,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": 0.6 if enable_thinking else 0.3,
            "top_p": 0.90 if enable_thinking else 0.85,
            "top_k": 20,
            "min_p": 0.05,
            "presence_penalty": thinking_presence[idx_att] if enable_thinking else 0.1,
            "repeat_penalty": thinking_repeat[idx_att] if enable_thinking else 1.0,
            "max_tokens": 6144 if enable_thinking else 2048,
            "chat_template_kwargs": {
                "enable_thinking": enable_thinking,
                "preserve_thinking": preserve_thinking
            }
        }
        # Only enforce JSON grammar when thinking is OFF (otherwise --reasoning-format none breaks <think>)
        if not enable_thinking:
            payload["response_format"] = {"type": "json_object"}

        try:
            data = _post_chat_completion(payload, timeout=300)
            msg = data["choices"][0]["message"]
            content = (msg.get("content") or "").strip()

            reasoning_trace = msg.get("reasoning_content") or msg.get("reasoning") or ""
            if reasoning_trace and "<think>" not in content:
                content = f"<think>\n{reasoning_trace}\n</think>\n\n{content}"

            if not content:
                raise ValueError("Empty content returned from Qwen3.6-35B-A3B")

            translations_dict = strip_thinking_and_extract_json(content)
            if translations_dict:
                last_parsed = translations_dict

            missing = [str(idx) for idx in range(len(text_list)) if str(idx) not in translations_dict]
            if missing and attempt < max_retries - 1:
                print(
                    f"      ⚠️ Missing JSON keys {missing} "
                    f"(presence={payload['presence_penalty']}, repeat={payload['repeat_penalty']}). "
                    f"Retrying ({attempt + 1}/{max_retries})...",
                    flush=True
                )
                time.sleep(1.5)
                continue

            break

        except Exception as e:
            print(f"      ⚠️ Translation Chunk Error (Attempt {attempt + 1}/{max_retries}): {e}", flush=True)
            if attempt < max_retries - 1:
                time.sleep(2)

    final_dict = {}
    for i, src_text in enumerate(text_list):
        key = str(i)
        raw_en = str(last_parsed.get(key, "")) if key in last_parsed else ""
        cleaned, stray = _clean_and_check_line(raw_en)

        if stray:
            print(f"      ⚠️ [{key}] Stripped untranslated text from output: {stray}", flush=True)

        needs_fallback = (
            (_has_translatable_chars(src_text) and (key not in last_parsed or not cleaned))
            or bool(stray)
        )
        if needs_fallback:
            fb = _fallback_single_line(src_text, context_lines=context_lines, glossary=glossary)
            if fb:
                cleaned = fb

        final_dict[key] = cleaned

    return final_dict


def translate_manga(
    text: str,
    target_lang: str = "en",
    source_lang: str = "auto",
    enable_thinking: bool = True,
    reasoning_effort: str = "low",
    preserve_thinking: bool = False,
    glossary: dict = None
) -> str:
    """Single-line legacy helper."""
    res = translate_chunk(
        [text],
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        preserve_thinking=preserve_thinking,
        glossary=glossary
    )
    return res.get("0", "")
