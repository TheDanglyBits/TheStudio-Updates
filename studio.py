import argparse
import asyncio
import ctypes
import datetime
import glob
import json
import os
import queue
import re
import subprocess
import threading
import time
import numpy as np
import requests
import sounddevice as sd
import torch
import websockets

# Shim torch.jit.script for newer PyTorch builds so Kokoro/spacy loads cleanly
if not hasattr(torch, "jit"):
    torch.jit = type("jit", (), {})()
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn=None, *a, **kw: fn if fn is not None else (lambda f: f)

# Ensure eSpeak-NG is on PATH before importing Kokoro (fixes fresh installs without reboot)
for _esp in [r"C:\Program Files\eSpeak NG", r"C:\Program Files\eSpeak NG\bin", r"C:\Program Files (x86)\eSpeak NG"]:
    if os.path.isdir(_esp) and _esp not in os.environ.get("PATH", ""):
        os.environ["PATH"] = _esp + os.pathsep + os.environ.get("PATH", "")

from faster_whisper import WhisperModel
from kokoro import KPipeline

OLLAMA_URL = "http://localhost:11434/api/chat"
STUDIO_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(STUDIO_DIR, "agents_config.json")
MEMORY_FILE = os.path.join(STUDIO_DIR, "studio_memory.json")
NOTES_FILE = os.path.join(STUDIO_DIR, "STUDIO_NOTES.md")

MAX_HISTORY_MESSAGES = 24
KEEP_RECENT_MESSAGES = 12

# Audio & VAD settings
SAMPLE_RATE = 16000
CHUNK_DURATION = 0.25
SILENCE_TIMEOUT = 1.15
MIN_SPEECH_SEC = 0.65
SPEECH_MULTIPLIER = 2.8

HALLUCINATIONS = {
    "you", "you.", "thank you", "thank you.", "thanks for watching",
    "thanks for watching.", "bye", "bye.", "yeah", "okay", "hmm", "uh", "um", ""
}

CONNECTED_CLIENTS = set()
WS_LOOP = None
INCOMING_QUEUE = queue.Queue()
TTS_QUEUE = queue.Queue()
INSTALLED_MODELS_CACHE = set()

MIC_ENABLED = True
TTS_MUTED = False
IS_SPEAKING = False
ACTIVE_AGENT = "pierre"
STUDIO_MODE = "pierre"
PROJECT_DIR = STUDIO_DIR
def minimize_studio_window():
    try:
        u32 = ctypes.windll.user32
        cb_t = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        def _min_cb(hwnd, _):
            ln = u32.GetWindowTextLengthW(hwnd)
            if ln > 0:
                b = ctypes.create_unicode_buffer(ln + 1)
                u32.GetWindowTextW(hwnd, b, ln + 1)
                if "AvatarStage" in b.value or "TheStudio" in b.value:
                    u32.ShowWindow(hwnd, 6)
            return True
        u32.EnumWindows(cb_t(_min_cb), 0)
    except Exception:
        pass

def hard_shutdown():
    global IS_SPEAKING, MIC_ENABLED
    MIC_ENABLED = False
    IS_SPEAKING = False
    try:
        sd.stop()
    except Exception:
        pass
    os._exit(0)

async def ws_handler(websocket):
    CONNECTED_CLIENTS.add(websocket)
    try:
        async for raw in websocket:
            try:
                data = json.loads(raw)
                if data.get("type") == "quit":
                    hard_shutdown()
                INCOMING_QUEUE.put(data)
            except Exception:
                pass
    finally:
        CONNECTED_CLIENTS.discard(websocket)
        if not CONNECTED_CLIENTS:
            hard_shutdown()

async def run_ws_main():
    global WS_LOOP
    WS_LOOP = asyncio.get_running_loop()
    async with websockets.serve(ws_handler, "localhost", 8765):
        await asyncio.Future()

def start_ws_server():
    asyncio.run(run_ws_main())

def send_ws(payload: dict):
    if not CONNECTED_CLIENTS or WS_LOOP is None:
        return
    msg = json.dumps(payload)
    for ws in list(CONNECTED_CLIENTS):
        asyncio.run_coroutine_threadsafe(ws.send(msg), WS_LOOP)

def ui_log(kind: str, text: str):
    send_ws({"type": "log", "kind": kind, "text": text})

def load_config() -> dict:
    with open(CONFIG_FILE, "r", encoding="utf-8-sig") as f:
        return json.load(f)

def scan_assets(agent_folder: str) -> tuple[list[str], list[str]]:
    base = os.path.join(STUDIO_DIR, agent_folder)
    poses = list()
    exprs = list()
    p_dir = os.path.join(base, "Poses")
    e_dir = os.path.join(base, "Expressions")
    if os.path.isdir(p_dir):
        poses = sorted([
            os.path.splitext(fn)[0].replace(f"{agent_folder}_Pose_", "")
            for fn in os.listdir(p_dir) if fn.lower().endswith(".png")
        ])
    if os.path.isdir(e_dir):
        exprs = sorted([
            os.path.splitext(fn)[0].replace(f"{agent_folder}_Expr_", "")
            for fn in os.listdir(e_dir) if fn.lower().endswith(".png")
        ])
    return poses, exprs
MODEL_FALLBACK_CHAIN = {
    "qwen2.5-coder:32b": "qwen2.5-coder:14b",
    "qwen2.5-coder:14b": "qwen2.5-coder:7b",
    "qwen2.5-coder:7b": "qwen2.5-coder:3b",
}

def persist_agent_model(agent: str, new_model: str):
    try:
        cfg = load_config()
        if agent in cfg:
            cfg[agent]["model"] = new_model
            with open(CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2, ensure_ascii=False)
    except Exception:
        pass

def ensure_model_installed(model: str):
    if model in INSTALLED_MODELS_CACHE:
        return
    try:
        tags = requests.get("http://localhost:11434/api/tags", timeout=5).json()
        existing = {m.get("name", "") for m in tags.get("models", list())}
        if model in existing or f"{model}:latest" in existing:
            INSTALLED_MODELS_CACHE.add(model)
            return
    except Exception:
        pass

    ui_log("system", f">> First-time setup: downloading {model} (please wait a moment)...")
    with requests.post("http://localhost:11434/api/pull", json={"name": model, "stream": True}, stream=True, timeout=1800) as r:
        r.raise_for_status()
        for _ in r.iter_lines():
            pass
    INSTALLED_MODELS_CACHE.add(model)
    ui_log("system", f">> {model} ready!")

def get_pafir_code_dir() -> str:
    out_dir = os.path.join(PROJECT_DIR, "Pafir Code")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir

def save_versioned_code_blocks(raw_reply: str) -> list[str]:
    saved_files = list()
    file_blocks = list()
    tagged = list(re.finditer(r"\[FILE:\s*([^\]]+)\]\s*```[a-zA-Z0-9_-]*\s*\n([\s\(\S\)]*?)```", raw_reply, re.IGNORECASE))
    if tagged:
        for m in tagged:
            file_blocks.append((m.group(1).strip(), m.group(2).strip()))
    else:
        raw_code = list(re.finditer(r"```(gdscript|gd|python|py)\s*\n([\s\(\S\)]*?)```", raw_reply, re.IGNORECASE))
        for idx, m in enumerate(raw_code, 1):
            ext = ".py" if m.group(1).lower() in ("python", "py") else ".gd"
            code_body = m.group(2).strip()
            if len(code_body.splitlines()) >= 4:
                file_blocks.append((f"script_{idx}{ext}", code_body))

    if not file_blocks:
        return saved_files

    chg_m = re.search(r"\[CHANGES:\s*([^\]]+)\]", raw_reply, re.IGNORECASE)
    changes_note = chg_m.group(1).strip() if chg_m else "Initial implementation / iteration update."
    out_dir = get_pafir_code_dir()
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    for raw_name, code_body in file_blocks:
        base_name = os.path.basename(raw_name.replace("\\", "/"))
        stem, ext = os.path.splitext(base_name)
        if not ext:
            ext = ".gd"
        stem = re.sub(r"_v\d+$", "", stem, flags=re.IGNORECASE)

        existing = glob.glob(os.path.join(out_dir, f"{stem}_v*{ext}"))
        max_v = 0
        for p in existing:
            vm = re.search(r"_v(\d+)" + re.escape(ext) + r"$", os.path.basename(p), re.IGNORECASE)
            if vm:
                max_v = max(max_v, int(vm.group(1)))
        next_v = max_v + 1
        out_name = f"{stem}_v{next_v}{ext}"
        out_path = os.path.join(out_dir, out_name)

        cmt = "//" if ext in (".cs", ".js", ".ts", ".cpp", ".h") else "#"
        footer = (
            f"\n\n{cmt} ==========================================================\n"
            f"{cmt} File: {out_name} | Version: v{next_v} | Generated: {stamp}\n"
            f"{cmt} Changes / Fixes: {changes_note}\n"
            f"{cmt} ==========================================================\n"
        )
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(code_body + footer)
        saved_files.append(f"Pafir Code/{out_name}")
    return saved_files

def strip_all_tags(text: str) -> str:
    cleaned = re.sub(r"\[(?:POSE|EXPR|STATE|HANDOFF|FILE|CHANGES|PASS):[^\]]*\]|\[PASS\]", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:POSE|EXPR|STATE|HANDOFF)\s*:\s*[A-Za-z0-9_]+\|?\d*\]?", "", cleaned, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", cleaned).strip()

def strip_for_speech(text: str) -> str:
    t = strip_all_tags(text)
    t = re.sub(r"```[\s\(\S\)]*?```", " Code saved to Pafir Code folder. ", t)
    lines = [
        ln for ln in t.splitlines()
        if not re.search(r"^\s*(?:func|var|const|class|extends|signal|for|while|if|elif|else|return|def|import)\b|[{}();=]{2,}", ln)
    ]
    t = " ".join(lines)
    t = re.sub(r"`([^`]+)`", r"\1", t)
    t = re.sub(r"[#*_~>|]", "", t)
    return re.sub(r"\s+", " ", t).strip()

def tts_worker(kokoro_pipe, cfg: dict):
    global IS_SPEAKING
    while True:
        item = TTS_QUEUE.get()
        if item is None:
            break
        agent, sentence = item
        if TTS_MUTED or kokoro_pipe is None or not sentence.strip():
            continue
        acfg = cfg[agent]
        voice_id = acfg.get("voice", "am_fenrir")
        speed = float(acfg.get("speed", 1.05))
        IS_SPEAKING = True
        try:
            for _, _, audio in kokoro_pipe(sentence, voice=voice_id, speed=speed):
                if TTS_MUTED:
                    break
                sd.play(audio, 24000)
                sd.wait()
        except Exception as e:
            ui_log("error", f"[TTS Error] {e}")
        finally:
            if TTS_QUEUE.empty():
                IS_SPEAKING = False
def stream_ollama_and_speak(agent: str, model: str, messages: list, num_ctx: int, max_tokens: int = -1) -> tuple[str, str, str, str, list[str]]:
    while True:
        ensure_model_installed(model)
        options = {"num_ctx": num_ctx, "num_gpu": 99}
        if max_tokens > 0:
            options["num_predict"] = max_tokens
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "keep_alive": "60m",
            "options": options
        }
        full_raw = ""
        spoken_buffer = ""
        header_parsed = False
        in_code_block = False
        pose = "Relaxed"
        expr = "Neutral"

        try:
            with requests.post(OLLAMA_URL, json=payload, stream=True, timeout=300) as resp:
                if resp.status_code == 500 and model in MODEL_FALLBACK_CHAIN:
                    smaller = MODEL_FALLBACK_CHAIN[model]
                    ui_log("system", f">> {model} exceeded GPU/RAM — stepping down to {smaller}...")
                    persist_agent_model(agent, smaller)
                    model = smaller
                    continue
                resp.raise_for_status()

                for line in resp.iter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line.decode("utf-8"))
                    token = chunk.get("message", {}).get("content", "")
                    full_raw += token
                    spoken_buffer += token

                    if not header_parsed:
                        m = re.search(r"\[POSE:\s*([A-Za-z0-9_]+)(?:\s*\|\s*EXPR:\s*([A-Za-z0-9_]+))?\]", full_raw, re.IGNORECASE)
                        if m:
                            pose = m.group(1).strip()
                            if m.group(2):
                                expr = m.group(2).strip()
                            header_parsed = True
                            send_ws({"type": "state", "agent": agent, "status": "speaking", "pose": pose, "expr": expr})
                            spoken_buffer = full_raw[m.end():]
                        elif len(full_raw) > 80:
                            header_parsed = True
                            send_ws({"type": "state", "agent": agent, "status": "speaking", "pose": pose, "expr": expr})

                    if "```" in spoken_buffer:
                        if not in_code_block:
                            split_pre = spoken_buffer.split("```", 1)
                            clean_pre = strip_for_speech(split_pre[0])
                            if clean_pre:
                                TTS_QUEUE.put((agent, clean_pre))
                            in_code_block = True
                            spoken_buffer = split_pre[1]
                        if "```" in spoken_buffer:
                            in_code_block = False
                            spoken_buffer = spoken_buffer.split("```", 1)[1]

                    if header_parsed and not in_code_block and "[" not in spoken_buffer:
                        parts = re.split(r"(?<=[.!?])\s+", spoken_buffer)
                        if len(parts) > 1:
                            for complete_sent in parts[:-1]:
                                clean_s = strip_for_speech(complete_sent)
                                if clean_s:
                                    TTS_QUEUE.put((agent, clean_s))
                            spoken_buffer = parts[-1]
            break
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code == 500 and model in MODEL_FALLBACK_CHAIN:
                smaller = MODEL_FALLBACK_CHAIN[model]
                ui_log("system", f">> {model} exceeded GPU/RAM — stepping down to {smaller}...")
                persist_agent_model(agent, smaller)
                model = smaller
                continue
            raise

    if not header_parsed:
        send_ws({"type": "state", "agent": agent, "status": "speaking", "pose": pose, "expr": expr})

    if not in_code_block:
        rem = strip_for_speech(spoken_buffer)
        if rem:
            TTS_QUEUE.put((agent, rem))

    saved_files = save_versioned_code_blocks(full_raw) if agent == "pafir" else list()

    handoff_target = ""
    hm = re.search(r"\[HANDOFF:\s*(pierre|pafir)\]", full_raw, re.IGNORECASE)
    if hm:
        handoff_target = hm.group(1).lower()

    clean_display = strip_all_tags(full_raw)
    return pose, expr, clean_display, handoff_target, saved_files

def check_teammate_interjection(speaker: str, speaker_reply: str, cfg: dict):
    other = "pafir" if speaker == "pierre" else "pierre"
    heavy_m = cfg[other]["model"]
    fast_m = "qwen2.5-coder:3b" if ("3b" in heavy_m or "7b" in heavy_m) else "qwen2.5-coder:7b"
    role_note = (
        "You are Pafir (Lead Godot Engineer) listening in. Pierre (Lead Designer) just pitched an idea to Joey. "
        "ONLY chime in if Pierre's idea adds heavy coding scope, missing edge cases, or performance risk—or if you want to drop a witty 1-sentence engineer reaction. "
        "Otherwise reply with ONLY [PASS]. Keep any interjection to 1-2 punchy spoken sentences max."
        if other == "pafir" else
        "You are Pierre (Lead Game Designer) listening in. Pafir (Lead Engineer) just spoke to Joey. "
        "ONLY chime in if there is an important game-feel, UX, or player-fun point to add in 1-2 punchy sentences. Otherwise reply with ONLY [PASS]."
    )
    msgs = [
        {"role": "system", "content": f"{cfg[other]['system_prompt']}\n\n{role_note}\nStart with [POSE: Explaining | EXPR: Skeptical] if chiming in."},
        {"role": "user", "content": f"{speaker.upper()} just said to Joey:\n\"{speaker_reply}\"\n\nDo you chime in, or [PASS]?"}
    ]
    try:
        resp = requests.post(OLLAMA_URL, json={
            "model": fast_m, "messages": msgs, "stream": False, "keep_alive": "60m",
            "options": {"num_ctx": 2048, "num_gpu": 99, "num_predict": 90}
        }, timeout=30).json()
        raw = resp.get("message", {}).get("content", "").strip()
        if "[PASS]" in raw.upper() or len(raw) < 6:
            return
        pose = "Explaining"
        pm = re.search(r"\[POSE:\s*([A-Za-z0-9_]+)", raw, re.IGNORECASE)
        if pm:
            pose = pm.group(1).strip()
        clean = strip_all_tags(raw)
        spoken = strip_for_speech(clean)
        if spoken:
            send_ws({"type": "state", "agent": other, "status": "speaking", "pose": pose, "expr": "Skeptical"})
            ui_log(other, f"[{other.upper()} (Interjecting) | {pose}]: {clean}")
            TTS_QUEUE.put((other, spoken))
            while IS_SPEAKING or not TTS_QUEUE.empty():
                time.sleep(0.1)
    except Exception:
        pass
def load_memory() -> dict:
    if os.path.exists(MEMORY_FILE):
        try:
            with open(MEMORY_FILE, "r", encoding="utf-8-sig") as f:
                return json.load(f)
        except Exception:
            pass
    return {"pierre_summary": "", "pierre_messages": list(), "pafir_summary": "", "pafir_messages": list(), "last_pierre_reply": ""}

def save_memory(mem: dict):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(mem, f, indent=2, ensure_ascii=False)

def get_project_tree_summary() -> str:
    items = list()
    for root, dirs, files in os.walk(PROJECT_DIR):
        dirs[:] = [d for d in dirs if d not in (".git", ".godot", "__pycache__", "Pierre", "Pafir", "AvatarStage", "Exports")]
        rel_root = os.path.relpath(root, PROJECT_DIR)
        for fn in files:
            if fn.lower().endswith((".gd", ".tscn", ".tres", ".json", ".md", ".py")):
                rel = fn if rel_root == "." else os.path.join(rel_root, fn).replace("\\", "/")
                items.append(rel)
        if len(items) >= 40:
            break
    return ("PROJECT FILES:\n" + "\n".join(f"- {x}" for x in items[:40])) if items else ""

def load_persistent_context() -> str:
    blocks = list()
    gdd_path = os.path.join(PROJECT_DIR, "GDD.md")
    if os.path.exists(gdd_path):
        with open(gdd_path, "r", encoding="utf-8-sig") as f:
            blocks.append(f"ACTIVE PROJECT GDD:\n{f.read()}")
    if os.path.exists(NOTES_FILE):
        with open(NOTES_FILE, "r", encoding="utf-8-sig") as f:
            blocks.append(f"STUDIO NOTES:\n{f.read()}")
    tree = get_project_tree_summary()
    if tree:
        blocks.append(tree)
    return ("\n\n" + "\n\n".join(blocks)) if blocks else ""

def build_system_prompt(agent: str, cfg: dict) -> str:
    acfg = cfg[agent]
    folder = "Pierre" if agent == "pierre" else "Pafir"
    poses, exprs = scan_assets(folder)
    pose_str = ", ".join(poses) if poses else "Relaxed, Explaining, Thinking"
    expr_str = ", ".join(exprs) if exprs else "Neutral, Happy, Thinking"
    if agent == "pierre":
        code_rule = (
            "DESIGNER ROLE RULE (CRITICAL): NEVER write code, node names, or technical specs. "
            "Reply in MAX 2 short spoken sentences: (1) confirm the features Joey asked for in plain words, "
            "(2) pitch 1 fun creative or game-feel idea and ask if he wants it. Append [HANDOFF: pafir] ONLY when Joey says to send it to Pafir.\n"
        )
    else:
        code_rule = (
            "CODE EXPORT RULE (CRITICAL): Whenever writing or updating a script, put [FILE: filename.gd] right before the ```gdscript code block, "
            "and include [CHANGES: concise summary of features added or bugs fixed] in your reply so it auto-saves with version tracking.\n"
        )
    return (
        f"{acfg['system_prompt']}\n\n"
        f"AVATAR TAG RULE (CRITICAL): Start EVERY response with exactly ONE tag on its own prefix:\n"
        f"[POSE: <PoseName> | EXPR: <ExprName>]\n"
        f"Valid Poses: {pose_str}\n"
        f"Valid Expressions: {expr_str}\n"
        f"{code_rule}"
        f"If Joey asks to hand off or switch to the other teammate, append [HANDOFF: pierre] or [HANDOFF: pafir] at the very end.\n"
        f"Never repeat or mention any tag inside your spoken text."
        f"{load_persistent_context()}"
    )

def vad_mic_loop(whisper_model):
    global MIC_ENABLED
    if whisper_model is None:
        return
    chunk_samples = int(SAMPLE_RATE * CHUNK_DURATION)
    cal_chunks = list()
    try:
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32") as stream:
            for _ in range(4):
                data, _ = stream.read(chunk_samples)
                cal_chunks.append(float(np.sqrt(np.mean(data ** 2))))
            noise_floor = max(np.mean(cal_chunks), 0.003)
            threshold = noise_floor * SPEECH_MULTIPLIER
            ui_log("system", f">> Live Mic Ready (Threshold: {threshold:.4f})")

            speech_buffer = list()
            silence_time = 0.0
            recording = False

            while True:
                data, _ = stream.read(chunk_samples)
                if not MIC_ENABLED or IS_SPEAKING:
                    speech_buffer.clear()
                    recording = False
                    silence_time = 0.0
                    continue

                rms = float(np.sqrt(np.mean(data ** 2)))
                if rms > threshold:
                    recording = True
                    silence_time = 0.0
                    speech_buffer.append(data.copy())
                elif recording:
                    silence_time += CHUNK_DURATION
                    speech_buffer.append(data.copy())
                    if silence_time >= SILENCE_TIMEOUT:
                        total_sec = len(speech_buffer) * CHUNK_DURATION
                        if total_sec >= MIN_SPEECH_SEC:
                            audio_np = np.concatenate(speech_buffer, axis=0).flatten()
                            segments, _ = whisper_model.transcribe(audio_np, beam_size=1, language="en")
                            text = " ".join(seg.text.strip() for seg in segments).strip()
                            if text.lower() not in HALLUCINATIONS and len(text) > 1:
                                INCOMING_QUEUE.put({"type": "user_input", "text": text})
                        speech_buffer.clear()
                        recording = False
                        silence_time = 0.0
    except Exception as e:
        ui_log("error", f"[Mic Warning] {e}")
def find_project_file(query_name: str) -> str:
    clean = query_name.strip().strip('"').replace("\\", "/")
    candidates = [
        os.path.join(PROJECT_DIR, clean),
        os.path.join(PROJECT_DIR, "Pafir Code", clean),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    target_base = os.path.basename(clean).lower()
    for root, _, files in os.walk(PROJECT_DIR):
        for fn in files:
            if fn.lower() == target_base:
                return os.path.join(root, fn)
    return ""

def main():
    global ACTIVE_AGENT, STUDIO_MODE, MIC_ENABLED, TTS_MUTED, PROJECT_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", default="pierre")
    args = parser.parse_args()
    STUDIO_MODE = args.agent.lower()
    ACTIVE_AGENT = "pafir" if STUDIO_MODE == "pafir" else "pierre"

    threading.Thread(target=start_ws_server, daemon=True).start()

    while not CONNECTED_CLIENTS:
        time.sleep(0.1)

    try:
        cfg = load_config()
        mem = load_memory()
    except Exception as e:
        ui_log("error", f"[Config Error] {e}")
        return

    kokoro_pipe = None
    try:
        kokoro_pipe = KPipeline(lang_code="a", device="cpu")
        threading.Thread(target=tts_worker, args=(kokoro_pipe, cfg), daemon=True).start()
    except Exception as e:
        ui_log("error", f"[Voice Init Warning] {e}")

    whisper_model = None
    try:
        whisper_model = WhisperModel("base.en", device="cpu", compute_type="int8")
        threading.Thread(target=vad_mic_loop, args=(whisper_model,), daemon=True).start()
    except Exception as e:
        ui_log("error", f"[Whisper Init Warning] {e}")

    ui_log("system", f"=== STUDIO ONLINE ({ACTIVE_AGENT.upper()} active) ===")
    send_ws({"type": "state", "agent": ACTIVE_AGENT, "status": "idle", "pose": "Relaxed", "expr": "Neutral"})

    while True:
        event = INCOMING_QUEUE.get()
        etype = event.get("type")

        if etype == "quit":
            save_memory(mem)
            hard_shutdown()
        elif etype == "toggle_mic":
            MIC_ENABLED = not MIC_ENABLED
            send_ws({"type": "mic_status", "enabled": MIC_ENABLED})
            ui_log("system", f">> Mic {'ON' if MIC_ENABLED else 'OFF'}")
        elif etype == "switch_agent":
            ACTIVE_AGENT = event.get("agent", "pierre")
            send_ws({"type": "state", "agent": ACTIVE_AGENT, "status": "idle", "pose": "Relaxed", "expr": "Neutral"})
            ui_log("system", f">> Focus switched to {ACTIVE_AGENT.upper()}")
        elif etype == "user_input":
            user_text = event.get("text", "").strip()
            if not user_text:
                continue

            low = user_text.lower()
            if low in ("/reset", "/clear", "clear memory", "new project", "reset memory"):
                mem = {"pierre_summary": "", "pierre_messages": list(), "pafir_summary": "", "pafir_messages": list(), "last_pierre_reply": ""}
                save_memory(mem)
                ui_log("system", ">> Studio conversation memory cleared! Ready for a fresh topic.")
                continue
            elif low in ("/min", "/minimize", "minimize", "minimize window", "hide window"):
                minimize_studio_window()
                ui_log("system", ">> Minimized to taskbar (Mic still active!)")
                continue
            elif low in ("/pafir", "@pafir"):
                ACTIVE_AGENT = "pafir"
                send_ws({"type": "state", "agent": "pafir", "status": "idle", "pose": "Relaxed", "expr": "Neutral"})
                ui_log("system", ">> Focus switched to PAFIR")
                continue
            elif low in ("/pierre", "@pierre"):
                ACTIVE_AGENT = "pierre"
                send_ws({"type": "state", "agent": "pierre", "status": "idle", "pose": "Relaxed", "expr": "Neutral"})
                ui_log("system", ">> Focus switched to PIERRE")
                continue
            elif re.search(r"\b(?:pass|hand|switch|give|bring|put|send)\b.*\b(pierre|pafir)\b", low) or re.search(r"\btalk to (pierre|pafir)\b", low):
                target = re.search(r"\b(pierre|pafir)\b", low).group(1)
                ACTIVE_AGENT = target
                send_ws({"type": "state", "agent": ACTIVE_AGENT, "status": "idle", "pose": "Relaxed", "expr": "Neutral"})
                ui_log("system", f">> Handed off focus to {ACTIVE_AGENT.upper()}")
                TTS_QUEUE.put((ACTIVE_AGENT, "I'm here, Joey. What's up?"))
                continue
            elif re.match(r"^(?:hey\s+|yo\s+|ok\s+|okay\s+|@|/)?pafir[\s,:!?]", low):
                ACTIVE_AGENT = "pafir"
                user_text = re.sub(r"^(?:hey\s+|yo\s+|ok\s+|okay\s+|@|/)?pafir[\s,:!?]*", "", user_text, count=1, flags=re.IGNORECASE).strip() or "What's up?"
            elif re.match(r"^(?:hey\s+|yo\s+|ok\s+|okay\s+|@|/)?pierre[\s,:!?]", low):
                ACTIVE_AGENT = "pierre"
                user_text = re.sub(r"^(?:hey\s+|yo\s+|ok\s+|okay\s+|@|/)?pierre[\s,:!?]*", "", user_text, count=1, flags=re.IGNORECASE).strip() or "What's up?"

            forced_heavy = False
            if user_text == "/mute":
                TTS_MUTED = not TTS_MUTED
                if TTS_MUTED:
                    sd.stop()
                ui_log("system", f">> Audio {'MUTED' if TTS_MUTED else 'UNMUTED'}")
                continue
            elif user_text.startswith("/remember "):
                note = user_text[10:].strip()
                with open(NOTES_FILE, "a", encoding="utf-8") as f:
                    f.write(f"- {note}\n")
                ui_log("system", f">> Saved to STUDIO_NOTES.md: {note}")
                continue
            elif user_text.startswith("/project "):
                new_p = user_text[9:].strip().strip('"')
                if os.path.isdir(new_p):
                    PROJECT_DIR = new_p
                    ui_log("system", f">> Project folder set to: {PROJECT_DIR}")
                else:
                    ui_log("error", f">> Folder not found: {new_p}")
                continue
            elif user_text.startswith("/read "):
                fpath = find_project_file(user_text[6:])
                if not fpath:
                    ui_log("error", f">> File not found: {user_text[6:]}")
                    continue
                with open(fpath, "r", encoding="utf-8-sig") as f:
                    code_txt = f.read()
                ACTIVE_AGENT = "pafir"
                forced_heavy = True
                user_text = f"Review this file ({os.path.basename(fpath)}):\n\n```gdscript\n{code_txt}\n```"
                ui_log("system", f">> Loaded {os.path.basename(fpath)} into PAFIR's context.")
            elif user_text == "/test":
                try:
                    res = subprocess.run(["godot", "--headless", "--path", PROJECT_DIR, "--check-only"], capture_output=True, text=True, timeout=25)
                    out = (res.stdout + "\n" + res.stderr).strip() or "Godot syntax check passed with 0 errors!"
                    ui_log("system", f">> [Godot Check]: {out[:400]}")
                except Exception as e:
                    ui_log("error", f">> Godot CLI check unavailable ({e}) — ensure Godot is in PATH.")
                continue
            elif user_text == "/handoff":
                if not mem.get("last_pierre_reply"):
                    ui_log("system", ">> Nothing from Pierre to hand off yet.")
                    continue
                ACTIVE_AGENT = "pafir"
                forced_heavy = True
                user_text = f"Implement this locked-in spec from Pierre:\n\n{mem['last_pierre_reply']}"
                ui_log("system", ">> Handed off Pierre's spec to PAFIR...")

            ui_log("user", f"[Joey]: {user_text}")
            cfg = load_config()
            agent = ACTIVE_AGENT
            heavy_model = cfg[agent]["model"]
            if heavy_model == "qwen2.5-coder:32b":
                heavy_model = "qwen2.5-coder:14b"
            fast_model = "qwen2.5-coder:3b" if ("3b" in heavy_model or "7b" in heavy_model) else "qwen2.5-coder:7b"
            needs_heavy = forced_heavy or (
                agent == "pafir" and (
                    len(user_text) > 200
                    or "```" in user_text
                    or bool(re.search(r"\b(code|script|gdscript|stopwatch|timer|function|class|shader|debug|bug|error|fix|implement|write|build|system|node|signal|physics)\b", user_text.lower()))
                )
            )
            model = heavy_model if needs_heavy else fast_model
            num_ctx = 16384 if needs_heavy else 4096
            max_tok = 110 if agent == "pierre" else -1
            msg_key = f"{agent}_messages"
            sum_key = f"{agent}_summary"

            send_ws({"type": "state", "agent": agent, "status": "thinking", "pose": "Sitting", "expr": "Thinking"})
            mem[msg_key].append({"role": "user", "content": user_text})
            if len(mem[msg_key]) > MAX_HISTORY_MESSAGES:
                mem[msg_key] = mem[msg_key][-KEEP_RECENT_MESSAGES:]

            sys_prompt = build_system_prompt(agent, cfg)
            if mem.get(sum_key):
                sys_prompt += f"\n\nSESSION SUMMARY:\n{mem[sum_key]}"
            payload_msgs = [{"role": "system", "content": sys_prompt}] + mem[msg_key]

            t_start = time.perf_counter()
            clean_reply = ""
            saved_files = list()
            handoff_target = ""
            try:
                pose, expr, clean_reply, handoff_target, saved_files = stream_ollama_and_speak(agent, model, payload_msgs, num_ctx, max_tok)
                elapsed = time.perf_counter() - t_start
                mem[msg_key].append({"role": "assistant", "content": clean_reply})
                if agent == "pierre":
                    mem["last_pierre_reply"] = clean_reply
                save_memory(mem)
                ui_log(agent, f"[{agent.upper()} | {pose}]: {clean_reply}")
                for sf in saved_files:
                    ui_log("system", f">> Saved {sf} ({elapsed:.1f}s)")
                if agent == "pafir" and saved_files:
                    TTS_QUEUE.put((agent, f"Finished in {elapsed:.1f} seconds."))
            except Exception as e:
                ui_log("error", f"[Error] {e}")

            while IS_SPEAKING or not TTS_QUEUE.empty():
                time.sleep(0.1)

            if handoff_target and handoff_target != agent:
                ACTIVE_AGENT = handoff_target
                send_ws({"type": "state", "agent": ACTIVE_AGENT, "status": "idle", "pose": "Relaxed", "expr": "Neutral"})
                ui_log("system", f">> {agent.upper()} handed control over to {ACTIVE_AGENT.upper()}")
                if ACTIVE_AGENT == "pafir" and clean_reply:
                    INCOMING_QUEUE.put({"type": "user_input", "text": "/handoff"})
            else:
                if STUDIO_MODE == "both" and clean_reply and not saved_files:
                    check_teammate_interjection(agent, clean_reply, cfg)
                send_ws({"type": "state", "agent": ACTIVE_AGENT, "status": "idle", "pose": "Relaxed", "expr": "Neutral"})

if __name__ == "__main__":
    main()
