#!/usr/bin/env python3
"""mg_server.py --port N [--host H] [--alias A] --model GLIMMER.gguf [-c CTX] --engine mg --tok m5n_tok   (20 Dec 2026)

An OpenAI-compatible HTTP server for Meta's Muse Glimmer 1.5 30B on engine-mg, also answering what a llama-server client (our
node and bridge) asks: /health (loaded: false while the engine loads), /props, /slots, /tokenize, /apply-template, /metrics,
/v1/models and /v1/chat/completions with and without "stream". Made from engine-m5n's m5n_server.py by make_mg_server.py.

- The engine is `mg --serve --native MODEL --max-context CTX`, q4e's line protocol on its stdin / stdout (q4e_serve.hpp): token
  ids only. It keeps one conversation and goes on from the longest prefix a new prompt shares with it.
- The prompt is the GGUF's own Jinja chat template (Glimmer's: <|start|>ROLE<|message|>...<|eot|>, the system part with the
  reasoning strength low / medium / high / xhigh, tools as JSON schemas and atem calls), rendered as transformers does (sandboxed,
  trim_blocks, lstrip_blocks, tojson without ASCII escapes; the {% generation %} tags dropped) with an empty bos_token: the
  tokenizer adds <|begin_of_text|>.
- Tokens come from m5n_tok (llama.cpp's tokenizer, the vocabulary only, a process that stays up); text back from the GGUF's
  vocabulary (GPT-2 byte level).
- The reply is a run of messages <|start|>assistant to=RECIPIENT<|message|>BODY<|eom|>: to=self streams as reasoning_content,
  to=commentary and to=user as content, any other recipient is a tool call (an <atem:function_calls> block: its parameters typed
  by the tool's schema). <|eot|> or <|end_of_text|> ends the turn.
- Effort: reasoning_effort or chat_template_kwargs.reasoning_effort; none / minimal / low -> low, medium -> medium, high -> high,
  xhigh / max -> xhigh; none given: MG_EFFORT (high; the template's own default is xhigh).
- Sampling: the request's temperature, top_p, top_k, min_p, penalties and seed; none given: the GGUF's (temperature 1.0, top_p 0.95,
  top_k 64; MG_TEMP, MG_TOP_P, MG_TOP_K).
- One generation at a time; the others wait (SSE comments while they do). A client that leaves stops its generation.
- Pictures (--mmproj): mg_vis encodes them on the CPU (llama.cpp's mtmd, Glimmer's projector); the engine reads the rows as
  GENI. SIGTERM stops the engine, the tokenizer and the encoder.
"""
import argparse
import base64
import codecs
import ctypes
import json
import os
import queue
import re
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
import hashlib
import hmac
import pathlib
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--alias", default="muse-glimmer-1.5")
ap.add_argument("--model", required=True)
ap.add_argument("-c", "--ctx", type=int, default=262144)
ap.add_argument("--engine", required=True, help="engine-mg's mg")
ap.add_argument("--tok", required=True, help="m5n_tok (the tokenizer that stays up)")
ap.add_argument("--drafter", default=os.environ.get("MG_DRAFTER", ""), help="the model's DFlash 2 drafter (GGUF): drafts checked in windows, the replies stay the same")
ap.add_argument("--mmproj", default="", help="the model's vision projector (mmproj GGUF): pictures, encoded by mg_vis (CPU by default; --vis-gpu puts the projector on a third GPU (CUDA device 2))")
ap.add_argument("--vis", default="", help="mg_vis (default: beside this server; mg_vis-gpu with --vis-gpu)")
ap.add_argument("--vis-gpu", action="store_true", default=os.environ.get("MG_VIS_GPU", "").lower() in ("1", "true", "yes", "on"),
                help="encode pictures on a third GPU (CUDA device 2) with mg_vis-gpu (CUDA sm_60 build, CUDA_VISIBLE_DEVICES=2); default: CPU mg_vis")
ap.add_argument("--vis-threads", type=int, default=int(os.environ.get("MG_VIS_THREADS", "14")))
ap.add_argument("--vis-max-tokens", type=int, default=int(os.environ.get("MG_VIS_MAX_TOKENS", "1024")),
                help="a picture's most encoder rows (a bigger one is scaled down: the CPU encode takes about 112 ms a row)")
ap.add_argument("--no-webui", action="store_true")
A, _unknown = ap.parse_known_args()
API_KEY = pathlib.Path(os.environ["MG_API_KEY_FILE"]).read_text().strip()
if not API_KEY: raise RuntimeError("empty API key")
LEGACY_DIGEST=hashlib.sha256(("Bearer "+API_KEY).encode()).digest()
def second_digest():
    try:
        path=pathlib.Path(os.environ.get("MG_PRIVATE_DIGEST",str(pathlib.Path(__file__).with_name("private.digest"))))
        if not path.is_file() or path.is_symlink() or path.stat().st_mode & 0o077 or path.stat().st_uid!=os.getuid():return None
        v=bytes.fromhex(path.read_text().strip())
        if len(v)==32 and v!=LEGACY_DIGEST and v!=hashlib.sha256(b"Bearer ").digest():return v
    except (OSError,ValueError):pass
    return None
SECOND=second_digest()
TRACE_PRIVATE=os.environ.get("TTFT_AUDIT")=="1"


import gguf  # noqa: E402  (llama.cpp's gguf-py, in the venv that runs this)
import jinja2  # noqa: E402
import jinja2.sandbox  # noqa: E402

EOS, T_EOM, T_EOT, T_START, T_MESSAGE = 200001, 200007, 200008, 200022, 200023
EFFORT = {"none": "low", "off": "low", "minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh",
          "max": "xhigh", "maximum": "xhigh"}
EFFORT_DEFAULT = os.environ.get("MG_EFFORT", "high")
TEMP_DEFAULT = float(os.environ.get("MG_TEMP", "1.0"))
TOP_P_DEFAULT = float(os.environ.get("MG_TOP_P", "0.95"))
TOP_K_DEFAULT = int(os.environ.get("MG_TOP_K", "64"))
KEEPALIVE_SECONDS = 15
QUEUE_SECONDS = 3600
# The engine (src/q4e_serve.cpp) refuses a GEN unless prompt + max_new + 8 fit the context: the server keeps the same
# 8 positions free, so a shortened answer is never refused, and a prompt with no room left gets a 400 (#74).
ENGINE_SPARE = 8

r = gguf.GGUFReader(A.model)
f = r.fields["tokenizer.ggml.tokens"]
TOKS = [bytes(f.parts[i]).decode("utf-8") for i in f.data]
tt = r.fields["tokenizer.ggml.token_type"]
TYPES = [int(tt.parts[i][0]) for i in tt.data]
tf = r.fields.get("tokenizer.chat_template")
TEMPLATE = bytes(tf.parts[tf.data[0]]).decode("utf-8")
TEMPLATE = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", TEMPLATE)   # transformers' assistant-mask tags: no output
del r, f, tt, tf
CONTROL = {i for i, t in enumerate(TYPES) if t == 3}
bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
cs, n_ = bs[:], 0
for b in range(256):
    if b not in bs:
        bs.append(b)
        cs.append(256 + n_)
        n_ += 1
BYTEDEC = {chr(c): b for b, c in zip(bs, cs)}


def token_bytes(i):
    t = TOKS[i]
    return t.encode() if i in CONTROL else bytes(BYTEDEC.get(ch, ord("?")) for ch in t)


# ------------------------------------------------------------------ the template
def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def _raise(msg):
    raise jinja2.exceptions.TemplateError(msg)


_env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
_env.filters["tojson"] = _tojson
_env.globals["raise_exception"] = _raise
_env.globals["strftime_now"] = lambda f: time.strftime(f)
TMPL = _env.from_string(TEMPLATE)


def _part_text(p):
    if not isinstance(p, dict):
        return {"type": "text", "text": str(p)}
    ty = p.get("type")
    if ty in ("text", "input_text", "output_text"):
        return {"type": "text", "text": p.get("text") or ""}
    if ty in ("image_url", "image", "input_image"):
        return {"type": "text", "text": "[image: this server was started without --mmproj]"}
    if ty == "thinking":
        return {"type": "thinking", "thinking": p.get("thinking") or ""}
    return {"type": "text", "text": p.get("text") or json.dumps(p, ensure_ascii=False)}


def clean_messages(messages):
    out = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        m = dict(m)
        role = m.get("role") or "user"
        if role == "developer":
            role = "system"
        m["role"] = role
        c = m.get("content")
        if isinstance(c, list):
            m["content"] = [_part_text(p) for p in c]
            if role != "assistant":   # thinking parts only in the assistant's messages
                m["content"] = [p if p["type"] == "text" else {"type": "text", "text": p.get("thinking", "")} for p in m["content"]]
        elif c is not None and not isinstance(c, str):
            m["content"] = json.dumps(c, ensure_ascii=False)
        if role == "assistant":
            calls = []
            for i, tc in enumerate(m.get("tool_calls") or []):
                fn = (tc or {}).get("function") or {}
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except ValueError:
                        args = {"arguments": args}
                if not isinstance(args, dict):
                    args = {"value": args}
                calls.append({"id": tc.get("id") or f"call_{i}", "type": "function",
                              "function": {"name": fn.get("name") or "", "arguments": args}})
            if calls:
                m["tool_calls"] = calls
        out.append(m)
    return out


def opencode_title(body):
    # Only the known plain-text OpenCode title schema. Any change falls back.
    if os.environ.get("MG_QUICK_TITLE") != "1" or body.get('stream') is not True:
        return False
    if set(body) - {'model','messages','stream','stream_options','seed','reasoning_effort',
                    'temperature','top_p','top_k','min_p','chat_template_kwargs'}:
        return False
    if body.get('model') not in ('muse-glimmer-1.5','muse-glimmer-1.5-30b'):
        return False
    opts = body.get("chat_template_kwargs")
    if not isinstance(opts, dict):
        return False
    if body.get('reasoning_effort')!='xhigh' or {k:v for k,v in opts.items() if k!="current_date"}!={'reasoning_effort':'xhigh'}:
        return False
    msgs=body.get('messages')
    if not isinstance(msgs,list) or len(msgs)!=2:
        return False
    for m,role in zip(msgs,('system','user')):
        if not isinstance(m,dict) or set(m)!={'role','content'} or m.get('role')!=role or not isinstance(m.get('content'),str):
            return False
    user=msgs[1]['content']
    return (user.startswith('Here is the first message of the conversation:\n\n<message>\n')
            and user.endswith('\n</message>\n\nReply with only the title.')
            and len(msgs[0]['content'])==1806
            and hashlib.sha256(json.dumps(msgs[0]['content']).encode()).hexdigest()=='67a5316ff81da23340b7f8c321a7ebb2cac3286dc35a6698475be37dbcae9180')


def effort_of(body):
    if opencode_title(body):return "low"
    v = body.get("reasoning_effort")
    if v is None:
        v = (body.get("chat_template_kwargs") or {}).get("reasoning_effort")
    if v is None and isinstance(body.get("reasoning"), dict):
        v = body["reasoning"].get("effort")
    return EFFORT.get(str(v).lower(), EFFORT_DEFAULT) if v is not None else EFFORT.get(EFFORT_DEFAULT, "high")


def date_of(body):
    # Caller supplies a stable ISO date per thread. Never infer identity from text.
    opts = body.get("chat_template_kwargs") or {}
    if not isinstance(opts, dict):
        raise ValueError("Invalid chat_template_kwargs")
    val = opts.get("current_date")
    if val is None or (isinstance(val, str) and not val.strip()):
        val = os.environ.get("MG_CURRENT_DATE", "")
    if not isinstance(val, str):
        raise ValueError("Expected YYYY-MM-DD")
    val = val.strip()
    if not val:
        return None
    import datetime
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", val):
        raise ValueError("Expected YYYY-MM-DD")
    return datetime.date.fromisoformat(val).isoformat()


def render(messages, tools, effort, bos="", response_format=None, current_date=None):
    tl = []
    for t in tools or []:
        if isinstance(t, dict) and t.get("type", "function") == "function":
            fn = t.get("function", t)
            tl.append({"type": "function", "function": {"name": fn.get("name"), "description": fn.get("description") or "",
                                                         "parameters": fn.get("parameters") or {}}})
    kw = {"response_format": response_format} if isinstance(response_format, dict) else {}
    if current_date is not None:
        kw["current_date"] = current_date
    return TMPL.render(messages=clean_messages(messages), tools=tl or None, reasoning_effort=effort, bos_token=bos,
                       add_generation_prompt=True, **kw)


# ------------------------------------------------------------------ the tokenizer (m5n_tok, kept up)
def _pdeath():
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)   # PR_SET_PDEATHSIG: this server gone, the child goes
    except Exception:
        pass


class Tok:
    def __init__(self):
        self.lock = threading.Lock()
        self.p = None

    def ids(self, text, bos, owner=0):
        b = text.encode("utf-8")
        with self.lock:
            if self.p is None or self.p.poll() is not None:
                # no PR_SET_PDEATHSIG here: it fires when the THREAD that started the child ends (a request's), and the next
                # request found the tokenizer killed under it (19 Dec). m5n_tok ends by itself when its stdin closes.
                self.p = subprocess.Popen([A.tok, "--model", A.model], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          env=dict(os.environ, CUDA_VISIBLE_DEVICES="", M5N_TOK_CACHE_MIB="0"))
                ready = self.p.stdout.readline()
                if not ready.startswith(b"ready"):
                    raise RuntimeError("m5n_tok did not start")
            scope = f" o={owner}" if type(owner) is int and owner in (1, 2) else ""
            self.p.stdin.write(f"{len(b)} {1 if bos else 0}{scope}\n".encode() + b)
            self.p.stdin.flush()
            ans = self.p.stdout.readline().split()
        if not ans or ans[0] != b"ok":
            raise RuntimeError("m5n_tok: " + b" ".join(ans[:8]).decode("utf-8", "replace"))
        return [int(x) for x in ans[1:]]


TOK = Tok()


# ------------------------------------------------------------------ pictures (--mmproj; 22 Dec): mg_vis kept up, the engine's GENI
IMG_PAD = 202047                   # < |reserved_special_token_2047|>: the engine's image_pad; a picture is a run of them (never
                                   # emitted for text: a run of a real byte token like 10 could hide in ordinary text). The engine
                                   # gives each cell its row from the encoder's file.
IMG_RE = re.compile("(\\d+)")   # a picture's place in the rendered prompt (private-use characters around its index)


def _as_stb_friendly(data):
    """JPEGs re-encoded as PNG before mg_vis sees them. mg_vis's mtmd tries stb_image first; stb rejects some JPEGs
    (a progressive gd-jpeg: 'bad huffman code'), and its ffmpeg/video fallback then drops a still image under
    -vf fps=4 (0 frames) so mtmd_tokenize yields only a 'Video:' text chunk -> 'no picture chunk'. PNG re-encode
    keeps the decoded pixels losslessly and stb decodes PNG fine. Non-JPEGs pass through; a Pillow failure passes
    the original through too."""
    if len(data) < 3 or data[:3] != b"\xff\xd8\xff":
        return data
    try:
        import io
        from PIL import Image
        im = Image.open(io.BytesIO(data))
        im.load()
        if im.mode == "P":
            im = im.convert("RGBA" if "transparency" in im.info else "RGB")
        elif im.mode not in ("RGB", "RGBA", "L"):
            im = im.convert("RGB")
        out = io.BytesIO()
        im.save(out, "PNG")
        return out.getvalue()
    except Exception:
        return data


def _img_source(p):
    v = p.get("image_url", p.get("image", p.get("url")))
    if isinstance(v, dict):
        v = v.get("url", v.get("data"))
    if not isinstance(v, str) or not v:
        raise ValueError("an image part without a url")
    if v.startswith("data:"):
        head, _, b64 = v.partition(",")
        if ";base64" not in head:
            raise ValueError("an image data: URL that is not base64")
        return base64.b64decode(b64)
    raise ValueError("images are taken as data: URLs only")


def take_images(messages):
    """The messages with each picture replaced by a text marker (its index), and the pictures' bytes in that order."""
    pics, out = [], []
    for m in messages or []:
        if isinstance(m, dict) and isinstance(m.get("content"), list):
            parts = []
            for p in m["content"]:
                if isinstance(p, dict) and p.get("type") in ("image_url", "image", "input_image"):
                    pics.append(_img_source(p))
                    parts.append({"type": "text", "text": f"\ue000{len(pics)-1}\ue001"})
                elif isinstance(p, dict) and p.get("type") in VIDEO_TYPES:
                    pics.append(video_source(p))
                    parts.append({"type": "text", "text": f"{len(pics) - 1}"})
                else:
                    parts.append(p)
            m = dict(m, content=parts)
        out.append(m)
    return out, pics


class Vis:
    """mg_vis (the picture encoder), kept up; a picture's rows cached by its bytes' hash (a conversation's next turn
    sends the same picture again: no second encode). CPU mg_vis by default; --vis-gpu uses mg_vis-gpu on a third GPU (CUDA device 2)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.p = None
        self.dir = tempfile.mkdtemp(prefix="m5n-vis-", dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
        self.cache = {}   # sha -> (path, n, post ids); insertion order = age
        self.exe = A.vis or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "mg_vis-gpu" if A.vis_gpu else "mg_vis")

        # Adapted from upstream #104. Same watchdog for images and frame pairs.
        self.timeout = float(os.environ.get("MG_VIS_TIMEOUT", "30" if A.vis_gpu else "300"))
        if not 0 < self.timeout <= 86400:
            raise ValueError("Invalid MG_VIS_TIMEOUT")

    def _line(self, timeout):
        end = time.monotonic() + timeout
        buf = bytearray()
        while len(buf) < 1024 * 1024:
            left = end - time.monotonic()
            if left <= 0 or not select.select([self.p.stdout], [], [], left)[0]:
                break
            part = os.read(self.p.stdout.fileno(), 4096)
            if not part:
                break
            buf.extend(part)
            if b"\n" in part:
                # One request outstanding under self.lock. No second response expected.
                if buf.count(b"\n") == 1 and buf.endswith(b"\n"):
                    return bytes(buf[:-1])
                break
        raise RuntimeError("Vision encoder timed out, exited or returned an invalid line")

    def _drop(self):
        child = self.p
        if child is None:
            return
        try:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=2)
        finally:
            child.stdin.close()
            child.stdout.close()
            if child.poll() is not None:
                self.p = None

    def encode(self, data, video=False,owner=0):
        sha = hashlib.sha256(b"glimmer-pair-v1\0"+data if video else data).hexdigest()
        scoped=str(owner)+"-"+sha
        with self.lock:
            if scoped in self.cache:
                self.cache[scoped] = self.cache.pop(scoped)
                return sha, self.cache[scoped]
            if self.p is None or self.p.poll() is not None:
                self._drop()
                cmd = [self.exe, "--model", A.model, "--mmproj", A.mmproj, "--threads", str(A.vis_threads),
                       "--max-tokens", str(A.vis_max_tokens)]
                if A.vis_gpu:
                    cmd.append("--gpu")
                self.p = subprocess.Popen(cmd, bufsize=0,
                                          stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          env=dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get("MG_VISION_GPU","2") if A.vis_gpu else "", LD_LIBRARY_PATH=os.path.join(os.environ["MG_RUNTIME"], "lib-cuda" if A.vis_gpu else "lib")+":/usr/local/cuda-12.9/lib64"))
                try:
                    if self._line(120) != b"ready":
                        raise RuntimeError("mg_vis did not start")
                except Exception:
                    self._drop()
                    raise
            pic = os.path.join(self.dir, scoped + (".pair" if video else ".img"))
            rows = os.path.join(self.dir, scoped + ".sve")
            try:
                with open(pic, "wb") as f:
                    f.write(data if video else _as_stb_friendly(data))
                request = f"{rows}\t{pic}\n".encode()
                if self.p.stdin.write(request) != len(request):
                    raise RuntimeError("Short write to vision encoder")
                ans = self._line(self.timeout).decode("utf-8", "replace").split()
                if len(ans) < 4 or ans[0] != "ok":
                    raise RuntimeError("mg_vis: " + " ".join(ans[1:12]))
                npre = int(ans[3])
                if not 0 <= npre <= len(ans)-4 or int(ans[1]) <= 0:
                    raise RuntimeError("Invalid vision response")
                ent = (rows, int(ans[1]), [int(x) for x in ans[4:4 + npre]], [int(x) for x in ans[4 + npre:]])
            except Exception:
                self._drop()
                pathlib.Path(rows).unlink(missing_ok=True)
                raise
            finally:
                pathlib.Path(pic).unlink(missing_ok=True)
            print(f"mg_server: a picture, {ent[1]} rows in {ans[2]} ms", file=sys.stderr, flush=True)
            self.cache[scoped] = ent
            while len(self.cache) > 32:
                old = next(iter(self.cache))
                try:
                    os.unlink(self.cache.pop(old)[0])
                except OSError:
                    pass
            return sha, ent


VIS = None


# Authenticated data URLs only. Decode once per clip, stream each pair into GENI.
MEDIA_LOCK = threading.Lock()
VIDEO_TYPES = ("video_url","input_video","video")
def video_source(part):
    url = part.get("video_url", part.get("video", part.get("url")))
    if isinstance(url, dict):
        url = url.get("url")
    if not isinstance(url,str) or not re.match(r"^data:video/(?:mp4|quicktime|webm|x-matroska);base64,",url,re.I):
        raise ValueError("Expected a base64 video data URL (MP4, MOV or WebM). Remote URLs and paths are disabled.")
    try:
        blob = base64.b64decode(url.split(",",1)[1],validate=True)
    except (ValueError,TypeError):
        raise ValueError("Invalid video base64") from None
    if not 0<len(blob)<=64*1024*1024:
        raise ValueError("Video size must be between 1 byte and 64 MiB")
    return ("video",blob)

def pairs(blob):
    decoder = pathlib.Path(__file__).resolve().with_name('decoder.py')
    with tempfile.TemporaryDirectory(prefix="clip-") as tmp:
        try:
            p = subprocess.run([sys.executable, "-I", str(decoder)], input=blob, cwd=tmp,
                               env={"PATH":"/usr/bin:/bin","LANG":"C.UTF-8"},
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=90, check=True)
            stamps=json.loads(p.stdout)
        except (subprocess.SubprocessError,ValueError):
            raise ValueError("Video decode failed. Try H.264 MP4 or VP9 WebM, up to 1080p, 2 minutes and 7200 frames.") from None
        if not 2<=len(stamps)<=48 or len(stamps)%2:
            raise ValueError("Unexpected video frame count")
        print("mg_server: video, %d pairs, timestamps %s" % (len(stamps)//2,stamps[::2]),file=sys.stderr,flush=True)
        for i,t in enumerate(stamps[::2]):
            yield t, (pathlib.Path(tmp)/(str(i)+'.pair')).read_bytes()

def prompt_ids(text,pics,owner):
    if not pics:
        return TOK.ids(text,True,owner),None,None
    if VIS is None:
        raise ValueError("This server needs --mmproj for visual input")
    parts=IMG_RE.split(text)
    if parts[1::2]!=list(map(str,range(len(pics)))):
        raise ValueError("Media markers changed during rendering")
    if sum(isinstance(p,tuple) for p in pics)>2 or len(pics)>32:
        raise ValueError("At most 2 videos and 32 media items per request")
    with MEDIA_LOCK:
        ids,keys=[],[]
        emb = tempfile.NamedTemporaryFile(prefix="geni-", suffix=".sve", dir=VIS.dir, delete=False)
        def append(data, video=False):
            sha,(rows,n,pre,post)=VIS.encode(data,video,owner)
            if video and (pre or post):
                raise RuntimeError("Video frame pair cannot have image tags")
            ids.extend(pre+[IMG_PAD]*n+post)
            keys.append(sha[:16])
            with open(rows,'rb') as g:
                import shutil
                shutil.copyfileobj(g,emb)
        try:
            with emb:
                for j,piece in enumerate(parts):
                    if not j%2:
                        if piece or j==0:
                            chunk=TOK.ids(piece,j==0,owner)
                            if IMG_PAD in chunk:
                                raise ValueError("Reserved image token in prompt")
                            ids.extend(chunk)
                        continue
                    item=pics[int(piece)]
                    if isinstance(item,tuple):
                        start,sep,end=[TOK.ids(t,False,owner) for t in ("<|vid_start|>","<|vid_frame_separator|>","<|vid_end|>")]
                        if (start,sep,end)!=([200082],[200087],[200083]):
                            raise ValueError("Requires the Muse Glimmer 1.5 video vocabulary")
                        ids.extend(start)
                        for k,(t,data) in enumerate(pairs(item[1])):
                            if k:
                                ids.extend(sep)
                            ids.extend(TOK.ids(f"Time: {t:.1f}s",False,owner))
                            append(data,True)
                        ids.extend(end)
                    else:
                        append(item)
                if len(ids)+ENGINE_SPARE+1>=A.ctx:
                    raise ValueError("Visual prompt exceeds the configured context")
            return ids,emb.name,keys
        except BaseException:
            pathlib.Path(emb.name).unlink(missing_ok=True)
            raise


# ------------------------------------------------------------------ the engine (q4e's line protocol)
STATE = {"ready": False, "busy": False, "n_total": 0, "n_cache": 0, "n_done": 0, "n_decoded": 0, "requests": 0, "t_start": 0.0,
         "info": ""}
TOTALS = {"prompt_tokens": 0, "prompt_seconds": 0.0, "cached_tokens": 0, "predicted": 0, "predicted_seconds": 0.0}
LOCK = threading.Lock()

# Advisory boundaries only. The engine still checks the complete saved tokens
# and state, keyed solely by the authenticated identity.
def stable_end6(ids, msgs, tools, body, owner):
    if os.getenv("MG_HINT6")!="1" or not tools or not 4096<len(ids)<=131328:
        return 0
    try:
        first=next(i for i,m in enumerate(msgs) if m["role"]=="user")
        if not all(m["role"] in ("system","developer") for m in msgs[:first]):
            return 0
        probe=msgs[:first]+[dict(role="user",content="\u2206")]
        ref=TOK.ids(render(probe,tools,effort_of(body),"",body.get("response_format"),date_of(body)),True,owner)
        same=next((i for i,(x,y) in enumerate(zip(ids,ref)) if x!=y),min(len(ids),len(ref)))
        return same if same>=4096 else 0
    except (KeyError,TypeError,ValueError,StopIteration,RuntimeError,jinja2.exceptions.TemplateError):
        return 0

class Admission:
    """Read Linux pressure counters at each slot acquisition. The client has no override."""
    def __init__(self):
        self.previous=None
        self.quiet_until=0.0
        self.min_since_ready=10
        self.shrink_until=0.0
        self.last_stall=None
    def read(self):
        mem={}
        with open('/proc/meminfo') as fh:
            for ln in fh:
                k,v=ln.split(':',1)
                if k in ('MemAvailable','SwapFree','SwapTotal'):mem[k]=int(v.split()[0])
        with open('/proc/vmstat') as fh:
            vm=dict(ln.split() for ln in fh)
        with open('/proc/pressure/memory') as fh:
            full=next(ln for ln in fh if ln.startswith('full '))
        psi=dict(x.split('=') for x in full.split()[1:])
        return (mem['MemAvailable'],mem['SwapFree'],mem['SwapTotal'],int(vm['pswpout']),int(vm['pswpin']),int(psi['total']),float(psi['avg10']))
    def sample(self):
        try:
            old=self.previous
            data=self.read()
            permit=self.decide(time.monotonic(),data)
            if TRACE_PRIVATE:
                print('P7 gate',permit,'available_KiB',data[0],'swap_free_KiB',data[1],'full_avg10',data[6],
                      'writes_reads_full_us',tuple(data[i]-old[i] for i in (3,4,5)) if old else None,
                      file=sys.stderr,flush=True)
            return permit
        except (OSError,KeyError,ValueError,StopIteration,IndexError):
            self.previous=None
            self.shrink_until=time.monotonic()+15
            return 0
    def decide(self,now,s):
        old=self.previous
        self.previous=s
        avail,free,total,writes,reads,stall,avg=s
        # Reuse and new allocation are different decisions. Invalid telemetry
        # or an emergency still clears optional slots. Real memory pressure or
        # swapping still shrinks residency. Brief stalls only pause new saves.
        if (min(s)<0 or not 0<=avg<=100 or free>total or
                (old and any(s[i]<old[i] for i in (3,4,5))) or
                avail<6144*1024 or (total and free<256*1024) or avg>=10):
            self.shrink_until=self.quiet_until=now+15
            return 0
        if old is None:self.quiet_until=now+self.min_since_ready
        if old and (writes-old[3]>=1024 or reads-old[4]>=16384):
            self.shrink_until=max(self.shrink_until,now+8)
        if old and stall-old[5]>=100000:
            self.quiet_until=max(self.quiet_until,now+8)
            if (stall-old[5]>=250000 or
                    (self.last_stall is not None and now-self.last_stall<8)):
                self.shrink_until=max(self.shrink_until,now+8)
            self.last_stall=now
        if now<self.shrink_until or avg>1.5 or avail<6656*1024 or (total and free<512*1024):
            return 1
        if now<self.quiet_until:
            if avail>=7296*1024 and free>=1024*1024 and old and writes==old[3]:
                return 3
            return 1
        return 2

GATE=Admission()


def duet_environment():
    """Keep both authenticated slots isolated even outside the historical launcher."""
    env = dict(os.environ)
    for key, value in (("MG_PARK_MIB","0"), ("MG_SHARED_SNAP","0"), ("MG_BOUNDARY","4")):
        if env.setdefault(key,value) != value:
            raise ValueError("Unsupported two-owner configuration for " + key)
    if env.get("MG_READ_POWER"):
        raise ValueError("This build uses a fixed external power policy")
    return env


class Engine:
    def __init__(self):
        cmd = [A.engine, "--serve", "--native", A.model, "--max-context", str(A.ctx)] + (["--vision"] if A.mmproj else [])
        if A.drafter:   # the DFlash 2 drafter (21 Dec): the same replies, faster
            cmd += ["--mtp", A.drafter, "--spec", "7"]
        print("mg_server: starting " + " ".join(cmd), file=sys.stderr, flush=True)
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, preexec_fn=_pdeath, env=duet_environment())
        self.q = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            s = line.decode("utf-8", "replace").rstrip("\n")
            if s.startswith("INFO "):
                STATE["info"] = s[5:]
            elif s.startswith("READY"):
                GATE.sample()
                STATE["ready"] = True
                print(f"mg_server: the engine is ready ({s})", file=sys.stderr, flush=True)
            else:
                self.q.put(s)
        rc = self.p.wait()
        print(f"mg_server: the engine ended (exit {rc}); the server ends too", file=sys.stderr, flush=True)
        os._exit(1)

    def send(self, s):
        self.p.stdin.write((s + "\n").encode())
        self.p.stdin.flush()

    def line(self, timeout):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None


ENGINE = None


def gen_line(ids, mx, body, emb=None, keys=None, owner=0, admit=0, hint=0):
    kv = [f"img_keys={','.join(keys)}"] if emb else []

    kv.extend([f"owner={owner}",f"admit={admit}"])
    if hint:kv.append(f"prefix6={hint}")
    def num(key, name, conv=float):
        v = body.get(key)
        if v is not None:
            try:
                kv.append(f"{name}={conv(v)}")
            except (TypeError, ValueError):
                pass

    if body.get("temperature") is None:
        kv.append(f"temperature={TEMP_DEFAULT}")
        if body.get("top_p") is None:
            kv.append(f"top_p={TOP_P_DEFAULT}")
        if body.get("top_k") is None:
            kv.append(f"top_k={TOP_K_DEFAULT}")
    num("temperature", "temperature")
    num("top_p", "top_p")
    num("top_k", "top_k", int)
    num("min_p", "min_p")
    num("repeat_penalty", "penalty_repeat")
    num("frequency_penalty", "penalty_freq")
    num("presence_penalty", "penalty_present")
    num("repeat_last_n", "penalty_last_n", int)
    num("seed", "seed", int)
    if emb:
        return f"GENI {mx} {' '.join(kv)} {emb} {','.join(map(str, ids))}".replace("  ", " ")
    return f"GEN {mx} {' '.join(kv)} {','.join(map(str, ids))}".replace("  ", " ")


# ------------------------------------------------------------------ the reply: reasoning, content, tool calls
INVOKE_RE = re.compile(r'<atem:invoke name="([^"]*)">')
PARAM_RE = re.compile(r'<atem:parameter name="([^"]*)">(.*?)</atem:parameter>', re.S)


def _unattr(s):
    return s.replace("&quot;", '"').replace("&#39;", "'").replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")


def tool_types(tools):
    """name -> {parameter: its JSON schema type} from the request's tools (arguments are typed by them)."""
    out = {}
    for t in tools or []:
        if isinstance(t, dict):
            fn = t.get("function", t)
            props = ((fn.get("parameters") or {}).get("properties") or {}) if isinstance(fn, dict) else {}
            out[fn.get("name")] = {k: (v or {}).get("type") for k, v in props.items() if isinstance(v, dict)}
    return out


class Parts:
    """Glimmer's reply: <|start|>assistant to=RECIPIENT<|message|>BODY<|eom|> messages, <|eot|> at the turn's end. The generation
    prompt ends with <|start|>assistant, so the reply begins with ' to=RECIPIENT'. self: reasoning; commentary, user: content;
    any other recipient: a tool call (an atem block, parsed when its message ends)."""

    def __init__(self, tools=None):
        self.mode = "hdr"        # hdr: a header's text; r, c: a message's body; tool: a call's body; wait: between messages
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        self.hdr, self.body = [], []
        self.recipient = ""
        self.calls = 0
        self.content_started = False
        self.types = tool_types(tools)

    def _flush(self, out):
        t = self.dec.decode(b"", final=True)
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        if t:
            self._text(t, out)

    def _text(self, t, out):
        if self.mode == "hdr":
            self.hdr.append(t)
        elif self.mode == "r":
            out.append(("r", t))
        elif self.mode == "c":
            if not self.content_started:   # no leading blank lines
                t = t.lstrip("\n")
                if not t:
                    return
                self.content_started = True
            out.append(("c", t))
        elif self.mode == "tool":
            self.body.append(t)

    def _begin(self, out):
        m = re.search(r"to=(\S+)", "".join(self.hdr))
        self.hdr = []
        self.recipient = m.group(1) if m else "user"
        if self.recipient == "self":
            self.mode = "r"
        elif self.recipient in ("user", "commentary", "all"):
            if self.content_started:
                out.append(("c", "\n\n"))
            self.mode = "c"
        else:
            self.mode = "tool"
            self.body = []

    def _value(self, name, key, raw):
        ty = self.types.get(name, {}).get(key)
        if ty == "string":
            return raw
        try:
            return json.loads(raw)
        except ValueError:
            return raw

    def _end(self, out):
        if self.mode == "tool":
            body = "".join(self.body)
            m = INVOKE_RE.search(body)
            name = _unattr(m.group(1)) if m else self.recipient
            args = {_unattr(k): self._value(name, _unattr(k), v) for k, v in PARAM_RE.findall(body)}
            if name:
                out.append(("tool", {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}))
                self.calls += 1
            self.body = []
        self.mode = "wait"

    def feed(self, tok):
        out = []
        if tok in CONTROL:
            self._flush(out)
            if tok == T_MESSAGE:
                self._begin(out)
            elif tok == T_START:
                if self.mode != "wait":
                    self._end(out)
                self.mode = "hdr"
                self.hdr = []
            elif tok in (T_EOM, T_EOT, EOS):
                self._end(out)
            return out
        t = self.dec.decode(token_bytes(tok))
        if t:
            self._text(t, out)
        return out

    def finish(self):
        out = []
        self._flush(out)
        if self.mode in ("r", "c", "tool"):
            self._end(out)
        return out


# ------------------------------------------------------------------ HTTP
class ClientDisconnected(Exception):
    pass


class ChatStream:
    def __init__(self, handler, cid, created):
        self.h = handler
        self.chunk = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": A.alias}
        self.last = time.monotonic()
        self.calls = 0

    def start(self):
        h = self.h
        h.close_connection = True
        h.connection.settimeout(10)
        try:
            if os.getenv("MG_FAST_STREAM6")=="1":h.connection.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
            h.send_response(200)
            h.send_header("Content-Type", "text/event-stream")
            h.send_header("Cache-Control", "no-cache")
            h.send_header("Connection", "close")
            h.end_headers()
        except OSError as ex:
            raise ClientDisconnected from ex
        self.event({"role": "assistant", "content": None})

    def write(self, data):
        try:
            self.h.wfile.write(data)
            self.h.wfile.flush()
        except OSError as ex:
            raise ClientDisconnected from ex
        self.last = time.monotonic()

    def data(self, obj):
        self.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")

    def event(self, delta, finish=None, **extra):
        self.data({**self.chunk, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra})

    def keepalive(self):
        if time.monotonic() - self.last >= KEEPALIVE_SECONDS:
            self.write(b": keepalive\n\n")

    def part(self, kind, val):
        if kind in ("r", "c"):
            self.event({"reasoning_content" if kind == "r" else "content": val})
            return
        self.event({"tool_calls": [{"index": self.calls, "id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                                    "function": {"name": val["name"], "arguments": val["arguments"]}}]})
        self.calls += 1


FOREGROUND6 = threading.Event()

# Local, opt-in system and tool profiles. Keep any profile failure off the request path.
# Only repeated system + function schema data is admissible. Nothing is
# captured from the user/assistant/tool turns, request headers or responses.
import stat as _stat6
import datetime as _dt6

_seen6 = {}
_saved6 = {}
_risk6 = re.compile(
    r"(?i)-----BEGIN [^\n]{0,64}PRIVATE KEY|(?:bearer|basic)\s+[a-z0-9_+/.-]{8,}"
    r"|(?:sk-|gh[pousr]_|github_pat_|xox[baprs]-|AIza|AKIA)[a-z0-9_-]{12,}"
    r"|(?:password|passwd|api[-_ ]?key|access[-_ ]?token|auth[-_ ]?token|secret|authorization|cookie|client[-_ ]?secret)"
    r'["\x27]?\s*[:=]\s*["\x27]?[^\s,{}<>\[\]]{4,}'
    r"|://[^\s/]{1,80}:[^\s/@]+@|[?&](?:key|sig|token|auth|code)="
    r'|(?:^|[\s"\x27=:])[A-Za-z0-9_+/.-]{40,}={0,2}(?:$|[\s"\x27,])'
    r"|(?:^|\n)(?:user|assistant|tool|human|function result|system prompt history)\s*:"
    r"|<\|(?:user|assistant|tool|start_header_id|im_start)\|>|<(?:tool_result|chat_history|conversation_history|memory_context|user_message|user_profile|memories|tool_response)\b"
    r"|(?:^|\n)#{1,4}\s+(?:chat history|user profile|persistent memory|memories|conversation summary|conversation history)\b"
)


def _profilefile6(owner, app):
    root = pathlib.Path(os.environ["MG_LEARN_DIR6"])
    st = root.lstat()
    if not _stat6.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise ValueError("profile directory")
    if type(owner) != int or owner not in (1, 2) or app not in ("oc", "he"):
        raise ValueError("owner")
    return root / ("owner%d-%s.json" % (owner, app))


def _signature6(owner, data):
    key = LEGACY_DIGEST if owner == 1 else SECOND
    if not key:
        raise ValueError("inactive")
    return hmac.new(key, b"muse-rc6-profile-v1\0" + data, hashlib.sha256).hexdigest()


def _encode6(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def _eligible6(system, tools, effort, owner):
    if (
        not isinstance(system, str)
        or not 1024 <= len(system) <= 60000
        or not isinstance(tools, list)
        or not 4 <= len(tools) <= 160
    ):
        return
    if effort not in ("low", "medium", "high", "xhigh"):
        return
    safe = []
    names = set()
    for tool in tools:
        if type(tool) != dict or tool.get("type") != "function":
            return
        f = tool.get("function")
        if (
            type(f) != dict
            or not isinstance(f.get("parameters"), dict)
            or not isinstance(f.get("description", ""), str)
        ):
            return
        name = f.get("name")
        if type(name) != str or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", name) or name in names:
            return
        names.add(name)
        safe.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": f.get("description", ""),
                    "parameters": f["parameters"],
                },
            }
        )
    if "OpenCode" in system[:350] and {"read", "edit", "glob", "grep"} <= names:
        app = "oc"
    elif "Hermes Agent" in system[:350] and {"terminal", "read_file", "write_file"} <= names:
        app = "he"
    else:
        return
    item = {"owner": owner, "system": system, "tools": safe, "effort": effort}
    data = _encode6(item)
    if len(data) > 160000:
        return

    def check(x):
        if isinstance(x, str):
            if _risk6.search(x) or (API_KEY and API_KEY in x):
                raise ValueError("private")
            if SECOND:
                for token in re.findall(r"[A-Za-z0-9_-]{32,128}", x):
                    if hmac.compare_digest(
                        hashlib.sha256(("Bearer " + token).encode()).digest(), SECOND
                    ):
                        raise ValueError("private")
        elif isinstance(x, dict):
            for k, v in x.items():
                check(k)
                check(v)
        elif isinstance(x, list):
            for v in x:
                check(v)

    # The public Context7 instruction trips the HTTP Basic pattern. Screen
    # only that full line in OpenCode system text. Sign and render the original.
    screened = system
    if app == "oc" and "Context7" in system and "basic language features." in system:
        screened = re.sub(
            r"(?m)^[ \t]{0,16}- Small helpers and scripts that need only basic language features\.\r?$",
            lambda match: match[0].replace("basic", "plain"),
            system,
        )
    if API_KEY and API_KEY in system:
        raise ValueError("private")
    check(dict(item, system=screened))
    return app, item, data


def observe6(body, owner):
    if not os.getenv("MG_LEARN_DIR6") or type(owner) != int or owner not in (1, 2):
        return
    try:
        messages = body.get("messages")
        if (
            not isinstance(messages, list)
            or len(messages) < 2
            or body.get("tool_choice") == "none"
            or body.get("response_format")
        ):
            return
        first = messages[0]
        if first.get("role") != "system" or messages[1].get("role") != "user":
            return
        result = _eligible6(first.get("content"), body.get("tools"), effort_of(body), owner)
        if not result:
            return
        app, item, data = result
        label = (owner, app)
        sig = _signature6(owner, data)
        prior = _seen6.get(label)
        _seen6[label] = sig
        if globals().get("IDLE7"):
            IDLE7.learned(label)
        if prior != sig or _saved6.get(label) == sig:
            return
        path = _profilefile6(owner, app)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".new-", delete=False) as f:
            temp = pathlib.Path(f.name)
            try:
                os.fchmod(f.fileno(), 0o600)
                f.write(sig.encode("ascii") + b"\n" + data)
                f.flush()
                os.fsync(f.fileno())
                os.replace(temp, path)
            finally:
                temp.unlink(missing_ok=True)
        _saved6[label] = sig
        if globals().get("IDLE7"):
            IDLE7.learned(label, changed=True)
        print("RC6 saved private template", owner, app, flush=True, file=sys.stderr)
    except Exception:
        # Profile faults must never affect generation or disclose input.
        return


def _loadprofile6(owner, app):
    path = _profilefile6(owner, app)
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
        s = os.fstat(f.fileno())
        if (
            not _stat6.S_ISREG(s.st_mode)
            or s.st_uid != os.getuid()
            or s.st_mode & 0o077
            or s.st_nlink != 1
            or s.st_size > 160065
        ):
            return
        sig, raw = f.read(160066).split(b"\n", 1)
    if not hmac.compare_digest(sig, _signature6(owner, raw).encode()):
        return
    item = json.loads(raw)
    mode, clean, data = _eligible6(item["system"], item["tools"], item["effort"], owner)
    if mode != app or data != raw:
        return
    _saved6[(owner, app)] = sig.decode()
    # Only change the synthetic warmup copy. Incoming requests are untouched.
    today = _dt6.datetime.now().astimezone()
    system = clean["system"]
    if app == "oc":
        system = re.sub(
            r"(?m)^Today's date: [A-Z][a-z]{2} [A-Z][a-z]{2} [ 0-9]?\d \d{4}$",
            today.strftime("Today's date: %a %b %d %Y"),
            system,
        )
    else:
        system = re.sub(
            r"(?m)^Conversation started: [A-Za-z]+, [A-Za-z]+ \d{1,2}, \d{4}(?= \()",
            today.strftime("Conversation started: %A, %B %d, %Y"),
            system,
        )
    clean["system"] = system
    return clean


def profiles6():
    entries = []
    for owner in (1, 2):
        if owner == 2 and not SECOND:
            continue
        for app in ("oc", "he"):
            try:
                item = _loadprofile6(owner, app)
            except Exception:
                continue
            if item is None:
                continue
            # A fresh identity starts at origin zero. The title turn creates
            # the second origin used after a short auxiliary call.
            if app == "he":
                entries.append(item)
            # Use synthetic title traffic to exercise a second cache origin.
            # Never record or distribute a client's title prompt or response.
            entries.extend(
                (
                    dict(
                        system="Write a short title for this conversation.",
                        tools=[],
                        effort="low",
                        owner=owner,
                    ),
                    item,
                )
            )
    print("RC6 private preparation entries", len(entries), file=sys.stderr, flush=True)
    return entries


def prepare6():
    path = os.getenv("MG_BOOT_PROFILE6")
    if os.getenv("MG_PREFIX6") != "1":
        return
    try:
        if os.getenv("MG_LEARN_DIR6"):
            if globals().get("IDLE7"):
                return prepare7(None)
            entries = profiles6()
            if not entries:
                return
        elif not path:
            return
        else:
            import stat

            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as profile:
                st = os.fstat(profile.fileno())
                if (
                    not stat.S_ISREG(st.st_mode)
                    or st.st_uid != os.getuid()
                    or st.st_mode & 0o077
                    or st.st_size > 1024 * 1024
                ):
                    raise ValueError("invalid file")
                data = profile.read(1024 * 1024 + 1)
                if len(data) > 1024 * 1024:
                    raise ValueError("invalid size")
                entries = json.loads(data)
            if not isinstance(entries, list) or not 1 <= len(entries) <= 12:
                raise ValueError("invalid profile count")
        if globals().get("IDLE7"):
            return prepare7(entries)
        while not STATE["ready"]:
            if FOREGROUND6.wait(0.25):
                return
        if FOREGROUND6.wait(12):
            return
        deadline = time.monotonic() + 180
        for i, item in enumerate(entries):
            if FOREGROUND6.is_set() or time.monotonic() >= deadline:
                return
            if set(item) != {"owner", "system", "tools", "effort"}:
                raise ValueError("invalid template")
            owner = item["owner"]
            if type(owner) != int or owner not in (1, 2) or owner == 2 and not SECOND:
                return
            if (
                not isinstance(item["system"], str)
                or not isinstance(item["tools"], list)
                or item["effort"] not in EFFORT
            ):
                return
            msgs = [
                {"role": "system", "content": item["system"]},
                {"role": "user", "content": "Ready."},
            ]
            ids = TOK.ids(
                render(msgs, item["tools"], item["effort"], "", None, date_of({})), True, owner
            )
            if not 1 <= len(ids) <= 32768:
                return
            # Start only on a quiet, pressure-free host. A single authenticated
            # foreground submission ends all remaining preparation for this launch.
            while not FOREGROUND6.is_set() and time.monotonic() < deadline:
                if not LOCK.acquire(blocking=False):
                    return
                try:
                    if FOREGROUND6.is_set() or STATE["requests"]:
                        return
                    if GATE.sample() == 2:
                        break
                finally:
                    LOCK.release()
                FOREGROUND6.wait(2)
            else:
                return
            if not LOCK.acquire(blocking=False):
                return
            try:
                if FOREGROUND6.is_set() or STATE["requests"] or GATE.sample() != 2:
                    return
                start = time.monotonic()
                ENGINE.send(
                    gen_line(
                        ids,
                        1,
                        dict(temperature=0, seed=42),
                        owner=owner,
                        admit=2,
                        hint=len(ids) - 1,
                    )
                )
                stopped = False
                while True:
                    line = ENGINE.line(0.08)
                    if line and line.startswith(("DONE ", "ERR ")):
                        break
                    if not stopped and (FOREGROUND6.is_set() or time.monotonic() >= deadline):
                        ENGINE.send("STOP")
                        stopped = True
                if line.startswith("ERR "):
                    return
                if TRACE_PRIVATE:
                    print(
                        "PREP6",
                        i,
                        len(ids),
                        round(time.monotonic() - start, 3),
                        int(stopped),
                        flush=True,
                        file=sys.stderr,
                    )
                if stopped:
                    return
            finally:
                LOCK.release()
        if TRACE_PRIVATE or os.getenv("MG_LEARN_DIR6"):
            print("PREP6 complete", flush=True, file=sys.stderr)
    except Exception as ex:
        print("PREP6 skipped", type(ex).__name__, flush=True, file=sys.stderr)


# Only enabled together with the matching worker. Keep authenticated work
# ahead of preparation even while it is still rendering or waiting in line.
class Idle7:
    def __init__(self):
        self.cv = threading.Condition()
        self.pending = self.epoch = 0
        self.quiet = 0.0
        self.revision = 0
        self.hits = {}

    def enter(self):
        with self.cv:
            self.pending += 1
            self.epoch += 1
            self.cv.notify_all()

    def leave(self):
        with self.cv:
            self.pending -= 1
            self.quiet = time.monotonic() + 30
            self.cv.notify_all()

    def learned(self, label, changed=False):
        with self.cv:
            if changed:
                self.revision += 1
                self.cv.notify_all()
            else:
                self.hits[label] = min(65535, self.hits.get(label, 0) + 1)

    def interrupted(self, epoch):
        with self.cv:
            return bool(self.pending or epoch != self.epoch)

    def wait(self, after, revision=None):
        with self.cv:
            while True:
                delay = max(after, self.quiet) - time.monotonic()
                if not self.pending and delay <= 0 and (
                    revision is None or revision != self.revision
                ):
                    return self.epoch
                self.cv.wait(delay if delay > 0 else None)


IDLE7 = Idle7() if os.getenv("MG_RESUME7") == "1" else None


def jobs7(entries):
    # A small auxiliary prompt and its main prompt form one atomic job.
    # A stop retries just this pair. Never attach another identity's title.
    groups = {1: [], 2: []}
    title = None
    for item in entries:
        if set(item) != {"owner", "system", "tools", "effort"}:
            raise ValueError("invalid template")
        owner = item["owner"]
        if (type(owner) is not int or owner not in groups or owner == 2 and not SECOND
                or not isinstance(item["system"], str) or not isinstance(item["tools"], list)
                or item["effort"] not in EFFORT):
            raise ValueError("invalid profile")
        if not item["tools"] and item["effort"] == "low" and len(item["system"]) <= 16384:
            title = item
            continue
        if title and title["owner"] != owner:
            raise ValueError("mixed identity")
        app = "oc" if "OpenCode" in item["system"] else "he"
        key = hashlib.sha256(json.dumps([title, item], sort_keys=False).encode()).digest()
        groups[owner].append((key, (owner, app), title, item))
        title = None
    # Interleave the owners. Foreground traffic only sets priority within
    # its own owner's queue. The worker never evicts a slot for background use.
    for group in groups.values():
        group.sort(key=lambda job: -IDLE7.hits.get(job[1], 0))
    return [group[i] for i in range(max(map(len, groups.values())))
            for group in groups.values() if i < len(group)]


def prep_ids7(item):
    msgs = [{"role": "system", "content": item["system"]},
            {"role": "user", "content": "Ready."}]
    return TOK.ids(render(msgs, item["tools"], item["effort"], "", None, date_of({})),
                   True, item["owner"])


def can_prepare7():
    # Match the worker's allocation floor. A foreground admission can allow
    # read-only reuse while there is still too little swap for a new save.
    if GATE.sample() != 2 or GATE.previous is None:
        return False
    available, free = GATE.previous[:2]
    return available >= 7296 * 1024 and free >= 1024 * 1024


def run_job7(job, epoch):
    if IDLE7.interrupted(epoch):
        return "paused"
    _, _, title, item = job
    aux = prep_ids7(title) if title else []
    ids = prep_ids7(item)
    # Only the shared start of a synthetic title can survive rewind.
    # A longer title uses the same causal chunk path for these 256 rows.
    # Never truncate the main template or an actual request.
    if len(aux) > 256:
        if aux[:256] == ids[:256]:
            return "skip"
        aux = aux[:256]
    if not 4096 < len(ids) <= 32768:
        return "skip"
    line = "PREP7 %d %d %d " % (item["owner"], len(aux), len(ids))
    line += " ".join(map(str, [*aux, *ids]))
    if IDLE7.interrupted(epoch) or not can_prepare7():
        return "paused"
    ENGINE.send(line)
    expiry = time.monotonic() + 100
    reason = None
    while True:
        reply = ENGINE.line(0.04)
        if reply and reply.startswith("ERR "):
            raise RuntimeError("preparation unsupported")
        if reply and reply.startswith("DONE "):
            if reply in ("DONE PREP7 1", "DONE PREP7 2"):
                return "saved" if reply.endswith("1") else "hit"
            if reply != "DONE PREP7 0":
                raise RuntimeError("unexpected preparation completion")
            return reason or "skip"
        if not reason:
            if time.monotonic() >= expiry:
                reason = "timeout"
            elif IDLE7.interrupted(epoch):
                reason = "paused"
            if reason:
                ENGINE.send("STOP")
                # Keep LOCK until the worker has restored all three ranks.


def prepare7(initial):
    while not STATE["ready"]:
        time.sleep(0.25)
    after = time.monotonic() + 12
    learned = bool(os.getenv("MG_LEARN_DIR6"))
    revision = -1
    finished, attempts = set(), {}
    jobs = []
    while True:
        epoch = IDLE7.wait(after)
        if not LOCK.acquire(blocking=False):
            after = time.monotonic() + 2
            continue
        try:
            if IDLE7.interrupted(epoch):
                continue
            if revision != IDLE7.revision:
                jobs = jobs7(profiles6() if learned else initial)
                revision = IDLE7.revision
                active = {job[0] for job in jobs}
                finished.intersection_update(active)
                attempts = {k: v for k, v in attempts.items() if k in active}
            job = next((j for j in jobs if j[0] not in finished), None)
            if job:
                if not can_prepare7():
                    after = time.monotonic() + 10
                    continue
                result = run_job7(job, epoch)
                key = job[0]
                attempts[key] = attempts.get(key, 0) + 1
                if result != "paused" or attempts[key] >= 4:
                    finished.add(key)
                if TRACE_PRIVATE:
                    print("PREP7", result, flush=True, file=sys.stderr)
                after = time.monotonic() + (5 if result == "paused" else 0.05)
                continue
        finally:
            LOCK.release()
        if TRACE_PRIVATE:
            print("PREP7 complete", flush=True, file=sys.stderr)
        if not learned:
            return
        IDLE7.wait(0, revision)


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, obj, ctype="application/json"):
        b = obj.encode() if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        try:
            self.end_headers()
            self.wfile.write(b)
        except ConnectionError:
            self.close_connection = True

    def _body(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        if n<0 or n>96*1024*1024:
            self.close_connection=True
            raise ValueError("Request body exceeds 96 MiB")
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def _gone(self, streaming):
        poller = select.poll()
        poller.register(self.connection, 0 if streaming else select.POLLIN)
        for _, events in poller.poll(0):
            if events & (select.POLLHUP | select.POLLERR | select.POLLNVAL):
                return True
            if events & select.POLLIN:
                try:
                    return not self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
                except BlockingIOError:
                    return False
                except OSError:
                    return True
        return False

    def _authorized(self):
        fields=self.headers.get_all("Authorization",[])
        self.owner=0
        if len(fields)!=1 or not fields[0].startswith("Bearer "):return False
        digest=hashlib.sha256(fields[0].encode()).digest()
        first=hmac.compare_digest(digest,LEGACY_DIGEST)
        second=SECOND is not None and hmac.compare_digest(digest,SECOND)
        self.owner=1 if first else 2 if second else 0
        return bool(self.owner)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path != "/health" and not self._authorized():
            return self._send(401, {"error":{"message":"Invalid API Key","type":"authentication_error","code":401}})
        if path == "/health":
            if not STATE["ready"]:
                return self._send(503, {"status": "loading", "loaded": False, "error": {"message": "Loading model", "code": 503}})
            return self._send(200, {"status": "ok"})
        if path == "/props":
            return self._send(200, {"default_generation_settings": {"n_ctx": A.ctx, "params": {"temperature": TEMP_DEFAULT}},
                                    "total_slots": 1, "model_path": A.model, "model_alias": A.alias, "chat_template": TEMPLATE,
                                    "build_info": "mg", "modalities": {"vision": bool(A.mmproj), "video": bool(A.mmproj), "audio": False}})
        if path == "/slots":
            st = STATE.copy()
            if st.get("owner")!=self.owner:
                st.update(n_cache=0,n_done=0,n_total=0,n_decoded=0)
            reading = st["busy"] and not st["n_decoded"]
            return self._send(200, [{"id": 0, "id_task": st["requests"], "n_ctx": A.ctx, "is_processing": st["busy"],
                                     "n_prompt_tokens": st["n_cache"] + st["n_done"] if reading else st["n_total"],
                                     "n_prompt_tokens_processed": st["n_done"], "n_prompt_tokens_cache": st["n_cache"],
                                     "n_prompt_tokens_total": st["n_total"],
                                     "next_token": [{"n_decoded": st["n_decoded"], "has_next_token": st["busy"]}]}])
        if path == "/metrics":
            m = [("requests_processing", "gauge", 1 if STATE["busy"] else 0),
                 ("prompt_tokens_total", "counter", TOTALS["prompt_tokens"]),
                 ("prompt_seconds_total", "counter", round(TOTALS["prompt_seconds"], 6)),
                 ("prompt_tokens_cached_total", "counter", TOTALS["cached_tokens"]),
                 ("tokens_predicted_total", "counter", TOTALS["predicted"]),
                 ("tokens_predicted_seconds_total", "counter", round(TOTALS["predicted_seconds"], 6))]
            return self._send(200, "".join(f"# TYPE llamacpp:{k} {t}\nllamacpp:{k} {v}\n" for k, t, v in m), "text/plain; version=0.0.4")
        if path in ("/v1/models", "/models"):
            return self._send(200, {"object": "list", "data": [{"id": A.alias, "object": "model", "owned_by": "mg",
                                                                "meta": {"n_ctx_train": 1048576, "n_ctx": A.ctx}}]})
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._authorized():
            return self._send(401, {"error":{"message":"Invalid API Key","type":"authentication_error","code":401}})
        path = self.path.split("?")[0]
        try:
            body = self._body()
        except Exception as ex:
            return self._send(400, {"error": f"bad json: {ex}"})
        try:
            if path == "/tokenize":
                return self._send(200, {"tokens": TOK.ids(body.get("content") or "", bool(body.get("add_special")),self.owner)})
            if path == "/apply-template":
                messages = body.get("messages") or []
                if any(isinstance(m, dict) and isinstance(m.get("content"),list) and
                       any(isinstance(p,dict) and p.get("type") in VIDEO_TYPES for p in m["content"]) for m in messages):
                    return self._send(400, {"error":{"message":"Use chat completions for video input"}})
                return self._send(200, {"prompt": render(messages, body.get("tools"), effort_of(body), "<|begin_of_text|>", body.get("response_format"), date_of(body))})
        except Exception as ex:
            return self._send(500, {"error": {"message": str(ex)}})
        if path in ("/v1/chat/completions", "/chat/completions"):
            if body.get("model", A.alias) != A.alias:
                return self._send(404, {"error":{"message":"Requested model is not loaded","code":404}})
            return self.chat(body)
        return self._send(404, {"error": "not found"})

    def chat(self, body):
        FOREGROUND6.set()
        if IDLE7 is None:
            return self._foreground(body)
        IDLE7.enter()
        try:
            return self._foreground(body)
        finally:
            IDLE7.leave()

    def _foreground(self, body):
        t0 = time.time()
        if not STATE["ready"]:
            return self._send(503, {"error": {"message": "Loading model", "code": 503}})
        try:
            tools = body.get("tools") if body.get("tool_choice") != "none" else None
            msgs, pics = take_images(body.get("messages") or [])
            ids, emb, keys = prompt_ids(render(msgs, tools, effort_of(body), "", body.get("response_format"), date_of(body)), pics,self.owner)
        except jinja2.exceptions.TemplateError as ex:
            return self._send(400, {"error": {"message": f"chat template: {ex}"}})
        except ValueError as ex:
            return self._send(400, {"error": {"message": str(ex)}})
        except Exception as ex:
            return self._send(500, {"error": {"message": str(ex)}})
        hint=0 if pics else stable_end6(ids,msgs,tools,body,self.owner)
        t_tok = time.time() - t0
        room = A.ctx - len(ids) - 1 - ENGINE_SPARE
        if room < 1:
            return self._send(400, {"error": {"message": f"prompt of {len(ids)} tokens exceeds the context of {A.ctx}",
                                              "type": "exceed_context_size_error"}})
        try:
            mx = int(body.get("max_tokens") or body.get("max_completion_tokens") or 0)
        except (TypeError, ValueError):
            if emb:
                pathlib.Path(emb).unlink(missing_ok=True)
            return self._send(400, {"error": {"message": "invalid max_tokens"}})
        mx = max(1, min(mx or A.ctx, room))
        cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(t0)
        stream = ChatStream(self, cid, created) if body.get("stream") else None

        def service():
            if self._gone(stream is not None):
                raise ClientDisconnected
            if stream:
                stream.keepalive()

        acquired = False
        done = None
        try:
            if stream:
                stream.start()
            service()
            q0=time.monotonic()
            acquired = LOCK.acquire(blocking=False)
            limit = time.monotonic() + QUEUE_SECONDS
            while not acquired:
                if time.monotonic() > limit:
                    raise TimeoutError("timed out waiting for the engine")
                service()
                acquired = LOCK.acquire(timeout=1)
            queued_ms=round(1000*(time.monotonic()-q0),2)
            STATE.update(busy=True,owner=self.owner, n_total=len(ids), n_cache=0, n_done=0, n_decoded=0, t_start=time.time())
            STATE["requests"] += 1
            admit=GATE.sample()
            ENGINE.send(gen_line(ids,mx,body,emb,keys,self.owner,admit,hint))
            pp = Parts(tools)
            think, content, calls = [], [], []
            out = []
            stopped = False
            while done is None:
                line = ENGINE.line(1.0)
                if line is None:
                    try:
                        service()
                    except ClientDisconnected:
                        if not stopped:
                            ENGINE.send("STOP")
                            stopped = True
                        if not stream:
                            raise
                    continue
                if line.startswith("T "):
                    tok = int(line[2:])
                    out.append(tok)
                    STATE["n_decoded"] = len(out)
                    for kind, val in pp.feed(tok):
                        if stream and not stopped:
                            try:
                                stream.part(kind, val)
                            except ClientDisconnected:
                                ENGINE.send("STOP")
                                stopped = True
                        if kind == "tool":
                            calls.append(val)
                        else:
                            (think if kind == "r" else content).append(val)
                elif line.startswith("RESUME "):
                    STATE["n_cache"] = int(line.split()[1])
                elif line.startswith("PP "):
                    p = line.split()
                    STATE["n_done"] = int(p[1]) - STATE["n_cache"]
                    if stream and not stopped:
                        try:
                            stream.keepalive()
                        except ClientDisconnected:
                            ENGINE.send("STOP")
                            stopped = True
                    elif not stopped and self._gone(False):
                        ENGINE.send("STOP")
                        stopped = True
                elif line.startswith("DONE "):
                    done = line.split()
                elif line.startswith("ERR "):
                    raise RuntimeError("engine: " + line[4:])
            for kind, val in pp.finish():
                if stream and not stopped:
                    stream.part(kind, val)
                if kind == "tool":
                    calls.append(val)
                else:
                    (think if kind == "r" else content).append(val)
            if stopped:
                raise ClientDisconnected
            # DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> <acc> <off> <reused>
            n, prompt_ms, decode_ms, fin, reused = int(done[1]), float(done[3]), float(done[4]), done[5], int(done[8])
            finish = "tool_calls" if calls else ("stop" if fin == "stop" else "length" if fin == "length" else "stop")
            read = len(ids) - reused
            timings = {"prompt_n": read, "cache_n": reused, "prompt_ms": prompt_ms, "prompt_per_second": read / max(prompt_ms / 1000, 1e-9),
                       "predicted_n": n, "predicted_ms": decode_ms, "predicted_per_second": n / max(decode_ms / 1000, 1e-9),
                       "draft_n": 0, "draft_n_accepted": 0}
            if TRACE_PRIVATE:timings.update(queued_ms=queued_ms,owner=self.owner,admit=admit,request_index=STATE["requests"],prep_ms=round(1000*t_tok,2))
            usage = {"prompt_tokens": len(ids), "completion_tokens": n, "total_tokens": len(ids) + n,
                     "prompt_tokens_details": {"cached_tokens": reused}}
            if not pics and tools and 4096 < len(ids) <= 32768 and fin in ("stop", "length"):
                observe6(body, self.owner)
            TOTALS["prompt_tokens"] += read
            TOTALS["prompt_seconds"] += prompt_ms / 1000
            TOTALS["cached_tokens"] += reused
            TOTALS["predicted"] += n
            TOTALS["predicted_seconds"] += decode_ms / 1000
            print(f"mg_server: request: prompt {len(ids)} tokens ({reused} reused, {read} read in {prompt_ms / 1000:.1f} s), "
                  f"tokenize {1000 * t_tok:.0f} ms, {n} written in {decode_ms / 1000:.1f} s ({timings['predicted_per_second']:.1f} tok/s), "
                  f"{len(calls)} tool calls, {fin}", file=sys.stderr, flush=True)
            if stream:
                stream.event({}, finish, usage=usage, timings=timings)
                stream.write(b"data: [DONE]\n\n")
                return
            message = {"role": "assistant", "content": "".join(content).strip() or (None if calls else ""),
                       "reasoning_content": "".join(think).strip()}
            if calls:
                message["tool_calls"] = [{"id": "call_" + uuid.uuid4().hex[:24], "type": "function", "function": c} for c in calls]
            return self._send(200, {"id": cid, "object": "chat.completion", "created": created, "model": A.alias,
                                    "choices": [{"index": 0, "finish_reason": finish, "message": message}],
                                    "usage": usage, "timings": timings})
        except ClientDisconnected:
            self.close_connection = True
            print("mg_server: the client left", file=sys.stderr, flush=True)
            if acquired and done is None:   # the engine's reply to the STOP, so the next request starts clean
                t_end = time.monotonic() + 600
                while time.monotonic() < t_end:
                    line = ENGINE.line(1.0)
                    if line and (line.startswith("DONE ") or line.startswith("ERR ")):
                        break
        except Exception as ex:
            print(f"mg_server: failed: {ex}", file=sys.stderr, flush=True)
            if stream:
                try:
                    stream.data({"error": {"message": str(ex)}})
                except ClientDisconnected:
                    pass
                return
            return self._send(500, {"error": {"message": str(ex)}})
        finally:
            if acquired:
                STATE.update(busy=False)
                LOCK.release()
            if emb:
                try:
                    os.unlink(emb)
                except OSError:
                    pass


def _stop(*_):
    try:
        if ENGINE:
            ENGINE.p.terminate()
        if VIS is not None and VIS.p:
            VIS.p.terminate()
        if TOK.p:
            TOK.p.terminate()
        if VIS is not None:
            import shutil
            shutil.rmtree(VIS.dir,ignore_errors=True)
    finally:
        os._exit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    ENGINE = Engine()
    if A.mmproj:
        VIS = Vis()   # the picture encoder, kept up beside the engine (its first encode starts it)
    threading.Thread(target=lambda: TOK.ids("", False), daemon=True).start()   # the tokenizer up before the first request
    srv = ThreadingHTTPServer((A.host, A.port), H)
    srv.daemon_threads = True
    print(f"mg_server: {A.alias} on {A.host}:{A.port}, ctx {A.ctx}", file=sys.stderr, flush=True)
    if os.getenv("MG_PREP6")=="1":threading.Thread(target=prepare6,daemon=True).start()
    srv.serve_forever()
