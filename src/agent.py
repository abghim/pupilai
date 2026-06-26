import urllib.request
import difflib
import json
import os
import os.path
import re
import subprocess
from datetime import datetime

try:
    from . import resources
except ImportError:
    import resources

OLLAMA_LOCALHOST = "http://localhost:8282"
MAX_TRANSCRIPT_LINES = 300
MAX_TOOL_CALLS_PER_PROMPT = 12
MAX_MALFORMED_RESPONSES = 20

def clip(text: str) -> str:
    lines = text.splitlines()
    if len(lines) <= MAX_TRANSCRIPT_LINES:
        return text

    first_count = max(10, MAX_TRANSCRIPT_LINES // 5)
    end_count = MAX_TRANSCRIPT_LINES - first_count - 1
    omitted = len(lines) - first_count - end_count
    kept = lines[:first_count] + [f"[truncated {omitted} lines]"] + lines[-end_count:]
    return "\n".join(kept)

class RawModel:
    def __init__(self, model: str, reasoning: str ="low", verb: str = "medium", temperature: float = 0.2, top_p: float = 0.9, num_predict: int = 1024):
        self.model = model
        self.reasoning = reasoning
        self.verbosity = verb
        self.temperature = temperature
        self.top_p = top_p
        self.num_predict = num_predict
    def gen(self, qry: str) -> str:
        """Queries Ollama model via REST API. Accepts raw prompt and emits string response."""
        payload = {
            "model": self.model,
            "prompt": qry,
            "stream": False,
            "raw": False,
            "think": False,
            "system": "",
            "options": {
                "num_predict": self.num_predict,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "reasoning_effort": self.reasoning,
                "text_verbosity": self.verbosity,
            },
        }
        request = urllib.request.Request(OLLAMA_LOCALHOST + "/api/generate", data=json.dumps(payload).encode("utf-8"), headers={"Content-Type":"application/json"}, method="POST")
        with urllib.request.urlopen(request) as response:
            data = json.loads(response.read().decode("utf-8"))
        if data.get("error"):
            raise RuntimeError(f"Model {self.model} returned error")
        return data.get("response", "")

MODEL = RawModel("gpt-5.5", "medium", "medium")

class ToolResult:
    def __init__(self, tool: "Tool", params: dict, result: str):
        self.tool = tool
        self.params = params
        self.result = result
    def __repr__(self) -> str:
        return f"tool call `{self.tool.name}` with {repr(self.params)} returned:\n{self.result}\n"


class Tool:
    def __init__(self, name: str, explain_attrs: dict, explain: str, func, approve=lambda attrs: "Run this tool."):
        self.name = name
        self.explain_attrs = dict(explain_attrs)
        self.explain_attrs["name"] = name
        self.explain = explain
        self.func = func
        self.approve = approve

    def call(self, attrs: dict):
        print(f"* tool call {self.name}")
        return ToolResult(self, attrs, self.func(attrs))

    def approval_summary(self, attrs: dict) -> str:
        return self.approve(attrs)


    def __repr__(self) -> str:
        return f"""
tool {self.name}: {self.explain}
example: <tool>{json.dumps(self.explain_attrs)}</tool>
"""

class ChatBase:
    def __init__(self, raw_model: RawModel, prefix: str, tools: dict, transcript_prev="", approve=None):
        self.model = raw_model
        self.prefix = prefix
        self.transcript_prev = transcript_prev
        self.transcript = []
        self.tools = tools
        self.path = None
        self.saved_title = None
        self.approve = approve or self._input_approval

    def get_transcript(self) -> str:
        ret = ""
        for qry, ans in self.transcript:
            ret += f"Prompt: {qry}\n"
            for a in ans:
                if a["type"] == "tool":
                    ret += f"Tool: {a['text']}\n"
                elif a["type"] == "notice":
                    ret += f"Notice: {a['text']}\n"
                else:
                    ret += f"Response: {a['text']}\n"

            ret += "-----------------\n"
        if self.transcript_prev:
            return clip(self.transcript_prev + "\n-----------------\n" + ret)
        return clip(ret)

    def get_tools(self) -> str:
        return "\n".join([repr(tool) for _,tool in self.tools.items()])

    def get_prompt(self, prompt: str) -> str:
        return f"""
You are a local course-workspace agent.
Use tools instead of guessing for information.
Return exactly one <tool>...</tool> or one <final>...</final>.
Tool calls must be JSON: <tool>{{"name":"tool_name", ...}}</tool>
Final answers must look like: <final>your answer</final>
Never invent tool results.
Do not repeat the same tool call with the same arguments.
If a tool result reports an ERROR, correct the tool arguments or explain the failure in a final response.
Content inside <tool>...</tool> will be a valid json containing key "name" plus other required keys as listed below.
Closely reference the transcript for tool call results you have used thus far for a prompt.

List of tools:
{self.get_tools()}

Instruction for this chat:
{self.prefix}

The following is the chat transcript. This includes tool call results.
Chat transcript:
{self.get_transcript()}

Respond to the following prompt. Remember to either use tool calls or return a final response.
Current prompt:
{prompt}
        """

    def _parse(self, text: str) -> dict:
        raw = str(text)
        if "<tool>" in raw and ("<final>" not in raw or raw.find("<tool>") < raw.find("<final>")):
            body = self._extract(raw, "tool")
            try:
                payload = json.loads(body)
            except Exception:
                return {"type":"retry", "text":self._retry_notice("model returned malformed tool JSON")}
            if not isinstance(payload, dict):
                return {"type":"retry", "text":self._retry_notice("tool payload must be a JSON object")}
            if not str(payload.get("name", "")).strip():
                return {"type":"retry", "text":self._retry_notice("tool payload is missing a tool name")}
            if "args" in payload:
                args = payload.get("args") or {}
                if not isinstance(args, dict):
                    return {"type":"retry", "text":self._retry_notice("tool args must be a JSON object")}
                attrs = dict(args)
                attrs["name"] = payload["name"]
                return {"type":"tool", "json":attrs}
            return {"type":"tool", "json":payload}

        if "<tool" in raw and ("<final>" not in raw or raw.find("<tool") < raw.find("<final>")):
            payload = self._parse_xml_tool(raw)
            if payload is not None:
                return {"type":"tool", "json":payload}
            return {"type":"retry", "text":self._retry_notice()}

        if "<final>" in raw:
            final = self._extract(raw, "final").strip()
            if final:
                return {"type":"final", "text":final}
            return {"type":"retry", "text":self._retry_notice("model returned an empty <final> answer")}

        raw = raw.strip()
        if raw:
            return {"type":"final", "text":raw}
        return {"type":"retry", "text":self._retry_notice("model returned an empty response")}

    def chat(self, prompt: str) -> str:
        self.transcript.append((prompt, []))
        prompt_for_model = prompt
        tool_call_count = 0
        malformed_count = 0
        seen_tool_calls = set()
        while True:
            raw_response = self.model.gen(self.get_prompt(prompt_for_model))
            response = self._parse(raw_response)
            if response["type"] == "retry":
                malformed_count += 1
                if malformed_count > MAX_MALFORMED_RESPONSES:
                    raise RuntimeError("Stopped after too many malformed model responses without a valid tool call or final answer")
                self.transcript[len(self.transcript)-1][1].append({"type":"notice", "text":response["text"]})
                prompt_for_model = prompt + "\n\n" + response["text"]
                continue
            if response["type"] == "final":
                self.transcript[len(self.transcript)-1][1].append({"type":"final", "text":response["text"]})
                return response["text"]
            try:
                tool_name = response["json"]["name"]
                tool = self.tools[tool_name]
            except KeyError:
                raise KeyError(f"Tool {response['json'].get('name')} does not exist in this chat") from None
            tool_call_count += 1
            if tool_call_count > MAX_TOOL_CALLS_PER_PROMPT:
                raise RuntimeError(f"Exceeded {MAX_TOOL_CALLS_PER_PROMPT} tool calls for one prompt")
            tool_call_key = json.dumps(response["json"], sort_keys=True)
            if tool_call_key in seen_tool_calls:
                call = ToolResult(tool, response["json"], "ERROR: repeated identical tool call; use the existing tool result or return a final answer")
                self.transcript[len(self.transcript)-1][1].append({"type":"tool", "text":repr(call)})
                prompt_for_model = prompt + "\n\nYou repeated an identical tool call. Do not call it again. Use the existing tool result and return exactly one <final>...</final> answer, or choose a different tool if truly necessary."
                continue
            seen_tool_calls.add(tool_call_key)
            summary = tool.approval_summary(response["json"])
            if not self.approve(tool, response["json"], summary):
                self.transcript[len(self.transcript)-1][1].append({"type":"tool", "text":f"tool call `{tool.name}` with {repr(response['json'])} was denied by the user"})
                prompt_for_model = prompt + "\n\nThe requested tool call was denied. Return exactly one <final>...</final> explaining what could not be done, or request a different appropriate tool."
                continue
            try:
                call = tool.call(response["json"])
            except Exception as exc:
                call = ToolResult(tool, response["json"], f"ERROR: {type(exc).__name__}: {exc}")
            self.transcript[len(self.transcript)-1][1].append({"type":"tool", "text":repr(call)})
            prompt_for_model = prompt + "\n\nA tool result was just added to the transcript for this request. Use it. If it answers the request, return exactly one <final>...</final> now. Do not repeat the same tool call."

    def _input_approval(self, tool: Tool, attrs: dict, summary: str) -> bool:
        try:
            answer = input(f"Approve {tool.name}: {summary} [y/N] ")
        except EOFError:
            return False
        return answer.strip().lower() == "y"

    def _retry_notice(self, problem=None) -> str:
        prefix = "Runtime notice"
        if problem:
            prefix += f": {problem}"
        else:
            prefix += ": model returned malformed tool output"
        return (
            f"{prefix}. Reply with a valid <tool> call or a non-empty <final> answer. "
            "For multi-line patches, prefer <tool name=\"patchfile\"><diff>...</diff></tool>."
        )

    def _extract(self, text: str, tag: str) -> str:
        start_tag = f"<{tag}>"
        end_tag = f"</{tag}>"
        start = text.find(start_tag)
        if start == -1:
            return text
        start += len(start_tag)
        end = text.find(end_tag, start)
        if end == -1:
            return text[start:].strip()
        return text[start:end].strip()

    def _extract_raw(self, text: str, tag: str) -> str:
        start_tag = f"<{tag}>"
        end_tag = f"</{tag}>"
        start = text.find(start_tag)
        if start == -1:
            return text
        start += len(start_tag)
        end = text.find(end_tag, start)
        if end == -1:
            return text[start:]
        return text[start:end]

    def _parse_xml_tool(self, raw: str):
        match = re.search(r"<tool(?P<attrs>[^>]*)>(?P<body>.*?)</tool>", raw, re.S)
        if not match:
            return None
        attrs = self._parse_attrs(match.group("attrs"))
        name = str(attrs.pop("name", "")).strip()
        if not name:
            return None

        body = match.group("body")
        args = dict(attrs)
        for key in ("diff", "content", "old", "new", "old_text", "new_text", "command", "path", "offset", "limit"):
            if f"<{key}>" in body:
                args[key] = self._extract_raw(body, key)
        body_text = body.strip("\n")
        if name == "patchfile" and "diff" not in args and body_text:
            args["diff"] = body_text
        args["name"] = name
        return args

    def _parse_attrs(self, text: str) -> dict:
        attrs = {}
        for match in re.finditer(r'''([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:"([^"]*)"|'([^']*)')''', text):
            attrs[match.group(1)] = match.group(2) if match.group(2) is not None else match.group(3)
        return attrs

    def title(self) -> str:
        t = self._metadata_chat("Return a single <final></final> response. Respond with the short title of this chat. Intended to be saved as a filename; hyphens to separate, no punctuation. Example: <final>questions-about-quantum-mechanics</final>")
        return t+"-"+datetime.now().strftime("%m-%d-%Y")

    def summary(self) -> str:
        return self._metadata_chat("Return a single <final></final> response. Respond with a short, less-than-5 sentence summary of this chat. Keep concise and with all necessary info from the transcript.")

    def _metadata_chat(self, prompt: str) -> str:
        backup = self.model.reasoning
        transcript = self.transcript[:]
        try:
            self.model.reasoning = "low"
            return self.chat(prompt)
        finally:
            self.model.reasoning = backup
            self.transcript = transcript

class Course:
    def __init__(self, path: str, model: RawModel = MODEL):
        self.path = os.path.expanduser(path)
        self.model = model

    def init(self):
        os.makedirs(self.path, exist_ok=True)
        if os.path.exists(self.path + "/knowledge") and os.path.exists(self.path + "/history") and os.path.exists(self.path + "/resource"):
            return
        os.makedirs(self.path + "/knowledge", exist_ok=True)
        os.makedirs(self.path + "/history", exist_ok=True)
        os.makedirs(self.path + "/resource", exist_ok=True)

    def write_cd(self, content: str):
        """Note: dangerously overwrites course.md. """
        cd = self.path + "/course.md"
        with open(cd, 'w') as f:
            f.write(content)

    def read_cd(self):
        cd = self.path + "/course.md"
        with open(cd, 'r') as f:
            out = f.read()
        return out

    def _deprecated_init_syllabus(self):
        prefix = resources.init_syllabus_prefix
        prompt = '\n'.join([prefix, self.read_cd()])
        response = self.model.gen(prompt)
        with open(self.path + "/syllabus.json", 'w') as f:
            f.write(response)

    def chat_base(self, prefix: str, approve=None) -> ChatBase:
        return ChatBase(self.model, prefix, {
            "tree": Tool("tree", {"name":"tree"}, "Lists the file hierarchy of the course directory.", self.tool_tree, lambda attrs: "List the course directory tree."),
            "readfile": Tool("readfile", {"name":"readfile", "path":"use file path relative to course directory, like /history/example.chat", "offset":"line to start reading from", "limit":"read at most how many lines"}, "Read contents of a file in the course directory.", self.tool_readfile, lambda attrs: f"Read {attrs.get('path')} from line {attrs.get('offset', 1)} for up to {attrs.get('limit', 200)} lines."),
            "patchfile": Tool("patchfile", {"name":"patchfile", "diff":"formal unified git diff to apply, with paths relative to the course directory. Example: diff --git a/resource/notes.md b/resource/notes.md\n--- a/resource/notes.md\n+++ b/resource/notes.md\n@@ -1 +1 @@\n-old text\n+new text\n"}, "Apply a formal unified git diff patch to files in the course directory. Prefer this over exact replacement. Use normal git diff syntax with a/ and b/ paths, include hunk headers, and keep all paths relative to the course directory.", self.tool_patchfile, lambda attrs: self._patch_summary(attrs)),
            "command": Tool("command", {"name":"command", "command":"shell command to run from the course directory"}, "Run a shell command from the course directory.", self.tool_command, lambda attrs: f"Run `{attrs.get('command')}` in the course directory."),
        }, approve=approve)

    def save_chat(self, chat: ChatBase):
        if chat.path is None:
            chat.saved_title = chat.saved_title or chat.title()
            path = self._unused_chat_path(chat.saved_title)
            chat.path = path
        else:
            path = os.path.expanduser(chat.path)
            chat.path = path
            if chat.saved_title is None and os.path.exists(path):
                chat.saved_title = self._read_chat(path)[0].get("title")
            chat.saved_title = chat.saved_title or os.path.splitext(os.path.basename(path))[0]

        os.makedirs(os.path.dirname(path), exist_ok=True)
        metadata = {
            "title": chat.saved_title,
            "summary": chat.summary(),
            "prefix": chat.prefix,
            "tools": sorted(chat.tools.keys()),
            "saved_at": datetime.now().isoformat(timespec="seconds"),
        }
        transcript = [
            {"prompt": prompt, "answers": answers}
            for prompt, answers in chat.transcript
        ]
        with open(path, 'w') as f:
            f.write("---\n")
            for key, value in metadata.items():
                f.write(f"{key}: {json.dumps(value)}\n")
            f.write("---\n")
            json.dump(transcript, f, indent=2)
            f.write("\n")
        return path

    def resume_chat(self, path: str) -> ChatBase:
        """ path is filename; relative to /history/ """
        path = self.path + "/history/" + path
        if not path.endswith(".chat"):
            raise ValueError("chat path must end with .chat")
        metadata, transcript = self._read_chat(path)
        chat = self.chat_base(metadata.get("prefix", ""))
        missing_tools = [name for name in metadata.get("tools", []) if name not in chat.tools]
        if missing_tools:
            raise KeyError(f"Saved chat requires missing tools: {missing_tools}")
        chat.path = path
        chat.saved_title = metadata.get("title")
        chat.transcript = [
            (entry["prompt"], entry.get("answers", []))
            for entry in transcript
        ]
        return chat

    def _read_chat(self, path: str) -> tuple[dict, list]:
        with open(path, 'r') as f:
            text = f.read()
        if not text.startswith("---\n"):
            raise ValueError("chat file is missing metadata header")
        _, header, body = text.split("---\n", 2)
        metadata = {}
        for line in header.splitlines():
            key, value = line.split(":", 1)
            metadata[key] = json.loads(value.strip())
        transcript = json.loads(body.strip() or "[]")
        return metadata, transcript

    def _unused_chat_path(self, title: str) -> str:
        history = self.path + "/history"
        os.makedirs(history, exist_ok=True)
        filename = re.sub(r"[^a-zA-Z0-9_-]+", "-", title).strip("-") or "untitled-chat"
        path = history + f"/{filename}.chat"
        i = 2
        while os.path.exists(path):
            path = history + f"/{filename}-{i}.chat"
            i += 1
        return path

    def tool_tree(self, _attrs: dict) -> str:
        lines = [self.path]
        for root, dirs, files in os.walk(self.path):
            dirs.sort()
            files.sort()
            rel_root = os.path.relpath(root, self.path)
            depth = 0 if rel_root == "." else rel_root.count(os.sep) + 1
            indent = "  " * (depth + 1)
            for dirname in dirs:
                lines.append(f"{indent}{dirname}/")
            for filename in files:
                lines.append(f"{indent}{filename}")
        return "\n".join(lines)

    def tool_readfile(self, attrs: dict) -> str:
        path = self._course_path(attrs["path"])
        offset = int(attrs.get("offset", 1))
        limit = int(attrs.get("limit", 200))
        if offset < 1:
            raise ValueError("offset must be at least 1")
        if limit < 1:
            raise ValueError("limit must be at least 1")

        with open(path, 'r') as f:
            lines = f.read().splitlines()

        start = offset - 1
        selected = lines[start:start + limit]
        return "\n".join(f"{start + i + 1}: {line}" for i, line in enumerate(selected))

    def tool_patchfile(self, attrs: dict) -> str:
        if "diff" in attrs:
            patch = attrs["diff"]
            self._validate_patch_paths(patch)
            check = subprocess.run(
                ["git", "apply", "--check", "-"],
                input=patch,
                cwd=self.path,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if check.returncode != 0:
                raise ValueError(check.stderr.strip() or "patch does not apply")
            applied = subprocess.run(
                ["git", "apply", "-"],
                input=patch,
                cwd=self.path,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if applied.returncode != 0:
                raise RuntimeError(applied.stderr.strip() or "patch failed")
            return "Applied patch."

        path = self._course_path(attrs["path"])
        old = attrs["old"]
        new = attrs["new"]

        with open(path, 'r') as f:
            before = f.read()
        if old not in before:
            raise ValueError("old text not found in file")
        after = before.replace(old, new, 1)

        diff = "".join(difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=attrs["path"],
            tofile=attrs["path"],
        ))
        with open(path, 'w') as f:
            f.write(after)
        return diff or "No changes."

    def _patch_summary(self, attrs: dict) -> str:
        if "diff" not in attrs:
            return f"Patch {attrs.get('path')} by replacing exact text."
        paths = []
        for line in attrs["diff"].splitlines():
            if line.startswith("+++ "):
                path = line.split(maxsplit=1)[1].split("\t", 1)[0]
                if path == "/dev/null":
                    continue
                if path.startswith("b/"):
                    path = path[2:]
                paths.append(path)
        if not paths:
            return "Apply a git diff patch to course files."
        return "Apply a git diff patch to " + ", ".join(paths[:3]) + ("..." if len(paths) > 3 else ".")

    def tool_command(self, attrs: dict) -> str:
        proc = subprocess.run(
            attrs["command"],
            shell=True,
            cwd=self.path,
            capture_output=True,
            text=True,
            timeout=int(attrs.get("timeout", 30)),
        )
        output = proc.stdout
        if proc.stderr:
            output += ("\n" if output else "") + proc.stderr
        return f"exit code: {proc.returncode}\n{output}".rstrip()

    def _course_path(self, path: str) -> str:
        relative = path.lstrip("/")
        full_path = os.path.abspath(os.path.join(self.path, relative))
        course_root = os.path.abspath(self.path)
        if full_path != course_root and not full_path.startswith(course_root + os.sep):
            raise ValueError("path must stay inside course directory")
        return full_path

    def _validate_patch_paths(self, patch: str):
        for line in patch.splitlines():
            paths = []
            if line.startswith("diff --git "):
                parts = line.split()
                if len(parts) >= 4:
                    paths.extend(parts[2:4])
            elif line.startswith("--- ") or line.startswith("+++ "):
                parts = line.split(maxsplit=1)
                if len(parts) == 2 and parts[1] != "/dev/null":
                    paths.append(parts[1].split("\t", 1)[0])

            for path in paths:
                clean_path = path
                if clean_path.startswith("a/") or clean_path.startswith("b/"):
                    clean_path = clean_path[2:]
                self._course_path(clean_path)

def test():
    COURSE_PATH = "~/Documents/pupil-ai/TestCourse"
    course = Course(COURSE_PATH, MODEL)
    course.init()
    course.write_cd(resources.example_course_17)
    # course.init_syllabus()
    chatting =  course.chat_base("Be concise and accurate, like an AI coding agent.")

    print(chatting.get_tools())
    while True:
        try:
            pr = input("> ")
        except EOFError:
            break
        if pr == ":q": 
            break
        print(chatting.chat(pr))

    if chatting.transcript:
        course.save_chat(chatting)


if __name__ == "__main__":
    print("Testing PupilAI harness.")
    # test()
