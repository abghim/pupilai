import urllib.request
import json
import os
import os.path
import re
from datetime import datetime

try:
    from . import resources
except ImportError:
    import resources

OLLAMA_LOCALHOST = "http://localhost:8282"
MAX_TRANSCRIPT_LINES = 300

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
    def __init__(self, model: str, reasoning: str ="low", verb: str = "medium"):
        self.model = model
        self.reasoning = reasoning
        self.verbosity = verb
    def gen(self, qry: str) -> str:
        """Queries Ollama model via REST API. Accepts raw prompt and emits string response."""
        payload = {"model":self.model, "prompt":qry, "stream":False, "system":"", "options": {"reasoning_effort":self.reasoning, "text_verbosity": self.verbosity}}
        request = urllib.request.Request(OLLAMA_LOCALHOST + "/api/generate", data=json.dumps(payload).encode("utf-8"), method="POST")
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
    def __init__(self, name: str, explain_attrs: dict, explain: str, func):
        self.name = name
        self.explain_attrs = dict(explain_attrs)
        self.explain_attrs["name"] = name
        self.explain = explain
        self.func = func

    def call(self, attrs: dict):
        print(f"* tool call {self.name}")
        return ToolResult(self, attrs, self.func(attrs))


    def __repr__(self) -> str:
        return f"""
tool {self.name}: {self.explain}
example: <tool>{json.dumps(self.explain_attrs)}</tool>
"""

class ChatBase:
    def __init__(self, raw_model: RawModel, prefix: str, tools: dict, transcript_prev=""):
        self.model = raw_model
        self.prefix = prefix
        self.transcript_prev = transcript_prev
        self.transcript = []
        self.tools = tools
        self.path = None
        self.saved_title = None

    def get_transcript(self) -> str:
        ret = ""
        for qry, ans in self.transcript:
            ret += f"Prompt: {qry}\n"
            for a in ans:
                ret += f"Tool: {a['text']}\n" if a["type"] == "tool" else f"Response: {a['text']}\n"

            ret += "-----------------\n"
        if self.transcript_prev:
            return clip(self.transcript_prev + "\n-----------------\n" + ret)
        return clip(ret)

    def get_tools(self) -> str:
        return "\n".join([repr(tool) for _,tool in self.tools.items()])

    def get_prompt(self, prompt: str) -> str:
        return f"""
You are engaging in a conversation with the user.
Your response must include exactly one <final>...</final> or exactly one <tool>...</tool>.
    example: <final>Done.</final>
    example2: <tool>{{"name": "tree"}}</tool>
Use tools instead of guessing for information.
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
        # parses text to find the last occurrence of <tool>...</tool> or <final>...</final>. Return either
        # {"type": "tool", "json": {... parse string inside tool tag and put json as dict here using json module}}
        # or {"type": "final", "text": "text response"}
        tool_start = text.rfind("<tool>")
        final_start = text.rfind("<final>")
        if tool_start == -1 and final_start == -1:
            final_text = text.strip()
            if final_text.endswith("</final>"):
                final_text = final_text[:-len("</final>")].strip()
            return {"type": "final", "text": final_text}

        if tool_start > final_start:
            tool_end = text.find("</tool>", tool_start)
            if tool_end == -1:
                raise ValueError("Model response contains an unclosed <tool> tag")
            raw_json = text[tool_start + len("<tool>"):tool_end].strip()
            parsed_json = json.loads(raw_json)
            if not isinstance(parsed_json, dict) or "name" not in parsed_json:
                raise ValueError("Tool response must be a JSON object containing a name")
            return {"type": "tool", "json": parsed_json}

        final_end = text.find("</final>", final_start)
        if final_end == -1:
            raise ValueError("Model response contains an unclosed <final> tag")
        return {"type": "final", "text": text[final_start + len("<final>"):final_end].strip()}

    def chat(self, prompt: str) -> str:
        self.transcript.append((prompt, []))
        while True:
            response = self._parse(self.model.gen(self.get_prompt(prompt)))
            if response["type"] == "final":
                self.transcript[len(self.transcript)-1][1].append({"type":"final", "text":response["text"]})
                return response["text"]
            try:
                tool_name = response["json"]["name"]
                tool = self.tools[tool_name]
            except KeyError:
                raise KeyError(f"Tool {response['json'].get('name')} does not exist in this chat") from None
            try:
                call = tool.call(response["json"])
            except Exception as exc:
                raise RuntimeError(f"Tool {tool.name} returned an error") from exc
            self.transcript[len(self.transcript)-1][1].append({"type":"tool", "text":repr(call)})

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

    def chat_base(self, prefix: str) -> ChatBase:
        return ChatBase(self.model, prefix, {
            "tree": Tool("tree", {"name":"tree"}, "Lists the file hierarchy of the course directory.", self.tool_tree),
            # implement new tools.
            "read": Tool("readfile",{"name":"readfile", "path":"use file path relative to course directory, like /history/example.chat", "offset":"line to start reading from", "limit": "read at most how many lines"}, "read contents of a file", self.tool_readfile )
            "write": Tool(...)
        })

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

def test():
    COURSE_PATH = "~/Documents/pupil-ai/TestCourse"
    course = Course(COURSE_PATH, MODEL)
    course.init()
    course.write_cd(resources.example_course_17)
    # course.init_syllabus()
    chatting =  course.resume_chat("course-directory-summary-06-21-2026.chat") #course.chat_base("This is a generic chat. Be concise and friendly.")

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
