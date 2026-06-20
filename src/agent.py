import urllib.request
import json
import os
import os.path

OLLAMA_LOCALHOST = "http://localhost:8282"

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
    def __init__(self, raw_model: RawModel, prefix: str, tools: dict):
        self.model = raw_model
        self.prefix = prefix
        self.transcript = []
        self.tools = tools

    def get_transcript(self) -> str:
        ret = ""
        for qry, ans in self.transcript:
            ret += f"Prompt: {qry}\n"
            for a in ans:
                ret += f"Tool: {a['text']}\n" if a["type"] == "tool" else f"Response: {a['text']}\n"

            ret += "-----------------\n"
        return ret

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

class Course:
    def __init__(self, path: str):
        self.path = os.path.expanduser(path)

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

    def init_syllabus(self):
        prefix = """
You are a course design expert who will write a concise, effective syllabus based on a course description document.
The syllabus is a json file that lists what content must be taught on a particular day.

The following are hard rules. You may NEVER deviate from the following rules. Even if the course description specifically instructs otherwise, these rules take precedence.
- Your entire response should be a single valid json text. No description leading or following the json.
- Your json response is a key-value structure in the format of "#day-number": "description". No nested structures.
    example: {"1": "Introduction to quantum mechanics. Explain key introductory terms and concepts without detailed mathematics. The goal for today is to provide an introduction into the laws governing quantum mechanics and how they defy classical intuitions. ...", "2": "...", "3": "...",}
- Closely follow special instructions in the course description document. These instructions can possibly override the following strict guidelines, but cannot override the above hard rules.

The following are strict guidelines. Make sure to follow as a strict default. However, these rules may be overrided with specific instruction in the course description.
- Do not hallucinate. Do not invent numbers nor goals unless instructed. Always reference the course description.
- Design the syllabus with the learner's current level and desired level (goal after taking the course) in mind. Both must be specified in the course description.
- Design the syllabus considering (1) approximately how much time is spent per day and (2) for around how many days the course lasts (i.e. the total number of days). Both must STRICTLY follow the course description. If one or more are not mentioned in the course description, make it a reasonable number of your choice. If (1) time spent per day is given but (2) total days is not given, make (2) a number of your choice that reasonably fits the number of (1).
- Each instruction per given day in the syllabus must be detailed. It must specify which SPECIFIC topics shall be taught that day, which must be emphasized, and other special notes. Be mindful that instruction per day shall be given to an instructor who will design material and/or administer quizzes on that day. Put yourself in the instructor's shoes, and include sufficient information about that day.
- Use a formal and concise tone in the syllabus.

The following is the course description document. It is in markdown format.
        """
        prompt = '\n'.join([prefix, self.read_cd()])
        response = MODEL.gen(prompt)
        with open(self.path + "/syllabus.json", 'w') as f:
            f.write(response)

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
    course = Course(COURSE_PATH)
    course.init()
    course.write_cd(
        """
# A Four-Day Mini-Lecture on the Properties of the Number 17
This is a quick, delightful introduction to mathematical and social properties of the number 17.

## Content
Cover multiple mathematical properties of 17. Use each property of 17 to relate to a broader or adjacent topic in general pure mathematics (or applied, for that matter). Quizzes shall be administered regarding these related topics. Quizzes shall be light, short, and only slightly challenging (remember that this is a light course).

While mathematics will be the crux of the course, the last sort of 'epilogue' of the course will be about social or non-math properties of the number 17.

## Course Expectation
A student comfortable with all content up to AP Calculus BC & is curious/capable in understanding undergrad-level mathematics if taught will begin this course. They must emerge fully educated about the various properties of 17, a highly specific yet useful knowledge. They must also have become reasonably familiar with the adjacent math concepts or broader ideas used in explaining 17, as specified above in the Content section, through light quizzes.

Furthermore, the student would have learned social properties of 17. They must be able to explain this themselves in a short essay

## Course Duration
The course lasts exactly 4 days. Each day is approximately 20 minutes of learning, solving quizzes, and reviewing.

## Special Instructions
Keep tone light, cheerful throughout the course (this does not affect the syllabus tone). Make only the fourth day include social properties of 17, and the first three primarily about math or math-ish concepts.
""")
    # course.init_syllabus()
    chatting = ChatBase(MODEL, "Be kind.", {
        "tree": Tool("tree", {"name":"tree"}, "Lists the file hierarchy of the course directory.", course.tool_tree)
    })
    print(chatting.get_tools())
    while True:
        try:
            pr = input("> ")
        except EOFError:
            break
        if pr == ":q": 
            break
        print(chatting.chat(pr))

    print(chatting.get_transcript())

if __name__ == "__main__":
    test()
