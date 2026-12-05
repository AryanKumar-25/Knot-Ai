"""Project Nexus core: tools, LLM, system prompt, tool budget and the LangGraph graph.

Importing this module has no side effects (no REPL, no .env loading, no network).
Call build_app(checkpointer) to get a compiled graph. Used by cli.py and server.py.
"""
import os
import json
import time
import uuid
import requests
import asyncio
from browser_use import Agent
from urllib.parse import urlparse, quote
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Any, Iterator, Optional
from langchain_core.messages import (
    BaseMessage, HumanMessage, SystemMessage, ToolMessage, AIMessage, AIMessageChunk,
)
from langchain_core.language_models.chat_models import BaseChatModel, generate_from_stream
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.tools import tool, StructuredTool
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
from langgraph.config import get_stream_writer
from langgraph.types import interrupt
from ddgs import DDGS
from playwright.sync_api import sync_playwright
from langchain_google_genai import ChatGoogleGenerativeAI
from e2b_code_interpreter import Sandbox
from e2b_desktop import Sandbox as DesktopSandbox
from browser_use import Browser
from browser_use import ChatGoogle

# Persistent browser profile shared with login_setup.py (override with NEXUS_CHROME_PROFILE)
CHROME_PROFILE_DIR = os.getenv("NEXUS_CHROME_PROFILE") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "nexus_chrome_profile"
)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"
MAX_TOOL_CALLS_PER_QUESTION = 4

SYSTEM_PROMPT = """You are Nexus, an autonomous personal assistant.
Tools:
- duckduckgo_search: use first for current events, facts, or finding URLs.
- pypi_package_info: use this FIRST for the latest version or release date of any Python package. It reads PyPI directly.
- scrape_website: read the full text of a specific URL when the search summaries are not enough.
- download_paper: download open-access PDFs (e.g. arXiv) to the local machine.
- run_python_code: run Python in a secure cloud sandbox for math, data analysis, or testing algorithms (always print() results).
- cloud_computer_action: control a cloud Linux desktop when a visual OS is needed.
- visible_web_surfer: drive the user's local logged-in browser for websites that need navigation or the user's accounts.
Rules:
- For a simple question, use at most 4 tool calls. Do not repeat the same or a near-identical search.
- If a page or search does not give a clear answer, answer with the best information you have and say what is uncertain. Do not keep searching forever.
- For versions and releases, prefer primary sources (e.g. pypi.org/project/<name> or the GitHub releases page).
- Be honest about sources: only say 'according to X' if a tool actually read X. If you only saw search snippets, say the answer comes from snippets and is not verified. Never invent dates or version numbers.
You MUST ask the user for explicit confirmation before posting, sending, or publishing anything on any account."""

BUDGET_PROMPT = (
    "Tool budget reached. Do not call any more tools. Answer now using only what the tool results above "
    "actually showed. Clearly say which parts are unverified or uncertain."
)

# Tools that must never run without an explicit approval from the user.
# Value = the argument that holds the task text shown on the approval card.
APPROVAL_TOOLS = {
    "visible_web_surfer": "task_description",
    "cloud_computer_action": "instruction",
}

TOOL_LABELS = {
    "duckduckgo_search": "Searching DuckDuckGo",
    "pypi_package_info": "Checking PyPI",
    "scrape_website": "Reading web page",
    "download_paper": "Downloading paper",
    "run_python_code": "Running code in sandbox",
    "cloud_computer_action": "Using cloud desktop",
    "visible_web_surfer": "Browsing with your browser",
}

DECLINED_RESULT = "User declined. The action was not run. Do not retry it unless the user asks again."


def load_env() -> None:
    """Load .env. .env wins over stale Windows environment variables."""
    load_dotenv(override=True)


def gemini_model() -> str:
    return os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)


def fake_mode() -> bool:
    return os.getenv("NEXUS_FAKE_LLM", "").strip().lower() in ("1", "true", "yes")


def model_label() -> str:
    return "Fake LLM (NEXUS_FAKE_LLM=1)" if fake_mode() else gemini_model()


class AgentState(TypedDict):
    """This adds the messages for LangGraph, ensuring a continuous memory timeline."""
    messages: Annotated[list[BaseMessage], add_messages]


# =====================================================================
# TOOLS
# =====================================================================
@tool
def duckduckgo_search(query:str) -> str:
    """
    Use this tool FIRST to search the internet for current events, facts, or to find specific URLs.
    It returns a list of the top 5 search results containing titles, URLs, and short summaries.
    Read the summaries to decide if you have enough information, or if you need to use the scrape tool on one of the URLs.
    """
    print(f" Searching DuckDuckGo for: '{query}'...")
    try:
        with DDGS() as ddgs:
            results=list(ddgs.text(query, max_results=5))

        if not results:
            return "DuckDuckGo returned no results. STOP searching and tell the user the search engine is blocking the request."

        formatted_results=[]
        for i, res in enumerate(results):
            formatted_results.append(
                f"Results {i+1}:\n"
                f"Title: {res.get('title', 'No title')}\n"
                f"URL: {res.get('href', 'No URL')}\n"
                f"Summary: {res.get('body', 'No summary')}\n"
                + "-" * 20
            )

        return "\n".join(formatted_results)
    except Exception as e:
        return f"Error executing search: {str(e)}"

@tool
def pypi_package_info(package_name: str) -> str:
    """
    Use this to get the exact latest version, release date and summary of a Python package on PyPI
    (e.g. 'langgraph'). It reads the PyPI API directly, so it is far more reliable than web search
    for any 'latest version' or 'latest release' question about a Python package.
    """
    print(f" Checking PyPI for: '{package_name}'...")
    try:
        response = requests.get(f"https://pypi.org/pypi/{quote(package_name.strip())}/json", timeout=15)
        if response.status_code == 404:
            return f"No package named '{package_name}' exists on PyPI."
        response.raise_for_status()
        data = response.json()
        version = data["info"]["version"]
        files = data["releases"].get(version) or []
        uploaded = files[0]["upload_time"] if files else "unknown"
        return (
            f"Package: {data['info']['name']}\n"
            f"Latest version: {version}\n"
            f"Uploaded (UTC): {uploaded}\n"
            f"Summary: {data['info'].get('summary')}\n"
            f"Source: read directly from the PyPI API (https://pypi.org/project/{package_name}/)"
        )
    except Exception as e:
        return f"Could not read PyPI: {str(e)}"

@tool
def scrape_website(url: str) -> str:
    """
    Use this tool SECOND. If the search tool gives you a URL that you need to read in full,
    pass that single URL into this tool. It will physically open a browser, bypass firewalls,
    and read the entire article/documentation for you.
    """
    print(f" Spinning up Brave to scrape: {url}...")

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=False)
## here we are specifying the website that we are not a robot we are a normal human on mac
            context = browser.new_context(
                user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
            )
            page = context.new_page()

            page.goto(url, wait_until="domcontentloaded", timeout=15000)

            page.wait_for_timeout(4000)

            raw_text =page.inner_text("body")

            browser.close()

            clean_text = raw_text[:15000]

            return f"Successfully scraped a website. Here is the content: \n\n{clean_text}"
    except Exception as e:
        return f"Error scrapping the website. The firewall might have blocked it, or it si timed out:{str(e)}"

@tool
def download_paper(url: str) -> str:
    """
    Use this tool to physically download Open Access research papers (PDFs), specifically from ArXiv or other open directories.
    Pass the direct URL of the PDF to this tool. It will save the file to the local machine and return the file path.
    """
    print(f" Initiating the downlaod from {url}...")

    try:

        folder_name = "Nexus_Research_Papers"
        os.makedirs(folder_name, exist_ok=True)

        # Use the last path segment (e.g. arxiv.org/pdf/1706.03762 -> 1706.03762.pdf)
        filename = urlparse(url).path.rstrip("/").split("/")[-1]
        if not filename:
            filename = "downloaded_research_paper.pdf"
        elif not filename.lower().endswith(".pdf"):
            filename += ".pdf"

        filepath = os.path.join(folder_name, filename)

        response = requests.get(url, stream=True, timeout=15)
        response.raise_for_status()

        with open(filepath, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        return f"Success! The paper was safely downloaded and saved locally at: {filepath}"
    except Exception as e:
        return f"failed to download the paper. It might be paywalled ot the URL is invalid. Error: {str(e)}"

@tool
def run_python_code(code: str) ->str:
    """
    Use this tool to execute Python code in a secure cloud sandbox.
    Pass the raw Python code as a string. Use this tool ONLY when you need to perform complex math, data analysis, or test an algorithm.
    """
    print("Spinning up my personal computer for performing this in a secure enviroment to execute this work")
    try:
        # Spin up the cloud container (it automatically reads your .env key)
        with Sandbox() as sandbox:
            # Execute the AI's code
            execution = sandbox.run_code(code)

        # Check if the AI wrote bad code that crashed
        if execution.error:
            return f"Error executing code: {execution.error.name}: {execution.error.value}"

        # print() output lives in logs.stdout; execution.text only holds the last expression's value
        stdout = "".join(execution.logs.stdout).strip()
        last_value = (execution.text or "").strip()
        output = "\n".join(part for part in (stdout, last_value) if part)

        if not output:
            return "Code executed successfully, but there was no output. You MUST use a print() statement in your Python code so I can read the result. Try again."

        # Return the clean output back to the Brain
        return f"Code executed successfully. Output:\n{output}"
    except Exception as e:
        return f"Sandbox network failure: {str(e)}"

@tool
def cloud_computer_action(instruction: str) -> str:
    """
    Use this tool to physically control a cloud computer desktop.
    You can use this to open web browsers, type, and navigate a visual OS.
    """
    print(f"🖥️ [CLOUD DESKTOP] Provisioning secure Linux GUI... executing: {instruction}")

    try:
        # 1. Spin up the visual desktop computer
        desktop = DesktopSandbox.create()

        # 2. Start the live video feed (VNC) so humans can watch
        desktop.stream.start()
        stream_url = desktop.stream.get_url()
        print(f" LIVE STREAM ACTIVATED! Click here to watch the AI: {stream_url}")
        # 3. For the Hackathon Demo: Force the desktop to open Chrome and type
        # (In a fully autonomous loop, Claude would take screenshots and calculate X/Y clicks h
        desktop.launch('google-chrome')
        desktop.wait(3000) # Wait 3 seconds for Chrome to open

        # 4. Have the computer physically type out the AI's instruction
        desktop.write(instruction)
        desktop.press("enter")

        # Keep the stream alive for 10 seconds so the judges can watch it happen
        desktop.wait(10000)

        desktop.kill() # Terminate the cloud computer
        return f"Successfully opened Chrome and executed: {instruction}. Stream URL was generated."

    except Exception as e:
        return f"Cloud Desktop failed: {str(e)}"


@tool
def visible_web_surfer(task_description: str) -> str:
    """Use this tool ONLY when you need to physically navigate websites..."""
    print(f"🌐 [GUI AGENT] Taking over local browser to execute: {task_description}")

    async def run_browser_task():
        # THE FIX: We are using the official browser-use wrapper now!
        browser_llm = ChatGoogle(
            model=gemini_model(),
            api_key=os.getenv("GOOGLE_API_KEY")
        )

        # Configure the persistent browser
        persistent_browser = Browser(
            user_data_dir=CHROME_PROFILE_DIR
        )

        # Pass them to the Agent
        browser_agent = Agent(
            task=task_description,
            llm=browser_llm,
            browser=persistent_browser
        )

        result = await browser_agent.run()
        return result

    try:
        final_result = asyncio.run(run_browser_task())
        return f"Browser task completed. AI saw and extracted this: {final_result}"
    except Exception as e:
        print(f"[GUI ERROR]: {str(e)}")
        return f"Browser navigation failed: {str(e)}"


ALL_TOOLS = [visible_web_surfer, cloud_computer_action, run_python_code, download_paper,
             scrape_website, duckduckgo_search, pypi_package_info]


# =====================================================================
# FAKE LLM MODE (NEXUS_FAKE_LLM=1): no API key, no network, no browsers
# =====================================================================
FAKE_TOOL_RESULTS = {
    "duckduckgo_search": (
        "Results 1:\nTitle: Knot AI - Inference Opportunity India\nURL: https://example.com/knot-report\n"
        "Summary: A canned search result from the fake tool.\n" + "-" * 20
    ),
    "pypi_package_info": "Package: langgraph\nLatest version: 0.0.0-fake\nUploaded (UTC): unknown\nSummary: canned PyPI result",
    "scrape_website": "Successfully scraped a website. Here is the content: \n\n(canned page text from the fake tool)",
    "download_paper": "Success! The paper was safely downloaded and saved locally at: Nexus_Research_Papers/fake.pdf",
    "run_python_code": "Code executed successfully. Output:\n42",
    "cloud_computer_action": "Successfully opened Chrome and executed the instruction (fake cloud desktop, nothing ran).",
    "visible_web_surfer": "Browser task completed (fake browser, nothing was opened). The page headline was: Example Domain",
}


def _fake_tool(real):
    def run(**kwargs):
        time.sleep(float(os.getenv("NEXUS_FAKE_TOOL_DELAY", "0.8")))
        return FAKE_TOOL_RESULTS.get(real.name, "Fake tool result.")
    return StructuredTool.from_function(func=run, name=real.name, description=real.description,
                                        args_schema=real.args_schema)


class FakeProviderError(Exception):
    """Mimics a Gemini 400 error so the UI's error display can be tested."""
    def __init__(self):
        self.body = {"error": {"code": 400, "status": "INVALID_ARGUMENT",
                               "message": "Simulated provider error: Request contains an invalid argument. (NEXUS_FAKE_LLM)"}}
        super().__init__(f"400 INVALID_ARGUMENT. {self.body}")


FAKE_TABLE_REPLY = """## Inference demand snapshot

Here is a short summary with a table, a list and some code.

| Segment | 2025 share | Growth |
|---|---|---|
| Consumer apps | 42% | High |
| Enterprise copilots | 35% | Very high |
| Public sector | 23% | Medium |

- Demand is concentrated in **consumer apps**.
- Enterprise use is growing fastest.
- See the [Knot report](https://example.com/knot-report) for details.

```python
share = {"consumer": 42, "enterprise": 35, "public": 23}
print(max(share, key=share.get))
```

Use `print()` to see the result."""

FAKE_HTML_REPLY = """Raw HTML from the model must be shown as text, not run:

<script>alert("xss")</script>
<img src=x onerror="alert('xss')">

[a javascript link](javascript:alert(1)) and a [normal link](https://example.com)."""


class FakeNexusLLM(BaseChatModel):
    """Canned, streaming chat model used when NEXUS_FAKE_LLM=1.

    Keywords in the user's message pick the script:
      "error"  -> streams a few tokens then raises a simulated provider 400
      "browse" -> calls visible_web_surfer (approval needed)
      "cloud"  -> calls cloud_computer_action (approval needed)
      "loop"   -> keeps calling the search tool until the tool budget stops it
      "tool" / "search" -> calls duckduckgo_search once
      "table"  -> markdown answer with a table, list, link and code
      "html"   -> answer containing raw HTML (sanitizer test)
      otherwise a short canned answer
    """
    delay: float = 0.03

    @property
    def _llm_type(self) -> str:
        return "fake-nexus"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return generate_from_stream(self._stream(messages, stop=stop, run_manager=run_manager, **kwargs))

    def _stream(self, messages, stop=None, run_manager=None, **kwargs) -> Iterator[ChatGenerationChunk]:
        delay = float(os.getenv("NEXUS_FAKE_DELAY", self.delay))
        human_idx = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        last_text = content_text(messages[human_idx].content)
        if last_text == BUDGET_PROMPT:
            yield from self._text("The tool budget for this question is used up, so this answer only uses the "
                                  "canned search result above. It is **unverified**.", delay)
            return
        tool_results = [m for m in messages[human_idx + 1:] if isinstance(m, ToolMessage)]
        lower = last_text.lower()
        if "loop" in lower:
            yield self._tool_call("duckduckgo_search", {"query": f"loop search {len(tool_results) + 1}"})
            return
        if tool_results:
            last = tool_results[-1]
            if content_text(last.content).startswith("User declined"):
                yield from self._text("Okay, I did **not** run that action because you declined it. "
                                      "Tell me if you want to try something else.", delay)
            else:
                first_line = content_text(last.content).strip().splitlines()[0]
                yield from self._text(f"The `{last.name}` tool finished. First line of its result:\n\n> {first_line}\n\n"
                                      "That is all the fake model knows.", delay)
            return
        if "error" in lower:
            yield from self._text("Let me check that for you", delay)
            raise FakeProviderError()
        if "browse" in lower:
            yield from self._text("I need to use your browser for this. ", delay)
            yield self._tool_call("visible_web_surfer", {"task_description": "Open https://example.com and read the main headline."})
            return
        if "cloud" in lower:
            yield self._tool_call("cloud_computer_action", {"instruction": "Open google-chrome and search for Knot AI"})
            return
        if "tool" in lower or "search" in lower:
            yield from self._text("Let me search for that. ", delay)
            yield self._tool_call("duckduckgo_search", {"query": last_text[:80]})
            return
        if "table" in lower:
            yield from self._text(FAKE_TABLE_REPLY, delay / 3)
            return
        if "html" in lower:
            yield from self._text(FAKE_HTML_REPLY, delay)
            return
        yield from self._text("Hello! This is a **canned reply** from the fake LLM. It streams word by word "
                              "so the interface can be tested without an API key.", delay)

    @staticmethod
    def _text(text: str, delay: float) -> Iterator[ChatGenerationChunk]:
        for piece in _split_keep_spaces(text):
            time.sleep(delay)
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece))

    @staticmethod
    def _tool_call(name: str, args: dict) -> ChatGenerationChunk:
        return ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=[
            {"name": name, "args": json.dumps(args), "id": f"call_{uuid.uuid4().hex[:10]}", "index": 0}]))


def _split_keep_spaces(text: str) -> list[str]:
    pieces, current = [], ""
    for ch in text:
        current += ch
        if ch in " \n":
            pieces.append(current)
            current = ""
    if current:
        pieces.append(current)
    return pieces


# =====================================================================
# HELPERS
# =====================================================================
def content_text(content: Any) -> str:
    """Plain text from a message's content (Gemini may return a list of parts)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict) and part.get("type", "text") == "text":
                out.append(part.get("text", ""))
        return "".join(out)
    return "" if content is None else str(content)


def format_error(e: BaseException) -> str:
    """The provider's real error (e.g. Google's 400 body), not just the status code."""
    text = f"{type(e).__name__}: {e}"
    extra = getattr(e, "body", None) or getattr(getattr(e, "response", None), "text", None)
    if extra and str(extra) not in text:
        text += f"\nDetails: {extra}"
    return text


def _repair_history(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Make a thread valid for the provider even if an earlier turn failed or was stopped.

    - Every tool call gets a tool result (a placeholder if it never ran).
    - Two user messages in a row get a short assistant placeholder between them.
    Only the list sent to the model is patched; the saved thread is not rewritten.
    """
    fixed: list[BaseMessage] = []
    for i, m in enumerate(messages):
        if isinstance(m, HumanMessage) and fixed and isinstance(fixed[-1], HumanMessage):
            fixed.append(AIMessage(content="(The previous request did not complete.)"))
        fixed.append(m)
        if isinstance(m, AIMessage) and m.tool_calls:
            answered = set()
            for later in messages[i + 1:]:
                if isinstance(later, ToolMessage):
                    answered.add(later.tool_call_id)
                else:
                    break
            for tc in m.tool_calls:
                if tc["id"] not in answered:
                    fixed.append(ToolMessage(content="Not run: the previous request was interrupted or failed.",
                                             tool_call_id=tc["id"], name=tc["name"]))
    return fixed


def _is_approved(answer: Any) -> bool:
    if isinstance(answer, dict):
        answer = answer.get("approved")
    if isinstance(answer, str):
        return answer.strip().lower() in ("y", "yes", "approve", "approved")
    return answer is True


def trim(text: str, limit: int = 2000) -> str:
    return text if len(text) <= limit else text[:limit] + f"\n... [{len(text) - limit} more characters]"


# =====================================================================
# GRAPH
# =====================================================================
def build_app(checkpointer=None):
    """Build and compile the Nexus graph. Loads .env (override=True) first."""
    load_env()
    if fake_mode():
        llm = FakeNexusLLM()
        tools = [_fake_tool(t) for t in ALL_TOOLS]
    else:
        llm = ChatGoogleGenerativeAI(
            model=gemini_model(),
            google_api_key=os.getenv("GOOGLE_API_KEY")
        )
        tools = ALL_TOOLS
    tools_by_name = {t.name: t for t in tools}
    llm_with_tools = llm.bind_tools(tools)

    # --- AGENT NODE (THE BRAIN) ---
    def agent_node(state: AgentState):
        print("[BRAIN] Analyzing the state and thinking...")
        messages = _repair_history(state["messages"])

        # Count tool results since the user's latest message (the per-question tool budget)
        tool_calls_used = 0
        for message in reversed(messages):
            if isinstance(message, HumanMessage):
                break
            if isinstance(message, ToolMessage):
                tool_calls_used += 1

        # .invoke streams token by token when the graph runs with stream_mode="messages"
        # (LangGraph attaches a streaming callback, so the model uses its streaming API).
        if tool_calls_used >= MAX_TOOL_CALLS_PER_QUESTION:
            print("[BRAIN] Tool budget used up. Forcing a final answer.")
            get_stream_writer()({"type": "notice", "text": (
                f"Tool budget reached ({MAX_TOOL_CALLS_PER_QUESTION} tool calls for this question). "
                "Nexus is answering with what it has.")})
            # No tools bound here, so the model must answer with what it has
            messages = messages + [HumanMessage(content=BUDGET_PROMPT)]
            response = llm.invoke(messages)
        else:
            response = llm_with_tools.invoke(messages)

        return {"messages": [response]}

    # --- TOOLS NODE (THE HANDS), with the approval gate ---
    def tools_node(state: AgentState):
        last = state["messages"][-1]
        # 1. Ask for every approval first, so no tool runs twice when the node resumes.
        approved: dict[str, bool] = {}
        for tc in last.tool_calls:
            if tc["name"] in APPROVAL_TOOLS:
                arg = APPROVAL_TOOLS[tc["name"]]
                task = tc["args"].get(arg) if isinstance(tc["args"], dict) else None
                answer = interrupt({
                    "type": "approval",
                    "tool_call_id": tc["id"],
                    "tool": tc["name"],
                    "label": TOOL_LABELS.get(tc["name"], tc["name"]),
                    "task": task if isinstance(task, str) else json.dumps(tc["args"]),
                })
                approved[tc["id"]] = _is_approved(answer)
        # 2. Run the tools (never an approval tool that was not explicitly approved).
        results = []
        for tc in last.tool_calls:
            name = tc["name"]
            if name in APPROVAL_TOOLS and not approved.get(tc["id"], False):
                results.append(ToolMessage(content=DECLINED_RESULT, tool_call_id=tc["id"], name=name))
                continue
            selected = tools_by_name.get(name)
            if selected is None:
                results.append(ToolMessage(content=f"Error: unknown tool '{name}'.", tool_call_id=tc["id"],
                                           name=name, status="error"))
                continue
            try:
                output = selected.invoke(tc["args"])
                results.append(ToolMessage(content=str(output), tool_call_id=tc["id"], name=name))
            except Exception as e:
                results.append(ToolMessage(content=f"Error running {name}: {format_error(e)}",
                                           tool_call_id=tc["id"], name=name, status="error"))
        return {"messages": results}

    # --- ROUTER (THE TRAFFIC COP) ---
    def route_agent_action(state: AgentState):
        """Checks if the AI wants to use a tool or if it is finished."""
        last_message = state["messages"][-1]
        if getattr(last_message, "tool_calls", None):
            print(" [ROUTER] Tool call detected. Handing this to the tool...")
            return "tools_node"
        print("[ROUTER] Task completed. Ending the loop.")
        return END

    workflow = StateGraph(AgentState)
    workflow.add_node("agent_node", agent_node)
    workflow.add_node("tools_node", tools_node)
    workflow.set_entry_point("agent_node")
    workflow.add_conditional_edges("agent_node", route_agent_action, {"tools_node": "tools_node", END: END})
    workflow.add_edge("tools_node", "agent_node")
    return workflow.compile(checkpointer=checkpointer)


def new_turn_input(app, config, text: str) -> dict:
    """The graph input for a new user message (system prompt only on the first turn)."""
    new_messages: list[BaseMessage] = [HumanMessage(content=text)]
    if not app.get_state(config).values.get("messages"):
        new_messages.insert(0, SystemMessage(content=SYSTEM_PROMPT))
    return {"messages": new_messages}


def pending_approval(app, config) -> Optional[dict]:
    state = app.get_state(config)
    for intr in getattr(state, "interrupts", ()) or ():
        if isinstance(intr.value, dict) and intr.value.get("type") == "approval":
            return intr.value
    return None


# =====================================================================
# UI EVENTS
# =====================================================================
def stream_events(app, config, graph_input) -> Iterator[dict]:
    """Run the graph and yield UI events:
    token, tool_start, tool_end, notice, approval."""
    for mode, data in app.stream(graph_input, config, stream_mode=["messages", "updates", "custom"]):
        if mode == "messages":
            chunk, meta = data
            if meta.get("langgraph_node") != "agent_node":
                continue
            if isinstance(chunk, (AIMessageChunk, AIMessage)):
                text = content_text(chunk.content)
                if text:
                    yield {"type": "token", "text": text}
        elif mode == "custom":
            if isinstance(data, dict) and data.get("type") == "notice":
                yield data
        elif mode == "updates":
            for node, update in data.items():
                if node == "__interrupt__":
                    for intr in update:
                        if isinstance(intr.value, dict) and intr.value.get("type") == "approval":
                            yield dict(intr.value)
                elif node == "agent_node" and update:
                    for msg in update.get("messages", []):
                        for tc in getattr(msg, "tool_calls", None) or []:
                            yield {"type": "tool_start", "id": tc["id"], "name": tc["name"],
                                   "label": TOOL_LABELS.get(tc["name"], tc["name"]), "input": tc["args"],
                                   "needs_approval": tc["name"] in APPROVAL_TOOLS}
                elif node == "tools_node" and update:
                    for msg in update.get("messages", []):
                        text = content_text(msg.content)
                        status = "declined" if text.startswith("User declined") else (
                            "error" if getattr(msg, "status", "success") == "error" else "done")
                        yield {"type": "tool_end", "id": msg.tool_call_id, "name": msg.name,
                               "output": trim(text), "status": status}


def history_turns(messages: list[BaseMessage], pending: Optional[dict] = None) -> list[dict]:
    """Rebuild the chat for the UI from the saved thread."""
    turns: list[dict] = []
    current: Optional[dict] = None
    tool_parts: dict[str, dict] = {}
    tools_since_user = 0
    for m in messages:
        if isinstance(m, SystemMessage):
            continue
        if isinstance(m, HumanMessage):
            turns.append({"role": "user", "text": content_text(m.content)})
            current, tools_since_user = None, 0
            continue
        if current is None:
            current = {"role": "assistant", "parts": []}
            turns.append(current)
        if isinstance(m, AIMessage):
            text = content_text(m.content)
            if text.strip():
                current["parts"].append({"type": "text", "text": text})
            for tc in m.tool_calls or []:
                part = {"type": "tool", "id": tc["id"], "name": tc["name"],
                        "label": TOOL_LABELS.get(tc["name"], tc["name"]), "input": tc["args"],
                        "output": None, "status": "not_run"}
                tool_parts[tc["id"]] = part
                current["parts"].append(part)
        elif isinstance(m, ToolMessage):
            text = content_text(m.content)
            part = tool_parts.get(m.tool_call_id)
            if part is not None:
                part["output"] = trim(text)
                part["status"] = "declined" if text.startswith("User declined") else (
                    "error" if getattr(m, "status", "success") == "error" else "done")
            tools_since_user += 1
            if tools_since_user == MAX_TOOL_CALLS_PER_QUESTION:
                current["parts"].append({"type": "notice", "text": (
                    f"Tool budget reached ({MAX_TOOL_CALLS_PER_QUESTION} tool calls for this question). "
                    "Nexus is answering with what it has.")})
    if pending and pending.get("tool_call_id") in tool_parts:
        tool_parts[pending["tool_call_id"]]["status"] = "awaiting"
        current = turns[-1] if turns and turns[-1]["role"] == "assistant" else None
        if current is not None:
            current["parts"].append(dict(pending))
    return turns
