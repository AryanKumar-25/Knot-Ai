# Project Nexus

A personal AI agent that acts instead of just chatting. Give it a task and it picks a tool: web search, page reading, a PyPI version lookup, Python in a cloud sandbox, or a real browser. It remembers the conversation, and it asks for your approval before it touches your browser or a cloud desktop.

Built with LangGraph and Google Gemini. It has a Knot-themed web chat and a terminal chat.

## What it can do

| Tool | What it does |
|---|---|
| `duckduckgo_search` | Web search. Returns title, URL and summary for the top results. |
| `pypi_package_info` | Exact latest version and release date of a Python package, read straight from PyPI. Use this for "latest version" questions. |
| `scrape_website` | Opens a page in Chrome and reads its text (first 15,000 characters). |
| `download_paper` | Saves an open-access PDF (for example from arXiv) to `Nexus_Research_Papers/`. |
| `run_python_code` | Runs Python in an isolated E2B cloud sandbox and returns the printed output. |
| `visible_web_surfer` | Drives a real Chrome browser with your saved logins (via browser-use). **Needs your approval every time.** |
| `cloud_computer_action` | Controls an E2B cloud Linux desktop. **Needs your approval every time.** |

## How it works

One Gemini model sits in a LangGraph loop: it reads the conversation, decides whether to call a tool, runs it, and repeats until it can answer.

- **Memory:** each chat keeps its history. The web UI saves chats in a local SQLite file, so they survive restarts. The terminal chat keeps memory only for the session.
- **Tool budget:** at most 4 tool results per question. After that the model can't call more tools and must answer with what it has, saying what is unverified.
- **Approval gate:** before `visible_web_surfer` or `cloud_computer_action` runs, the graph pauses and shows you the exact task. Approve or Cancel in the web UI, `y/n` in the terminal. Nothing runs without a yes.
- **Errors:** if Gemini rejects a request, you see Google's real error message, and the chat keeps working.

## Setup

You need Python. It was built and tested on Python 3.13.

1. Clone the repo and go into the folder that contains `server.py`:
```bash
git clone https://github.com/AryanKumar-25/Knot-Ai.git
cd Knot-Ai/nexus
```

2. Create a virtual environment and install the packages:
```bash
python -m venv venv
venv\Scripts\activate          # Windows PowerShell: venv\Scripts\Activate.ps1
pip install -r requirements.txt
playwright install chromium
```
Don't keep the venv inside a OneDrive or Dropbox folder: syncing thousands of files makes it slow.

3. Get two keys:
- **Gemini:** a free key from aistudio.google.com/apikey
- **E2B:** a key from e2b.dev (needed for the code sandbox and cloud desktop)

4. Create a file named `.env` in this folder:
```
GOOGLE_API_KEY=your_gemini_key
E2B_API_KEY=your_e2b_key
ANONYMIZED_TELEMETRY=false
```
`.env` is in `.gitignore`. Never commit it.

## Run it

Web chat:
```bash
python server.py
```
Open http://127.0.0.1:8000. The server only listens on your own computer.

Terminal chat:
```bash
python cli.py
```
Type `exit` or `quit` to leave.

## Optional settings (in `.env`)

| Setting | Default | What it does |
|---|---|---|
| `GEMINI_MODEL` | `gemini-3.5-flash` | Which Gemini model to use. If you get "model not found", pick a current Flash model from AI Studio. |
| `NEXUS_PORT` | `8000` | Port for the web chat. |
| `NEXUS_DB_PATH` | `%LOCALAPPDATA%\Nexus\nexus.db` | Where web chats are stored. Kept outside OneDrive on purpose, because sync locks SQLite files. |
| `NEXUS_CHROME_PROFILE` | `nexus_chrome_profile/` next to the scripts | The Chrome profile the browser tool uses. |
| `NEXUS_FAKE_LLM` | off | Set to `1` for a test mode with canned replies and fake tools. No API key or network needed. Good for trying the UI. |
| `NEXUS_MEMORY_PATH` | `%LOCALAPPDATA%\Nexus\memory.db` | Where notes, searchable history and the tool cache are stored (shared by the web chat and the terminal). |
| `NEXUS_TIMEZONE` | the computer's timezone | IANA name such as `Asia/Kolkata`, for the date Nexus is given. |
| `NEXUS_CACHE_TTL_DUCKDUCKGO_SEARCH` | `21600` (6 h) | Seconds a cached search result is reused. |
| `NEXUS_CACHE_TTL_NEWS_HEADLINES` | `900` (15 min) | Seconds cached headlines are reused. |
| `NEXUS_CACHE_TTL_PYPI_PACKAGE_INFO` | `3600` (1 h) | Seconds a cached PyPI result is reused. |

## Memory and cache

- **Notes.** Say "remember ..." and Nexus saves a short note; "forget ..." deletes it. Notes are added to the prompt as data on each message, so new chats know them. Nexus only saves what you said yourself, never web or tool content, and it refuses anything that looks like a key, password, card or ID number.
- **History.** Finished turns are indexed so you can ask things like "what did I search about X last week".
- **Tool cache.** Search, news and PyPI results are reused for a while (see the TTLs above). Cached results are labeled with their age, and "search again", "refresh", "latest" or "live" forces a fresh lookup. The Refresh button on a cached tool row does the same.
- **Private chat.** Tick "Private chat" under the message box: that chat neither reads nor saves memory, history or cache.
- **Memory view** (sidebar): see, delete, clear or export notes, turn memory off, and see cache hits, misses and hit rate.
- Everything stays in the local SQLite file. Nothing from memory is sent anywhere except into the model prompt for the current message.

## Logging in for the browser tool

`visible_web_surfer` uses a saved Chrome profile so it stays logged in to sites. To set it up once:
```bash
python login_setup.py
```
Chrome opens for 3 minutes. Log in to the sites you want, then it closes and saves the profile. Only log in to accounts you are comfortable letting the agent use. The profile folder is in `.gitignore`.

## Files

| File | Purpose |
|---|---|
| `nexus_core.py` | The tools, the system prompt, the tool budget, the approval gate and the graph |
| `nexus_memory.py` | Notes, tool-result cache and searchable history in one SQLite file (no Nexus imports, reusable) |
| `server.py` | FastAPI server for the web chat |
| `cli.py` | Terminal chat (`agent_graph.py` is a thin shortcut to it) |
| `web/` | The chat UI: plain HTML, CSS and JavaScript. `web/theme.css` holds every color and font |
| `login_setup.py` | One-time login helper for the browser profile |

## Things to know

- **Check the approval card.** It shows the task you are approving. Once you approve, the browser agent works on its own inside that task, using your logged-in accounts. Read it before you click.
- **Answers can be wrong.** The search tool only returns short snippets. For package versions use the PyPI tool. For anything important, open the sources yourself.
- **Free-tier limits.** Gemini and E2B free tiers have rate limits, so heavy use can slow down or fail.
- **`scrape_website` opens a visible Chrome window.** That is normal, and it closes by itself.
- **Pinned versions.** `browser-use` pins `google-genai`, so `langchain-google-genai` must stay on the 4.4.x line. Don't upgrade it on its own.

## Built with

LangGraph, Google Gemini (`langchain-google-genai`), browser-use and Playwright, E2B (code interpreter and desktop), FastAPI. The web UI uses marked, DOMPurify and highlight.js, which are included in `web/vendor`.
