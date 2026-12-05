Project Nexus | Multilevel Autonomous Personal Agent

Project Nexus is a highly advanced, autonomous personal assistant engineered to execute complex digital workflows. Unlike standard chatbots that rely entirely on text APIs, Nexus is built with a multilevel routing architecture that allows it to physically interact with graphical user interfaces (GUIs), conduct deep-dive web research, and execute secure cloud code.

It bridges the gap between digital reasoning and physical execution.

Core Architecture & Multilevel Routing
Nexus operates on a directed graph architecture utilizing LangGraph. A single Gemini model (GEMINI_MODEL, default gemini-3.5-flash) powers the whole system:

The Manager/Router Node: the model analyzes natural language requests, decides which tool to call, and loops until the task is done (at most 4 tool calls per question). Conversation memory is kept per chat by a LangGraph checkpointer.

The Tools Node: executes the chosen tool (search, PyPI lookup, scraping, paper download, E2B code sandbox, E2B cloud desktop, or local browser). For browser automation, the visible_web_surfer tool hands the task to browser-use (running the same Gemini model), which handles reading the page and clicking; there is no separate vision model node.

Approval gate: visible_web_surfer and cloud_computer_action never run without your explicit approval. The graph pauses (LangGraph interrupt) and asks you first: Approve / Cancel in the web UI, y/n in the terminal.

Code layout:
- nexus_core.py: tools, system prompt, tool budget and the graph (build_app)
- cli.py: terminal chat (python agent_graph.py still works and starts it)
- server.py: web chat server (FastAPI) serving the Knot-themed UI in web/
- web/theme.css: every color and font of the UI, as CSS variables

Key Capabilities

1. Physical Browser Automation & Social Delegation

Nexus does not just scrape APIs; it drives a physical Chromium browser. 
Bot Evasion & State Persistence: Utilizes persistent local Chrome profiles to maintain session cookies, bypassing standard headless-browser bot detectors.

Social Media Management:Can autonomously navigate to platforms like X (Twitter), LinkedIn, or GitHub, compose context-aware posts, and publish them on the user's behalf.

2. Deep Web Research & Document Extraction
Capable of breaking down complex research queries into multi-step execution plans. 
Autonomously navigates search engines to bypass SEO spam and find primary sources.
Identifies, downloads, and processes critical documentation (e.g., academic PDFs, technical whitepapers, and financial reports) directly to the local machine.

3. Secure Cloud Execution (E2B Sandbox)
For complex data analysis or mathematical reasoning, Nexus drops into a secure environment.
Integrates an E2B Cloud Sandbox, allowing the agent to autonomously write, execute, and debug Python scripts in a headless Linux environment.
Instantly verifies its own logic and mathematical outputs before returning the final result to the user.
Tech Stack
Agentic Framework: LangGraph
Browser Automation: browser-use / Playwright 
Execution Sandbox: E2B Code Interpreter / E2B Desktop
LLM Integrations: Google Gemini (langchain-google-genai)
Web UI: FastAPI + plain HTML/CSS/JS (marked, DOMPurify and highlight.js vendored in web/vendor)
Setup & Execution 
1. Clone the repository and install dependencies:
```bash
git clone https://github.com/shivamsingh6991/Project-Nexus.git
cd Project-Nexus
pip install -r requirements.txt
playwright install chromium
```

2. Environment Configuration:
Create a .env file in the root directory. Add the required API keys and configure the telemetry bypass to prevent dependency collisions:
GOOGLE_API_KEY="your_api_key_here"
GEMINI_MODEL="gemini-3.5-flash"
E2B_API_KEY="your_e2b_key_here"
ANONYMIZED_TELEMETRY=false

Optional settings:
NEXUS_CHROME_PROFILE="C:\path\to\nexus_chrome_profile"   (persistent browser profile used by login_setup.py and the agent; defaults to nexus_chrome_profile next to the scripts)
NEXUS_DB_PATH="C:\path\to\nexus.db"                       (web UI chats and memory; defaults to %LOCALAPPDATA%\Nexus\nexus.db, outside OneDrive because sync locks SQLite files)
NEXUS_PORT=8000                                           (web UI port)
NEXUS_FAKE_LLM=1                                          (test mode: canned streaming replies and fake tools, no API key or network needed)

3. Run the web chat:
```bash
python server.py
```
Then open http://127.0.0.1:8000 (the server only listens on 127.0.0.1).

Or run the terminal chat:
```bash
python cli.py
```

