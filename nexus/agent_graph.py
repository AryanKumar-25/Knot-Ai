"""Kept for compatibility: `python agent_graph.py` starts the terminal chat.

The tools and graph now live in nexus_core.py, the terminal loop in cli.py,
and the web UI server in server.py.
"""
from cli import main

if __name__ == "__main__":
    main()
