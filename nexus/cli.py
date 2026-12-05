"""Project Nexus terminal chat. Run: python cli.py"""
import sys
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
import nexus_core as core


def main():
    # In-memory checkpointer so follow-up questions keep context during the session
    app = core.build_app(MemorySaver())
    config = {"configurable": {"thread_id": "nexus-session"}}

    print("\n" + "=" * 50)
    print("Project Nexus is online")
    print("Type 'exit' or 'quit' to shut down the system.")
    print("=" * 50 + "\n")

    while True:
        user_prompt = input("\n[You]:")

        if user_prompt.lower() in ['exit', 'quit', 'stop']:
            print("Project Nexus is shutting down...")
            sys.exit()

        if not user_prompt.strip():
            continue

        graph_input = core.new_turn_input(app, config, user_prompt)
        try:
            while True:
                final_state = app.invoke(graph_input, config)
                approval = core.pending_approval(app, config)
                if approval is None:
                    break
                # Approval gate: browser / cloud desktop tools never run without an explicit yes
                print("\n[APPROVAL NEEDED]")
                print(f"Tool: {approval['tool']}")
                print(f"Task: {approval['task']}")
                answer = input("Approve? (y/n): ").strip().lower()
                graph_input = Command(resume={"approved": answer in ("y", "yes")})

            final_message = core.content_text(final_state["messages"][-1].content)
            print(f"\n[Nexus]: {final_message}")

        except Exception as e:
            print(f"[ERROR]: Something went wrong in the execution of the code. Error: {str(e)}")
            # Show the provider's real reason (e.g. Google's 400 message body)
            print(f"[ERROR DETAILS]: {core.format_error(e)}")


if __name__ == "__main__":
    main()
