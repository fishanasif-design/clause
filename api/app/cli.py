import asyncio

from app.services.agent import ClauseAgent


async def main():
    clause_agent = await ClauseAgent.create()

    try:
        thread_id = None

        while True:
            question = input("You: ").strip()

            if not question:
                continue

            reply = await clause_agent.ask(question, thread_id)
            thread_id = reply.thread_id

            print(f"AI: {reply.answer}")
            print(f"--- searched: {reply.searches}")
            print(f"--- pages: {[s.page for s in reply.sources]}")

    except (KeyboardInterrupt, EOFError):
        print()

    finally:
        clause_agent.close()


if __name__ == "__main__":
    asyncio.run(main())
# cd api
# uv run python -m app.cli
