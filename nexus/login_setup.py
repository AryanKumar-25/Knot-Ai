import os
import asyncio
from dotenv import load_dotenv
from playwright.async_api import async_playwright

load_dotenv()

# Persistent browser profile shared with agent_graph.py (override with NEXUS_CHROME_PROFILE)
CHROME_PROFILE_DIR = os.getenv("NEXUS_CHROME_PROFILE") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "nexus_chrome_profile"
)

async def main():
    print("🌐 Opening persistent browser...")
    print("⏳ You have 3 minutes to manually log into Twitter, LinkedIn, etc.")
    
    # We use pure Playwright to bypass the browser-use wrapper
    async with async_playwright() as p:
        user_data_dir = CHROME_PROFILE_DIR
        
        # Launch the browser using your persistent folder
        context = await p.chromium.launch_persistent_context(
            user_data_dir=user_data_dir,
            headless=False # Keep it visible so you can type!
        )
        
        page = await context.new_page()
        await page.goto("https://x.com/login")
        
        # Do absolutely nothing for 180 seconds (3 minutes)
        await asyncio.sleep(180)
        
        print("✅ Time is up! Saving your profile and closing.")
        await context.close()

if __name__ == "__main__":
    asyncio.run(main())