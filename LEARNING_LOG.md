# Learning Log

\## Day 1 - 01-12-2026



\- What I learned: how Git connects a folder to GitHub, why a virtual environment

&#x20; keeps packages separate, and why API keys go in a .env file that Git ignores.

\- What I built: a script that sends a question to Groq and prints the answer.

&#x20; Result: 1.14 seconds and 202 tokens.

\- What broke and how I fixed it: my .gitignore was saved in the wrong encoding,

&#x20; so Git might not have ignored .env. I rewrote it with Set-Content and checked

&#x20; it with git check-ignore. I also pasted my API key into a screenshot by

&#x20; mistake, so I deleted it and made a new one.

\- Tomorrow: add PDFs and build a basic RAG app.



\## Day 2 - 01-12-2026



\- What I learned: why config is a frozen dataclass (typos caught early, validation in one place, settings can't change mid-run). The RAG and judge models are different on purpose to reduce self-enhancement bias.

\- What I built: Module 1 with the agent (config.yaml, src/config.py, 5 passing tests). Changed chunk\_overlap from 100 to 50 myself and confirmed the tests still pass.

\- What broke and how I fixed it: Antigravity showed "model unavailable, retrying" so I waited. I also kept my PDFs out of GitHub with data/\*.pdf in .gitignore.

\- Tomorrow: Module 2, the Groq client with caching and retries.



\## Day 3 - 01-12-2026



\- What I learned: why the cache key includes model, messages, temperature, and max\_tokens; why retries use exponential backoff with jitter and respect the Retry-After header; why the SDK's own retries are turned off so one wrapper controls them.

\- What I built: Module 2 (llm\_client.py) with the agent: disk cache, 429 retries, 8 mocked tests. Then I added cache\_hits and cache\_misses counters myself, plus two test assertions.

\- What broke and how I fixed it: I put self.cache\_hits += 1 inside the parameter list of def chat(), which caused a SyntaxError on line 170. I read the error, found the line, and moved it above the cached return. Now 13 tests pass.

\- Tomorrow: Module 3, reading the PDFs and storing chunks in ChromaDB.

