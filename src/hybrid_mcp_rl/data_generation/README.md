# Data generation

`models.py` defines versioned `TaskSpec`, state success conditions, required tools, forbidden behavior, and provider-neutral message/tool-call trajectories. `generator.py` creates deterministic tasks from state templates, trace evidence, and benchmark hard slices, builds oracle trajectories, audits split leakage and writes JSONL with a hash manifest. `verifier.py` replays trajectories in isolated reference environments and classifies task schema, tool schema, missing required tools, observation, state, success, forbidden-behavior, and termination failures. `tool_schema.py` is the canonical validation boundary for exposed task tools.

`provider.py` contains structured provider request/response/usage/error contracts, a scriptable Mock provider, bounded retry/backoff, thread-safe rate limiting, and non-secret OpenAI-compatible connection settings. `prompting.py` versions prompts without embedding credentials. `parsing.py` extracts and validates candidate bundles with a bounded repair path. `pipeline.py` separates verified accepted samples from classified rejections and atomically writes audit artifacts. `exporters.py` provides generic-messages and OpenAI-compatible chat/tool-call SFT adapters.

All core paths run without a key. `deepseek.py` adds the credential-dependent standard-library HTTP transport. DeepSeek returns only candidate tasks and tool-call plans; local reference execution constructs observations before verification. `.env.local` is ignored, must have mode `600`, and is loaded without logging secret values.

