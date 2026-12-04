"""opencode engine for the agent.

Drives the agentic loop through the opencode ``serve`` daemon behind the public OpencodeRunner /
OpencodeResult interface. The package holds the daemon lifecycle and pool, the HTTP session driver,
provider/model mapping, and the per-session permission ruleset; tools are opencode's built-ins gated
by that ruleset, plus any MCP servers declared in ``AGENT_MCP_SERVERS``, and structured output is
enforced by the request schema.
"""
