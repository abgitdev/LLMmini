# Security

## Supported version

| Version | Supported |
|---|---|
| 1.0.0 | Yes |

## Reporting a vulnerability

Please report a vulnerability privately, not in a public issue. On the
[abgitdev/LLMmini](https://github.com/abgitdev/LLMmini) repository, open the
**Security** tab and choose **Report a vulnerability**. The report stays private
until an advisory is published.

Include:

- the LLMmini version and build number, and the macOS version;
- what an attacker can do, and what they need first (for example a crafted
  model package, project folder, MCP server or update file);
- steps to reproduce, with a minimal example if you have one.

## Scope

LLMmini runs language models locally on the Mac, inside the app. Its only
network request of its own is the update check to GitHub; see
[Updates](docs/UPDATES.md). Commands the Agent runs with **Full access** and MCP
servers you connect run as your user; see [Known limits](docs/LIMITS.md).
