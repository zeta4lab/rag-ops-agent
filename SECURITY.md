# Security

This starter intentionally exposes read-only example tools. Do not connect a mutating
operations tool until you have added authentication, authorization, explicit human
approval, argument validation, rate limits, and an audit log.

Treat retrieved documents and tool output as untrusted input. Keep credentials in
environment variables, never in prompts, source files, or example knowledge documents.

Report vulnerabilities privately to the repository owner. Do not include secrets or
customer data in a report.
