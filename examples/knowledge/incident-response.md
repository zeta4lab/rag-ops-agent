# Example Incident Response Runbook

When an API reports elevated errors, first confirm the scope and timestamp. Check the
read-only health endpoint, recent deploy metadata, saturation signals, and dependency
status. Record observations before proposing a change.

If impact is ongoing, page the service owner and follow the approved rollback procedure.
This demo runbook does not authorize the agent to deploy, restart, or modify a service.
