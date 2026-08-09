# Example Service Health Guide

A healthy service returns HTTP 200 from its health endpoint, has stable request latency,
and has no sustained increase in server errors. A single failed probe should be confirmed
from another location before escalation.

Never include credentials, customer identifiers, or private infrastructure addresses in
the knowledge directory.
