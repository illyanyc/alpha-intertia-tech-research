"""Tamper-evident audit log of agent conversations, its Slack mirror, and its nightly export.

This package runs as its own OS user from a root-owned install (``deploy/audit``), so it imports only
the standard library, ``cryptography``, ``httpx``, ``websockets`` and ``boto3``, never other ``research``
modules. It must also run on Python 3.12 (the droplet's system interpreter).
"""
