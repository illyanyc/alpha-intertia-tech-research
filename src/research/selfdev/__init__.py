"""Self-development loop: a developer agent proposes code changes after each epoch, a bot opens a
PR, CI gates it, the scheduler merges and verifies, and the next epoch can roll it back.

Everything in this package is protected core: the developer can never edit it.
"""
