"""The single definition of the CUDA code-block reply format.

Prompts state the format from here and the boundary validator enforces the
same constants. This module has no project imports so both sides can use it
without a cycle.
"""

CODE_BLOCK_MARKER = "```cuda"
CODE_BLOCK_TAGS = ("cuda", "cu")


def code_block_rule() -> str:
    """The one sentence every prompt uses to state the format."""
    return (
        "Respond with exactly one closed ```cuda (or ```cu) code block: the "
        "complete code inside, nothing outside it, no other fence markers, "
        "no second block."
    )
