"""Agent harness: protocol, tools, context, sessions, evaluation and branching.

Layering inside the harness (imports only point downward):

    branching / model_client
    eval            -> session, tools
    context         -> tools
    session, tools  -> protocol
    protocol
"""
