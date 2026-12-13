"""Chat callback registration module.

The actual callback is defined in ``src/dashboard/callbacks/chat.py`` and is
registered via the ``@callback`` decorator at import time. This helper merely
exposes a callable that ``app.py`` can invoke so the import order matches the
other callback registration functions.
"""

from dash import Dash

# Import the callback to ensure the decorator runs
from .chat import handle_chat  # noqa: F401  (imported for side‑effects)


def register_chat_callbacks(app: Dash) -> None:
    """Register the chat callback with the given Dash app.

    The function does not need to attach anything because ``handle_chat`` is
    already decorated. It exists solely for symmetry with the other registration
    helpers.
    """
    # No explicit registration needed – the decorator in ``chat.py`` already
    # attached the callback to the global Dash context when the module was
    # imported. Keeping the function allows ``app.py`` to call it consistently.
    return None
