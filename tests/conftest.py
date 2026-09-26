"""Pytest configuration for the agent routing tests.

The agent modules instantiate ``ChatOpenAI`` at import time and import
``langchain_openai`` / ``faiss``. Those optional heavy dependencies (and an
OpenAI API key) are not needed to exercise the *pure* routing functions
(``supervisor`` / ``router`` / ``after_tools``), so we install lightweight
stand-ins in ``sys.modules`` before the modules under test are imported.
"""
import os
import sys
import types

# Make the project root importable so `import agent`, `import multi_agent`, etc.
# work regardless of the directory pytest is invoked from.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


def _install_stubs():
    # --- Stub langchain_openai (ChatOpenAI, OpenAIEmbeddings) ---
    if "langchain_openai" not in sys.modules:
        mod = types.ModuleType("langchain_openai")

        class _FakeRunnable:
            def bind_tools(self, tools):
                return self

            def invoke(self, messages):  # pragma: no cover - not used in routing tests
                raise RuntimeError(
                    "LLM invocation is stubbed; routing tests must not call the model"
                )

        class ChatOpenAI(_FakeRunnable):
            def __init__(self, *args, **kwargs):
                pass

        class OpenAIEmbeddings:
            def __init__(self, *args, **kwargs):
                pass

        mod.ChatOpenAI = ChatOpenAI
        mod.OpenAIEmbeddings = OpenAIEmbeddings
        sys.modules["langchain_openai"] = mod

    # --- Stub faiss (imported transitively by community FAISS on some setups) ---
    if "faiss" not in sys.modules:
        sys.modules["faiss"] = types.ModuleType("faiss")

    # --- Stub the community FAISS vectorstore so importing it never touches faiss ---
    # langchain_community.vectorstores.FAISS is only used inside get_vectorstore(),
    # which the routing tests never call, so a placeholder class is sufficient.
    vs_mod = types.ModuleType("langchain_community.vectorstores")

    class FAISS:  # noqa: N801 - mirror upstream name
        @classmethod
        def from_documents(cls, *args, **kwargs):  # pragma: no cover
            raise RuntimeError("FAISS is stubbed for routing tests")

    vs_mod.FAISS = FAISS
    # Ensure the parent package exists, then attach the submodule.
    try:
        import langchain_community  # noqa: F401  (real package is installed)
    except Exception:  # pragma: no cover - fall back to a stub package
        pkg = types.ModuleType("langchain_community")
        pkg.__path__ = []  # mark as package
        sys.modules["langchain_community"] = pkg
    sys.modules["langchain_community.vectorstores"] = vs_mod


_install_stubs()
