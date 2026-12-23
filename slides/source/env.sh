# Override either directory with an environment variable if it is installed elsewhere.
RUNTIME_DIR="${RUNTIME_DIR:-$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies}"
SKILL_DIR="${SKILL_DIR:-$HOME/.codex/plugins/cache/openai-primary-runtime/presentations/26.1221.11919/skills/presentations}"
export SKILL_DIR RUNTIME_DIR
export RUNTIME_NODE="$RUNTIME_DIR/node/bin/node"
export RUNTIME_NODE_MODULES="$RUNTIME_DIR/node/node_modules"
export RUNTIME_PYTHON="$RUNTIME_DIR/python/bin/python3"
export RUNTIME_BIN_DIR="$RUNTIME_DIR/bin/override"
export PATH="$RUNTIME_BIN_DIR:$RUNTIME_DIR/node/bin:$RUNTIME_DIR/python/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1
