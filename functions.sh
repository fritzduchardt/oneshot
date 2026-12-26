#!/bin/bash

OS_SCRIPT_DIR="$(dirname -- "${BASH_SOURCE[0]:-${0}}")"

activate_oneshot_env() {
  source "$OS_SCRIPT_DIR"/.venv/bin/activate
}

os() {
  activate_oneshot_env
  PYTHONPATH=$OS_SCRIPT_DIR python3 -m src.oneshot.cli "$@"
}

ai() {
  activate_oneshot_env
  PYTHONPATH=$OS_SCRIPT_DIR python3 -m src.oneshot.cli shoot "$@"
}

ais() {
  activate_oneshot_env
  PYTHONPATH=$OS_SCRIPT_DIR python3 -m src.oneshot.cli shoot -s "$@" | os md
}

aim() {
  activate_oneshot_env
  PYTHONPATH=$OS_SCRIPT_DIR python3 -m src.oneshot.cli shoot -o -s "$@"
}

ai_general_prompt() {
  activate_oneshot_env
  PYTHONPATH=$OS_SCRIPT_DIR python3 -m src.oneshot.cli shoot -p general "$@" | os md
}

ai_devops_question() {
  activate_oneshot_env
  PYTHONPATH=$OS_SCRIPT_DIR python3 -m src.oneshot.cli shoot -p devops_quick_question "$@" | os md
}

ai_code_bash() {
  activate_oneshot_env
  PYTHONPATH=$OS_SCRIPT_DIR python3 -m src.oneshot.cli shoot -p devops_code_bash -o -s "$@"
}

ai_code_js() {
  activate_oneshot_env
  PYTHONPATH=$OS_SCRIPT_DIR python3 -m src.oneshot.cli shoot -p devops_code_js -o -s "$@"
}

ai_code_python() {
  activate_oneshot_env
  PYTHONPATH=$OS_SCRIPT_DIR python3 -m src.oneshot.cli shoot -p devops_code_python -o -s "$@"
}

ai_code_helm() {
  activate_oneshot_env
  PYTHONPATH=$OS_SCRIPT_DIR python3 -m src.oneshot.cli shoot -p devops_code_helm -o -s "$@"
}

ai_code() {
  activate_oneshot_env
  PYTHONPATH=$OS_SCRIPT_DIR python3 -m src.oneshot.cli shoot -p devops_code -o -s "$@"
}

# git
ai_git() {
  activate_oneshot_env
  PYTHONPATH=$OS_SCRIPT_DIR python3 -m src.oneshot.cli shoot -p devops_gitcommit -s "$@"
}

collect() {
  activate_oneshot_env
  PYTHONPATH=$OS_SCRIPT_DIR python3 -m src.oneshot.cli collect "$@"
}

# pattern generator
generate() {
  activate_oneshot_env
  pattern_templates_dir="${OS_PATTERN_TEMPLATE_DIR:-"$HOME"/projects/github/oneshot/patterns}"
  PYTHONPATH=$OS_SCRIPT_DIR python3 -m src.oneshot.cli patterns generate \
      -o "$HOME"/.config/fabric/patterns \
      -t "$pattern_templates_dir" \
      "$@"
}

# configuration
model_claude() {
  export DEFAULT_MODEL=claude-fable-5-2
}

model_openai() {
  export DEFAULT_MODEL=gpt-6-astra
}

model_gemini() {
  export DEFAULT_MODEL=gemini-flash-lite-latest
}

model() {
  echo "$DEFAULT_MODEL"
}

model_gemini
