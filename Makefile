.DEFAULT_GOAL := help

PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
VENV ?= .venv
URL ?= $(if $(COMFY_URL),$(COMFY_URL),http://127.0.0.1:8888)
IMAGE ?= inputs/reference.png
AUDIO ?= inputs/elevenlabs_sample.mp3
AUDIO_START ?= 0
PROMPT_FILE ?= $(if $(filter a2v,$(MODE)),inputs/prompt_a2v.txt,$(if $(filter t2v,$(MODE)),inputs/prompt_t2v.txt,inputs/prompt_5s.txt))
PROMPT ?=
SECONDS ?= 5
FPS ?= 24
WIDTH ?= 288
HEIGHT ?= 512
SEED ?= 42
UNET ?= ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors
CLIP ?= gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors
OUTPUT_DIR ?=
TIMEOUT ?= 3600
EXACT ?= 1
PROMPT_ID ?=
MODE ?= i2v
VIDEO ?= outputs/linh_an_ta_xua_v2/linh_an_ta_xua_tiktok.mp4
UPSCALE_START ?= 2
UPSCALE_SECONDS ?= 1
DETAIL ?= 1
CHUNK_SECONDS ?= 1
UPSCALE_OVERLAP ?= 3

# Pass user values through the environment to preserve spaces and shell literals.
export PYTHON VENV URL IMAGE PROMPT_FILE PROMPT SECONDS FPS WIDTH HEIGHT SEED
export UNET CLIP OUTPUT_DIR TIMEOUT EXACT PROMPT_ID MODE
export AUDIO AUDIO_START
export VIDEO UPSCALE_START UPSCALE_SECONDS DETAIL
export CHUNK_SECONDS UPSCALE_OVERLAP

.PHONY: help install smoke i2v t2v a2v smoke-a2v sample-audio upscale check-upscale check dry-run test resume

help:
	@printf '%s\n' \
	  'make install   Tao virtualenv va cai dependencies' \
	  'make smoke     Tao video I2V thu 5 giay, INT8, dau ra 576x1024' \
	  'make i2v       Tao video tu anh va prompt' \
	  'make t2v       Tao video tu prompt, khong can anh' \
	  'make a2v       Tao video tu anh + audio ElevenLabs' \
	  'make smoke-a2v Tai sample neu chua co va test A2V 5 giay' \
	  'make sample-audio  Tai lai voice preview ElevenLabs' \
	  'make upscale   Test RelayVSR x4 tren 1 giay video Linh An moi nhat' \
	  'make check-upscale  Kiem tra node/model RelayVSR' \
	  'make edit-image  Sua anh bang Qwen Image 2.1 (REFERENCE=... tuy chon)' \
	  'make check-edit / dry-run-edit  Kiem tra hoac xuat graph Qwen' \
	  'make check     Kiem tra node/model, khong render' \
	  'make dry-run   Xuat workflow, khong lien he server' \
	  'make character-sheet / check-character / dry-run-character  Tao bo anh nhan vat' \
	  'make test      Chay unit tests' \
	  'make resume PROMPT_ID=...  Cho/tai tac vu da submit' \
	  '' \
	  'Mac dinh: localhost:8888, INT8, 5s, 24fps, stage 1 288x512, EXACT=1.' \
	  'Tuy chinh: IMAGE=... PROMPT_FILE=... PROMPT="..." SECONDS=... SEED=...' \
	  '           URL=... WIDTH=... HEIGHT=... OUTPUT_DIR=... EXACT=0' \
	  '           AUDIO=... AUDIO_START=... (A2V)' \
	  'BF16 goc: UNET= CLIP= WIDTH=576 HEIGHT=1024'

install:
	python3 -m venv "$$VENV"
	"$$VENV/bin/python" -m pip install -r requirements.txt

# Shell positional arguments keep prompts/paths as single arguments.
define run_client
	@set -- --url "$$URL" --mode "$$MODE" --image "$$IMAGE" \
	  --seconds "$$SECONDS" --fps "$$FPS" --width "$$WIDTH" --height "$$HEIGHT" \
	  --seed "$$SEED" --timeout "$$TIMEOUT"; \
	if [ "$$MODE" = a2v ]; then set -- "$$@" --audio "$$AUDIO" --audio-start "$$AUDIO_START"; fi; \
	if [ -n "$$PROMPT" ]; then set -- "$$@" --prompt "$$PROMPT"; \
	else set -- "$$@" --prompt-file "$$PROMPT_FILE"; fi; \
	if [ -n "$$UNET" ]; then set -- "$$@" --unet "$$UNET"; fi; \
	if [ -n "$$CLIP" ]; then set -- "$$@" --clip "$$CLIP"; fi; \
	if [ -n "$$OUTPUT_DIR" ]; then set -- "$$@" --output-dir "$$OUTPUT_DIR"; fi; \
	if [ "$$EXACT" = 1 ]; then set -- "$$@" --exact-duration; fi; \
	"$$PYTHON" comfy_client.py "$$@" $(1)
endef

smoke: SECONDS = 5
smoke: MODE = i2v
smoke:
	$(call run_client,)

i2v: MODE = i2v
i2v:
	$(call run_client,)

t2v: MODE = t2v
t2v: PROMPT_FILE = inputs/prompt_t2v.txt
t2v:
	$(call run_client,)

sample-audio:
	"$$PYTHON" scripts/fetch_elevenlabs_sample.py --output "$$AUDIO"

define run_upscale
	@set -- --url "$$URL" --video "$$VIDEO" --start "$$UPSCALE_START" \
	  --duration "$$UPSCALE_SECONDS" --detail "$$DETAIL" --seed "$$SEED" --timeout "$$TIMEOUT" \
	  --chunk-seconds "$$CHUNK_SECONDS" --overlap-frames "$$UPSCALE_OVERLAP"; \
	if [ -n "$$OUTPUT_DIR" ]; then set -- "$$@" --output-dir "$$OUTPUT_DIR"; fi; \
	"$$PYTHON" scripts/upscale_video.py "$$@" $(1)
endef

upscale:
	$(call run_upscale,)

check-upscale:
	$(call run_upscale,--check)

a2v: MODE = a2v
a2v: PROMPT_FILE = inputs/prompt_a2v.txt
a2v:
	$(call run_client,)

smoke-a2v: MODE = a2v
smoke-a2v: PROMPT_FILE = inputs/prompt_a2v.txt
smoke-a2v: SECONDS = 5
smoke-a2v:
	@if [ ! -f "$$AUDIO" ]; then "$$PYTHON" scripts/fetch_elevenlabs_sample.py --output "$$AUDIO"; fi
	$(call run_client,)

check:
	$(call run_client,--check)

dry-run:
	$(call run_client,--dry-run)

test:
	"$$PYTHON" -m unittest discover -s tests -v

resume:
	@if [ -z "$$PROMPT_ID" ]; then \
	  printf '%s\n' 'Can PROMPT_ID: make resume PROMPT_ID=... [OUTPUT_DIR=...]' >&2; exit 2; fi; \
	set -- --url "$$URL" --resume "$$PROMPT_ID" --seconds "$$SECONDS" --timeout "$$TIMEOUT"; \
	if [ -n "$$OUTPUT_DIR" ]; then set -- "$$@" --output-dir "$$OUTPUT_DIR"; fi; \
	if [ "$$EXACT" = 1 ]; then set -- "$$@" --exact-duration; fi; \
	"$$PYTHON" comfy_client.py "$$@"

QWEN_PROMPT ?= Change the shirt to a vivid red shirt. Preserve the person, face, pose, accessories, background and lighting.
REFERENCE ?=
QWEN_STEPS ?= 25
QWEN_RESOLUTION ?= 0
export QWEN_PROMPT REFERENCE QWEN_STEPS QWEN_RESOLUTION
.PHONY: edit-image check-edit dry-run-edit

define run_edit
	@set -- --url "$$URL" --image "$$IMAGE" --prompt "$$QWEN_PROMPT" \
	  --seed "$$SEED" --steps "$$QWEN_STEPS" --resolution "$$QWEN_RESOLUTION" --timeout "$$TIMEOUT"; \
	if [ -n "$$REFERENCE" ]; then set -- "$$@" --reference "$$REFERENCE"; fi; \
	if [ -n "$$OUTPUT_DIR" ]; then set -- "$$@" --output-dir "$$OUTPUT_DIR"; fi; \
	"$$PYTHON" scripts/edit_image.py "$$@" $(1)
endef

edit-image:
	$(call run_edit,)

check-edit:
	$(call run_edit,--check)

dry-run-edit:
	$(call run_edit,--dry-run)

# Character reference generation. Independent dimensions from video presets.
CHARACTER_NAME ?= Linh An
CHARACTER_PRESET ?= core
CHARACTER_VIEWS ?=
CHARACTER_WIDTH ?= 512
CHARACTER_HEIGHT ?= 768
CHARACTER_RESOLUTION ?= 512
CHARACTER_OUTPUT ?= outputs/linh_an_character
export CHARACTER_NAME CHARACTER_PRESET CHARACTER_VIEWS CHARACTER_WIDTH CHARACTER_HEIGHT CHARACTER_RESOLUTION CHARACTER_OUTPUT
.PHONY: character-sheet check-character dry-run-character

define run_character
	@set -- --url "$$URL" --image "$$IMAGE" --name "$$CHARACTER_NAME" \
	  --preset "$$CHARACTER_PRESET" --width "$$CHARACTER_WIDTH" --height "$$CHARACTER_HEIGHT" \
	  --resolution "$$CHARACTER_RESOLUTION" --seed "$$SEED" --steps "$$QWEN_STEPS" \
	  --timeout "$$TIMEOUT" --output-dir "$$CHARACTER_OUTPUT"; \
	if [ -n "$$OUTPUT_DIR" ]; then set -- "$$@" --output-dir "$$OUTPUT_DIR"; fi; \
	if [ -n "$$CHARACTER_VIEWS" ]; then set -f; set -- "$$@" --views $$CHARACTER_VIEWS; fi; \
	"$$PYTHON" scripts/character_sheet.py "$$@" $(1)
endef

character-sheet:
	$(call run_character,)

check-character:
	$(call run_character,--check)

dry-run-character:
	$(call run_character,--dry-run)
