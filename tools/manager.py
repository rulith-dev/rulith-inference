"""Native Jan IPC helper. Reads one JSON request on stdin; emits one JSON result.

No listening socket, shell command input, or arbitrary executable selection.
Model files are never modified: downloads (tools/downloader.py) only create new files in the folder the user chose.
Only the pinned strixllama runtime and the download worker can be managed.
"""
import ctypes
from ctypes import wintypes
import datetime as dt
import errno
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import sys
import time
import urllib.request
import uuid

# The embedded interpreter's isolated search path omits the application's tools.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from brain_runtime_host import HostError, OPS as RUNTIME_OPS, Runtime, home as brain_home

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'config' / 'jan'
# The one runtime: the pinned pwilkin llama.cpp branch built against the TheRock ROCm SDK in
# toolchain/rocm-venv. bootstrap/bootstrap.py produces it. Its folder was bin/hip-rocm101 up to 0.2.4, named
# after the ROCm 10.1 it was first built with; a tree that has only that folder still runs from it.
RUNTIME = next((p for p in (ROOT / 'bin' / d / 'llama-server.exe' for d in ('hip', 'hip-rocm101')) if p.is_file()),
               ROOT / 'bin' / 'hip' / 'llama-server.exe')
ROCM_BIN = ROOT / 'toolchain' / 'rocm-venv' / 'Lib' / 'site-packages' / '_rocm_sdk_devel' / 'bin'
# The author's launcher gates. LLAMA_MMB_HC16 must stay 0: with it on, Windows/TheRock/Clang
# floods the output with "/" (bisected in pwilkin/llama.cpp#24, reproduced here 2026-09-13).
HIP_GATES = dict(
    LLAMA_MMB=1, LLAMA_MMB_MIN_T=512, LLAMA_MMB_BF16W=1, LLAMA_MMB_GLU=1, LLAMA_MMB_TALL=2,
    LLAMA_MMB_CACHE=4, LLAMA_MMB_F32SPLIT=2, LLAMA_MMB_HC16=0, LLAMA_MMB_SHADOW=2, LLAMA_MMB_DOWN16=1,
    LLAMA_HC_CN_SHAPE=1, LLAMA_HC_GATEMIX=1, LLAMA_HC_MIX_FUSE=1, LLAMA_HC_BLK16=1,
    LLAMA_HC_RES16=1, LLAMA_HC_PACK_DI=1,
    LLAMA_NORM_GATED=1, LLAMA_NORM_ROWS=1, LLAMA_IDX_RELU_SUM=1, LLAMA_PLE_CONV=1, LLAMA_GDN_CONV=1,
    # The MTP draft context copies the target's batch sizes, so its compute buffers grow with the
    # target ubatch: at ctx 262144 / ubatch 8192 it asks for 3488 MiB and the load dies with
    # "cudaMalloc failed: out of memory". Capping the draft alone keeps both (patches/apply_spec_draft_ubatch.py).
    STRIX_SPEC_DRAFT_UBATCH=2048,
    # IndexShare for the MTP draft (patches/apply_mtp_index_share_031.py): once the draft's view of a
    # conversation passes 32K cells, a draft step attends to the sparse selection a catch-up kept -
    # refreshed every 32 positions - plus the cells since, instead of reading the whole cache. Per
    # speculative pass: -3.6% at 86K, -6.5% at 212K, same acceptance; below 32K nothing changes.
    LLAMA_MTP_INDEX_SHARE=1,
    # The MTP draft head's indexer cache (the draft context becomes a QSA memory). A ubatch of the
    # draft without outputs - a prompt, the catch-up after a verify - stores K, V and the indexer keys
    # and attends to nothing (its attention output reaches no output row), so the draft's prefill is no
    # longer quadratic; IndexShare above reads the selections. It cannot change what gets drafted
    # without IndexShare: the K/V stored are projections of the layer input, not of the attention
    # output. Does nothing unless the profile has MTP on.
    LLAMA_MTP_QSA=1)
# The sparse-attention gates, driven by the per-model QSA switch. LLAMA_QSA_BLOCK_SELECTION and
# LLAMA_QSA_DIRECT_INDICES together admit the block-selection path; LLAMA_QSA_SPARSE decides whether
# attention is restricted to the selected blocks or stays dense. QUERY_STRIP is a size, not a flag:
# 0 means "no strip", so it is left in place when the rest are off.
# This branch has no context threshold of its own - it engages once n_kv exceeds indexer_top_k, so
# the Jan "QSA 启用门槛" setting does not apply to the HIP runtime.
HIP_QSA_GATES = dict(
    LLAMA_QSA_SPARSE=1, LLAMA_QSA_BLOCK_SELECTION=1, LLAMA_QSA_COMPACT_METADATA=1,
    LLAMA_QSA_DENSE_SHORTCUT=1, LLAMA_QSA_DIRECT_INDICES=1, LLAMA_QSA_FA_V3=1, LLAMA_QSA_FUSE_EXPAND=1,
    LLAMA_QSA_NO_DENSE_MASK=1, LLAMA_QSA_PACK_KEYS=1, LLAMA_QSA_PACK_VALUES=1,
    LLAMA_QSA_SCORE_BOUNDS=1, LLAMA_QSA_WHOLE_ATTN=1,
    # decode-sized batches gather the selected cells instead of reading the whole cache: at 97K context
    # 49.3 vs 59.0 ms/token, and the context slope drops from 0.188 to 0.067 ms per 1000 tokens
    LLAMA_QSA_DECODE_GATHER=1,
    # Block-key cache. Safe with image input since patches/apply_qsa_kb_image_guard.py: the memory
    # reports whether it holds image cells and the graph stops wiring the cache in for that
    # conversation only, so a text-only chat keeps the cache (worth ~10% of decode).
    LLAMA_QSA_BLOCK_KEY_CACHE=1)
# The two qwen4exp trunks share an architecture; their shapes identify their respective draft families.
MODEL_FAMILY = 'Qwen3.8-Flash-Next'
QWEN4_FAMILY = 'Qwen4-35B-A3B'
# The second family (GitHub issue #24): Qwen3.6-35B-A3B, architecture qwen35moe. 40 blocks - a gated delta net in three
# of every four, full attention (2 K/V heads of 256) in every fourth - 256 experts of 512 with 8 used and a shared one,
# n_embd 2048: 22.85 GB at UD-Q4_K_XL, so it loads whole on a 64 GB machine. Unsloth's *-MTP-GGUF files append its MTP
# block (blk.40, nextn_predict_layers 1) and the server drafts from that (builtin_mtp); a file without it (LM Studio's,
# Unsloth's plain repository) drafts from a file of the block alone beside it, mtp-Qwen3.6-35B-A3B-*.gguf (the fork
# loads an MTP-only GGUF with its own embeddings and head). Known by its name, since a Qwen3.5 file of the same shape has
# another MTP block. It runs on the kernels its shapes meet; none are its own yet.
QWEN36_FAMILY = 'Qwen3.6-35B-A3B'
# the architectures whose drafts may come from a draft file of the MTP block alone, besides qwen4exp's
DRAFT_FILE_ARCHS = ('qwen35moe',)
# Unsloth's shared-Q4_K_M MTP head plus its own IQ4_XS copy of the LM head (tools/make_draft_head.py).
# The shared-* files borrow the target's Q6_K output.weight, 521 MB streamed on every draft step; the
# IQ4_XS copy is 338 MB. Every drafted token is verified by the target, so a coarser draft can only
# cost acceptance, and neither change did: Chinese 61% acceptance on the Q8_0 and the Q4_K_M base
# alike, English within its run-to-run spread (68-78% across configurations on one prompt).
# Q4_K_M over Q8_0 is worth 0.3-0.9 ms of a ~86 ms pass, i.e. under 1%; it is here for the 880 MB.
DEFAULT_DRAFT = ROOT / 'models' / 'mtp-Qwen3.8-Flash-Next-shared-Q4_K_M-head-iq4_xs.gguf'
# Vision projector shipped alongside the model (clip, projector_type qwen3vl, 904 MB F16). Without it
# llama-server has no multimodal capability at all and rejects any request carrying an image.
MMPROJ_NAME = 'mmproj-F16.gguf'
# Thinking depth -> the reasoning_effort given as --reasoning-effort, for every family but Qwen4-35B-A3B. 'off' is
# --reasoning off. Qwen3.8-Flash-Next's template raises on anything outside low/medium/xhigh, so the UI level never
# goes through as is. Qwen4-35B-A3B's template takes low/high/xhigh and refuses medium: thinking_efforts() has its map.
THINKING = {'off': None, 'low': 'low', 'medium': 'medium', 'high': 'xhigh'}
# Where the server listens (Configuration › Network, GitHub issue #6): settings.json's `network` - the port, whether
# other devices on the local network may use it, the API key it then asks for - over these defaults, and RULITH_PORT,
# RULITH_HOST and RULITH_API_KEY over both (network()). settings.json stays where it is when the app updates.
NETWORK_DEFAULTS = dict(port=8080, lan=False, api_key='')
PORT_RANGE = (1024, 65535)
LOOPBACK, ANY_ADDRESS = '127.0.0.1', '0.0.0.0'
# the disk tier of the server's prompt cache: the default ceiling for config/jan/prompt-cache, and
# what a profile that predates the setting gets. A long conversation of this model is several GiB
# (79K tokens = 5.6 GiB, most of it context checkpoints), so this holds about three of them.
PROMPT_CACHE_DISK_MIB = 16384
# the RAM tier above it (--cache-ram). llama-server's default is 8192 MiB, which on this machine is a
# quarter of the system memory the GPU carve leaves - the KV cache itself lives in the carve, and this
# was the ~8 GB that came back when the model was unloaded. 1 GiB keeps short conversations resident;
# anything larger goes to the disk tier alone (prompt_save falls back to it when the RAM tier declines)
PROMPT_CACHE_RAM_MIB = 1024
# for a model the disk tier keeps as a whole state (version 2), how far a conversation grows before it is written
# again; version 3 - this model - writes rows in runs of 4096 positions as they are computed, and takes this only
# as the switch that lets idle slots hand over the runs they filled while busy
PROMPT_CACHE_BLOCK_TOKENS = 4096
# context checkpoints: the recurrent state at a point of a conversation, 0.11 GB each on this model, kept in system
# RAM while the conversation is resident. The ones used most sit at the last answer's edges (0.3.2), taken where the
# state already stands, without an extra pass: where it started - a regenerate is sampled again there from the logits
# kept with it, and the next turn of a client that drops the reasoning or re-renders a tool call goes back there - and
# where the answer before it ended, for an edit of the last message. Older ones only serve a deeper rewind (an edited
# earlier message, an agent trimming old tool output), which without one is processed again from further back.
# llama-server keeps up to 32 at least 8192 tokens apart, 3.5 GB a slot. This keeps 8, at most 0.9 GB a slot, chosen by
# the runtime: the last user message's start, the only place a prompt is cut for one (0.4.8; turn starts were cut
# from 0.2.6), and where batches end anyway, spaced by at least CHECKPOINT_MIN_STEP and a quarter of the distance to
# the end, dropped by what their loss would cost when the list is full (the last user message's never)
CTX_CHECKPOINTS = 8
CHECKPOINT_MIN_STEP = 4096
# the largest KV pool a profile may ask for (kv_pool): four full-length conversations. What actually fits is the
# GPU carve and the commit limit's business; this only stops a typo from asking for terabytes
KV_POOL_MAX = 1048576
# the largest KV pool the MTP draft keeps its full 2048-token ubatch for (see draft_ubatch)
DRAFT_UBATCH_FULL_POOL = 524288
# profile fields an earlier version had: a page or a saved profile that still sends one is not refused for it.
# shared_vram forced GGML_HIP_ENABLE_UNIFIED_MEMORY, which nothing reads (see runtime_environment).
RETIRED_FIELDS = ('shared_vram',)
# written with every saved profile; profile() moves the old defaults of earlier versions (2: draft_min 0.3 -> 0)
PROFILE_VERSION = 2
# the K/V cache types the runtime's sparse attention takes (the profile's `kv`)
KV_TYPES = ('f16', 'q8_0')
# a loaded server is flagged (status()['commit_low']) when Windows has less commit than this left: four
# ~24K conversations took ~4 GB of it after the load, and two long ones keep up to ~3.5 GB of context
# checkpoints each in RAM
COMMIT_LOW_BYTES = 8 << 30
HIDDEN = 0x08000000 if os.name == 'nt' else 0
class LocalOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}), LocalOnly())


class ManagerError(ValueError):
    """An error the app can translate: `code` names it, `params` fill in the message. The text is
    English for the JSON callers; the pages render `errors.<code>` from their own locale."""
    def __init__(self, code, **params):
        self.code, self.params = code, params
        super().__init__(ERRORS.get(code, code.replace('_', ' ').capitalize() + '.').format(**params))


def fail(code, **params):
    raise ManagerError(code, **params)


ERRORS = {
    'nano_carve': 'Mistral 5 Nano requires at least 64 GiB of dedicated GPU memory. This PC has {carve} GiB.',
    'profile_too_large': 'Estimated {need} GiB exceeds the {room} GiB budget. Shorten context or disable drafting or images.',
    'glimmer_draft': 'Choose a compatible Muse Glimmer 1.5 DFlash file or turn off drafting.',
    'full_offload': 'Use full GPU placement, one slot and F16 cache with flash attention for this model.',
    'fit_unknown': 'Cannot verify dedicated memory or model size. Check the display driver and rescan the files.',
    'not_gguf': 'Select a GGUF model file',
    'outside_roots': 'The model must be inside a registered model directory',
    'not_first_shard': 'Select the first shard of a split model',
    'gguf_truncated': 'The GGUF header is incomplete',
    'gguf_string': 'A GGUF string length is out of range',
    'gguf_nesting': 'GGUF arrays are nested too deep',
    'gguf_array': 'A GGUF array is too long',
    'gguf_type': 'Unknown GGUF field type',
    'gguf_version': 'Unsupported GGUF format',
    'gguf_count': 'The GGUF metadata count is out of range',
    'model_incomplete': 'The model is damaged or a shard is missing',
    'model_unlisted': 'The model is not in the list; rescan the model directories',
    'unknown_field': 'Unknown configuration field',
    'out_of_range': '{field} must be between {low} and {high}',
    'not_boolean': '{field} must be on or off',
    'thinking_level': 'Thinking depth must be one of {levels}',
    'draft_min': 'The MTP threshold must be between 0 and 1',
    'ubatch_gt_batch': 'ubatch cannot be larger than batch',
    'context_exceeds': 'The context is longer than the model declares',
    'kv_pool_below_context': 'The KV pool must hold at least one conversation of the full context ({context} tokens), or be 0',
    'kv_type': 'The KV cache is f16 or q8_0',
    'flash_attention_value': 'Flash Attention must be on or off',
    'draft_path': 'The draft model path is invalid',
    'mmproj_mismatch': 'The projector {name} does not match this model family',
    'mmproj_path': 'The vision projector path is invalid',
    'mmproj_missing': 'No vision projector ({name}) beside the model: add it, pick a file, or turn image input off',
    'qsa_architecture': 'Sparse attention (QSA) requires a qwen4exp model',
    'qsa_needs_fa': 'Sparse attention (QSA) needs Flash Attention on',
    'mtp_architecture': 'MTP is enabled for qwen4exp models, models with their own MTP layer and Qwen3.6-35B-A3B with an MTP draft file only',
    'draft_missing': 'Add a matching MTP draft file to a model folder and rescan, or turn MTP off',
    'draft_mismatch': 'The draft {name} is not an MTP draft for this model',
    'head_mismatch': 'The draft head {head} does not belong to {base}',
    'identity_changed': 'The process identity has changed; refusing to unload it',
    'log_path': 'The log path is outside the project directory',
    'port_busy': 'Port {port} is in use by another service',
    'api_key_format': '{field} must be at most 256 printable ASCII characters, without spaces, commas or quotes',
    'host_address': 'RULITH_HOST must be an IPv4 address, such as 127.0.0.1 or 0.0.0.0',
    'host_unavailable': 'RULITH_HOST is {host}, which is not an address of this PC',
    'runtime_missing': 'The runtime is not there: {name}',
    'roots_count': 'Choose between 1 and 12 model directories',
    'root_missing': 'A model directory does not exist',
    'not_a_model': 'Drafts and vision projectors cannot be loaded as the chat model',
    'already_loaded': 'Unload the current model before loading another',
    'unknown_op': 'Unsupported operation',
    'request_too_large': 'The request is too large',
    'request_invalid': 'The request is malformed',
    'windows_only': 'This manager runs on Windows only',
    'stop_failed': 'The model process could not be stopped',
    'launch_failed': 'The model process did not start; see the log',
    'dl_running': 'A download is already running',
    'dl_unknown': 'No such download',
    'dl_model': 'That model is not in the download catalog',
    'dl_nothing': 'Every file is already in a model folder',
    'dl_space': 'Not enough free space on {drive}: {need} GB needed, {free} GB free',
    'dl_folder': 'The download folder must be on a local fixed drive',
    'dl_folder_lmstudio': "Downloads do not go into LM Studio's folder",
    'dl_groups': 'Choose the files to download',
    'dl_name_clash': 'Two of the chosen files are both called {name}',
    'dl_source': 'Unknown download source',
    'dl_repo_invalid': 'Not a Hugging Face or hf-mirror repository link',
    'dl_repo_unavailable': 'The repository {repo} cannot be read; gated and private repositories are not supported yet',
    'dl_repo_no_gguf': 'The repository {repo} has no GGUF files',
    'dl_source_unsupported': 'This source cannot list repositories yet',
    'dl_network': 'The source could not be reached: {reason}',
    'dl_http': 'The source answered HTTP {status}',
    'dl_host_refused': 'The download was sent to {host}, which is not an allowed source',
    'dl_failed': 'The download failed',
}
# why the last load ended, when its log said nothing more specific (status()['failure'])
FAILURES = {'oom': 'The GPU ran out of memory', 'error': 'The model process exited with an error'}
# The defaults are the measured configuration (docs/results.md), not a cautious one: context
# 262144, batch and ubatch 8192, flash attention on, and - per model, in profile() - sparse
# attention and MTP. On a carve this does not fit, the display driver places what is left in shared GPU
# memory by itself (measured at 64 GB: docs/results.md), slower but loaded.
DEFAULTS = dict(context=262144, gpu_layers=999, threads=16, batch=8192, ubatch=8192,
                # draft_max=3: swept again 2026-09-19 with the cheaper draft head, at 85K on real prose.
                # A fourth position costs 18.5 ms of an 86 ms pass (7.4 draft step + 11.2 target verify,
                # the latter being one more token's worth of expert bandwidth) and returned 0.56 tokens
                # per pass where it needed 0.64. 3 -> 27.9 ms/token, 4 -> 28.7, 5 -> 30.2.
                # draft_min=0: the drafter stopped at a position whose top token it gave less than draft_min (0.3 until
                # 2026-10-12). Cut short like that, the drafts' lengths varied from step to step and each new verify
                # length rebuilt the target's graph, while the cut positions were often accepted. Measured on eight real
                # tasks (tmp/mtpm/mixed.py, 256 tokens), tok/s: one conversation 49.5 -> 50.9 greedy, 47.5 -> 50.8 at
                # temperature 0.7 (with the sampled table below); four 81.5 -> 85.5, eight 85.6 -> 96.7 greedy (with the
                # server's own draft length for several conversations, STRIX_SPEC_ADAPT)
                mtp=True, draft=str(DEFAULT_DRAFT), draft_max=3, draft_min=0,
                # ngram_spec off: it was measured free on prose and +27% on a coding turn, but those
                # runs had MTP off. Alongside the MTP draft it is neutral at best and costs real
                # throughput at depth - an 84K chat measured 25.50 tok/s with MTP alone against
                # 21.75 with both, the draft acceptance falling from 51% to 41% as the two drafters
                # compete for the same verification budget. On an 85K prose continuation it never
                # produced a draft at all (identical 183/229 counts with it on and off).
                # vision: load the multimodal projector, so requests may carry images. Costs 904 MB of
                # GPU memory and nothing else in this configuration - the two things llama-server turns
                # off when a projector is loaded, context shift and cache_reuse, are both already off
                # here (ctx_shift defaults false and this hybrid memory cannot shift anyway; we never
                # pass --cache-reuse). Ordinary prompt-prefix caching and MTP speculation are unaffected:
                # verified end to end, an image answered correctly with mtp on. Empty mmproj = auto.
                vision=True, mmproj='',
                # image_min_tokens: the fewest tokens an image is encoded to (small images are scaled up to
                # it). The projector's own floor is 8; Qwen-VL models were trained with 1024 or more, and
                # llama.cpp warns at load that fewer costs accuracy on grounding and reading tasks
                # (ggml-org/llama.cpp#16842, issue #20). 0 = the projector's floor. Screenshots and photos
                # exceed 1024 tokens anyway; this only changes small images. The ceiling stays 4096.
                image_min_tokens=1024,
                # thinking: how hard the model reasons before answering, which this model's chat
                # template supports natively rather than us inventing it. 'off' sets
                # enable_thinking=false; the rest set reasoning_effort, which the template turns into
                # one injected system instruction. Its only legal values are low, medium and xhigh -
                # 'high' is an alias the template itself folds into xhigh, and 'medium' injects
                # nothing at all, i.e. the model's own default behaviour. Four levels is what this
                # model actually has; offering five would be two of them doing the same thing.
                # kv: the attention K/V cache type - f16, or q8_0 at half the memory (target K/V 6 -> 3.2 GiB at
                # 262144 tokens) and ~60% of the disk tier's bytes per token; the sparse-attention indexer keys and
                # the draft's cache stay f16 either way. The disk tier keeps only entries of the type in use.
                ngram_spec=False, kv='f16', flash_attention='on', thinking='off',
                qsa=False,
                # parallel: server slots, which are also the conversations that stay resident: talking to A, then B,
                # then A again finds A where it was, not processed again (with the disk tier off, every conversation
                # beyond the slots is). Each slot beyond the first costs ~0.43 GB of GPU memory (its recurrent state
                # rows; measured 75.8 / 76.2 / 77.1 / 78.7 GB at 1 / 2 / 4 / 8 slots, 2026-09-27) - the ~12 GB of
                # 0.1.x (a dense reserve for mixed-sequence batches) is long gone. They share one pool (-kvu), so one
                # conversation can still use the whole context while the others are idle, and a single conversation
                # decodes as it does on one slot. Several at once: 1/3/4 streams = 35.8/53.6/61.4 tok/s (0.2.4).
                # 8 since 0.2.7: agent tools run a session per sub-agent, and six agents on four slots pushed each
                # other out - every step processed again from the system prompt, 1.8x the tokens and the time to
                # first token 12 s instead of ~4 (tmp/ragged/agent_sim.py). A conversation in use also keeps up to
                # 8 snapshots of its recurrent state in RAM, ~0.9 GB (six agents: server working set 6.3 -> 9.8 GB).
                parallel=8,
                # kv_pool: the cells of the one KV pool that several slots share (-kvu), when it should hold more
                # than one conversation at full length: each conversation stays capped at `context`
                # (--kv-unified-per-slot) and the pool is one allocation of any size, rounded up to 256 cells.
                # 0 = the pool is the context. For this model every cell costs ~32.5 KiB of GPU memory -
                # 262144 cells: target K/V 6 GiB, indexer 0.75, block keys 0.75, the draft's 0.63 - and the
                # target's K/V is one allocation, which on this machine counts against Windows' commit limit.
                # Ignored with one slot, whose pool is its context.
                kv_pool=0,
                # trunk_decode_q6k: Q6_K in-memory copies of the Q8_0 trunk for decode-sized batches (HIP);
                # +2.6 GB VRAM (UD-IQ4_XS), prefill untouched, decode -9%. Off by default so smaller carves still load.
                trunk_decode_q6k=False,
                # prompt_cache_disk: the server's prompt cache gets a disk tier (config/jan/prompt-cache,
                # PROMPT_CACHE_DISK_MIB). A conversation's attention rows - ~29 KB per token for this model,
                # draft included - are written once, 4096 positions at a time, as they are computed; its
                # recurrent state, the part that changes, only when it leaves memory: another conversation
                # needs its cells, or the server is stopped (stop has it write first). When the conversation
                # returns it is read back instead of processed - 33K tokens in 0.4 s against ~35 s of
                # prefill - and that survives restarts. Off by default since 0.1.13: nothing is written to the
                # SSD unless asked for (0.1.12's tier also moved whole states through RAM, 5 GB at 173K
                # tokens, which took this machine to its commit limit when two long conversations swapped:
                # GitHub issue #1).
                prompt_cache_disk=False,
                # host_experts: the experts that do not fit the GPU carve go to system memory (ROCm_Host), placed by
                # the estimate and what loads really took; off leaves the overflow to the display driver. Measured
                # 10-10 at the 64 GB carve (768K pool, image input, MTP), quiet machine: placed 1357 t/s prefill, 38.5
                # greedy and 34.1 sampled tok/s; the driver 1220, 34.4 and 32.8, its GPU memory full and 4.7 GB less
                # system memory taken. With another program holding the CPU the placed run fell to 1095 / 31.7, the
                # driver's barely moved. Neither paused.
                host_experts=True,
                # prompt_cache_disk_mib: the ceiling for that directory. Oldest goes first once it is
                # reached, so the only cost of a larger number is disk; 200 GiB of a 1 TB drive keeps
                # every conversation this machine can hold.
                prompt_cache_disk_mib=PROMPT_CACHE_DISK_MIB)


def retry_busy(fn, wait=2.0):
    """fn(), again while it fails with PermissionError, for up to wait seconds: on Windows a file another handle has
    open cannot be replaced, and opening one while it is being replaced fails too (the download worker saving
    state.json as the Downloads page reads it, two threads here, a virus scanner or the search indexer). Both pass in
    milliseconds (GitHub issue #23; downloader.retry_busy is the worker's copy)."""
    end = time.monotonic() + wait
    while True:
        try:
            return fn()
        except PermissionError:
            if time.monotonic() >= end: raise
            time.sleep(0.02)


def read_json(path, default):
    try:
        return json.loads(retry_busy(lambda: path.read_text(encoding='utf-8')))
    except FileNotFoundError:
        return default


NEMO_PROFILE = read_json(Path(__file__).with_name('model_catalog.json'), {}).get('local_profiles', {}).get('nemochonk', {})
NEMO_FAMILY = NEMO_PROFILE.get('family', 'NemoChonk-Nano-95B-A7B-Preview')
GLIMMER_FAMILY = 'Muse-Glimmer-1.5-30B'
GLIMMER_BATCH = 2048
GLIMMER_EFFORTS = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512}
NATIVE_LAYERS = {'nemochonk': 99, 'muse-glimmer': 999}


def atomic_json(path, data):
    if path.name=='process.json':
        from brain_runtime_host import write_json
        retry_busy(lambda:write_json(path,data))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    try:
        retry_busy(lambda: os.replace(temp, path))
    finally:
        temp.unlink(missing_ok=True)


_LMSTUDIO = []


def lmstudio_models_dir():
    """LM Studio's download folder, if it is installed and the folder exists.

    This model is 93.7 GB and there is no reason to hold two copies of it. LM Studio lays models
    out as <root>/<publisher>/<repo>/<file>.gguf, which is exactly the shape catalog() walks, so
    adding its folder as a root makes everything already downloaded appear here — the same files,
    read-only, no import step and nothing copied.
    """
    if not _LMSTUDIO:
        found = None
        try:
            cfg = json.loads((Path.home() / '.lmstudio' / 'settings.json').read_text(encoding='utf-8'))
            folder = cfg.get('downloadsFolder')
            if folder and Path(folder).is_dir():
                found = str(Path(folder))
        except (OSError, ValueError):
            pass
        _LMSTUDIO.append(found)
    return _LMSTUDIO[0]


# Up to 0.6.1 the app was installed in %LOCALAPPDATA%\Strix Llama; 0.6.2's setup renames that folder to the
# product's name. A model folder inside it (its runtime\models is a default root) is the same folder under the
# new name.
LEGACY_INSTALL = 'Strix Llama'


def moved_root(root):
    p = Path(root)
    home = ROOT.parent
    if home.name.lower() == LEGACY_INSTALL.lower() or p.exists(): return root
    parts = p.parts
    for i, part in enumerate(parts[:-1]):
        if part.lower() == LEGACY_INSTALL.lower() and Path(*parts[:i]) == home.parent:
            return str(home.joinpath(*parts[i + 1:]))
    return root


def settings():
    roots = [str(ROOT / 'models')]
    lms = lmstudio_models_dir()
    if lms:
        roots.append(lms)
    cfg = read_json(DATA / 'settings.json', {'roots': roots, 'profiles': {}})
    cfg.setdefault('roots', roots)
    if isinstance(cfg.get('roots'), list):
        cfg['roots'] = list(dict.fromkeys(moved_root(r) for r in cfg['roots']))
    return cfg


def api_key_valid(key):
    # llama-server reads --api-key as a comma-separated list (a comma would make two weaker keys) and parses it as
    # CSV, so no commas or quotes; and nothing a command line or an Authorization header would have to escape
    return len(key) <= 256 and all('!' <= c <= '~' and c not in ',"' for c in key)


def check_network(raw):
    """A network setting to save or use: port 1024-65535, lan a switch, api_key empty or one api_key_valid() takes.
    A field it does not know is refused, as validate_profile() refuses one."""
    if not isinstance(raw, dict) or set(raw) - set(NETWORK_DEFAULTS): fail('unknown_field')
    net = {**NETWORK_DEFAULTS, **raw}
    if type(net['port']) is not int or not PORT_RANGE[0] <= net['port'] <= PORT_RANGE[1]:
        fail('out_of_range', field='port', low=PORT_RANGE[0], high=PORT_RANGE[1])
    if type(net['lan']) is not bool: fail('not_boolean', field='lan')
    if not isinstance(net['api_key'], str) or not api_key_valid(net['api_key']): fail('api_key_format', field='api_key')
    return net


def saved_network():
    """settings.json's `network` over the defaults. A file from before the setting has none; a field a later version
    added is dropped rather than refused, as profile() drops one."""
    raw = settings().get('network')
    return check_network({k: v for k, v in raw.items() if k in NETWORK_DEFAULTS} if isinstance(raw, dict) else {})


def network():
    """The network setting in effect: saved_network(), with RULITH_PORT, RULITH_HOST (the address to bind, e.g.
    0.0.0.0) and RULITH_API_KEY over it. host is where the server binds - 0.0.0.0 with lan on, else 127.0.0.1 - and
    forced names the variable behind each field one sets, which the page then shows instead of offering it."""
    net, forced = saved_network(), {}
    port = os.environ.get('RULITH_PORT', '').strip()
    if port:
        if not re.fullmatch(r'\d{1,5}', port) or not PORT_RANGE[0] <= int(port) <= PORT_RANGE[1]:
            fail('out_of_range', field='RULITH_PORT', low=PORT_RANGE[0], high=PORT_RANGE[1])
        net['port'], forced['port'] = int(port), 'RULITH_PORT'
    host = ANY_ADDRESS if net['lan'] else LOOPBACK
    named = os.environ.get('RULITH_HOST', '').strip()
    if named:
        try: address = ipaddress.IPv4Address(named)
        except ValueError: fail('host_address')
        host, net['lan'], forced['lan'] = str(address), not address.is_loopback, 'RULITH_HOST'
    key = os.environ.get('RULITH_API_KEY', '').strip()
    if key:
        if not api_key_valid(key): fail('api_key_format', field='RULITH_API_KEY')
        net['api_key'], forced['api_key'] = key, 'RULITH_API_KEY'
    return {**net, 'host': host, 'forced': forced}


def identifier(path):
    return hashlib.sha256(str(Path(path).resolve()).casefold().encode()).hexdigest()[:20]


def checked_file(value, roots=None):
    path = Path(value).resolve(strict=True)
    if not path.is_file() or path.suffix.lower() != '.gguf':
        fail('not_gguf')
    if not any(path.is_relative_to(Path(root).resolve()) for root in (settings()['roots'] if roots is None else roots)):
        fail('outside_roots')
    if re.search(r'-(?!00001)\d{5}-of-\d{5}\.gguf$', path.name):
        fail('not_first_shard')
    return path


# the projector's type in its file name, by preference when a folder holds several (LM Studio's mmproj-<model>-<type>.gguf)
MMPROJ_TYPES = ('-F16', '-BF16', '-F32', '-Q8_0')


def projector_family(path):
    # Earlier projectors often have a generic filename, e.g. mmproj-F16.gguf.
    try:
        meta = metadata(path)
        if meta.get('clip.vision.projector_type') == 'muse-glimmer-1.5': return GLIMMER_FAMILY
        name = meta.get('general.name', '')
    except (OSError, ValueError, struct.error): name = ''
    names = (re.sub(r'\s+', '-', name).lower(), path.stem.lower())
    if NEMO_FAMILY.lower() in names[0]: return NEMO_FAMILY
    return next((family for n in names for family in (QWEN4_FAMILY, MODEL_FAMILY, QWEN36_FAMILY)
                 if family.lower() in n), None)


def projector_matches(model, path):
    family, proj = family_of(model), projector_family(path)
    if family == GLIMMER_FAMILY or proj == GLIMMER_FAMILY:
        if family != proj: return False
        try:
            projector = metadata(path)
            return (projector.get('general.architecture') == 'clip'
                    and projector.get('clip.vision.projection_dim') == 6656
                    and metadata(Path(model['path'])).get('muse-glimmer.embedding_length') == 6656)
        except (OSError, ValueError, struct.error): return False
    if family == NEMO_FAMILY or proj == NEMO_FAMILY:
        if family != proj or NEMO_PROFILE.get('enabled') is not True: return False
        try:
            projector = metadata(path)
            width = metadata(Path(model['path'])).get('nemochonk.embedding_length')
            return (projector.get('general.architecture') == 'clip' and bool(width)
                    and projector.get('clip.vision.projection_dim') == width
                    and projector.get('clip.projector_type') == 'pixtral' and projector.get('general.file_type') == 32)
        except (OSError, ValueError, struct.error): return False
    if family == QWEN4_FAMILY or proj == QWEN4_FAMILY:
        if family != proj: return False
        try:
            projector = metadata(path)
            width = metadata(Path(model['path'])).get('qwen4exp.embedding_length')
            return (projector.get('general.architecture') == 'clip'
                    and projector.get('clip.vision.projection_dim') == width
                    and projector.get('clip.projector_type') == 'qwen3vl_merger')
        except (OSError, ValueError, struct.error): return False
    return not family or not proj or family == proj


def mmproj_path(cfg, model):
    """The selected projector, or a compatible local file before a family-labelled file in another root."""
    if cfg.get('mmproj'): return Path(cfg['mmproj'])
    folder = Path(model['path']).parent
    family = family_of(model)
    if family in (GLIMMER_FAMILY, NEMO_FAMILY):
        candidates = [Path(entry['path']) for entry in catalog()['models'] if entry['role'] == 'projection'
                      and not entry.get('missing') and projector_matches(model, Path(entry['path']))]
        return min(candidates, key=lambda path: (path.parent != folder, str(path)), default=None)
    try:
        found = [p for p in folder.glob('*.gguf') if p.name.lower().startswith('mmproj') and p.is_file() and projector_matches(model, p)]
    except OSError:
        found = []
    rank = lambda p: (next((i for i, t in enumerate(MMPROJ_TYPES) if p.stem.upper().endswith(t)), len(MMPROJ_TYPES)), p.name.lower())
    if found: return min(found, key=lambda p: (p.name.lower() != MMPROJ_NAME.lower(), rank(p)))
    if family in (MODEL_FAMILY, QWEN4_FAMILY):
        # A shared model root can hold both families. Away from the target's own
        # directory only an explicitly identified projector is a candidate.
        candidates = [Path(m['path']) for m in catalog()['models'] if m['role'] == 'projection']
        found = [p for p in candidates if p.is_file() and projector_family(p) == family and projector_matches(model, p)]
        if found: return min(found, key=lambda p: (rank(p), str(p)))
    return None


_METADATA = {}


def metadata(path):
    """GGUF metadata only (read_metadata), kept for the rest of this process - one request, the manager being started per
    request - by the file's size and modification time: a request reads a model's header from several places (its
    profile, MTP block, estimate), 0.15 s each for Qwen3.6-35B-A3B's 248K-token vocabulary."""
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _METADATA: _METADATA[key] = read_metadata(path)
    return dict(_METADATA[key])


def read_metadata(path):
    """Read GGUF metadata only, seeking past large tokenizer arrays."""
    with path.open('rb') as f:
        def exact(n):
            b = f.read(n)
            if len(b) != n:
                fail('gguf_truncated')
            return b
        def u32(): return struct.unpack('<I', exact(4))[0]
        def u64(): return struct.unpack('<Q', exact(8))[0]
        def string(keep=True):
            n = u64()
            if n > 16 * 1024 * 1024:
                fail('gguf_string')
            if keep:
                return exact(n).decode('utf-8', 'replace')
            f.seek(n, 1)
        fmt = {0:'B', 1:'b', 2:'H', 3:'h', 4:'I', 5:'i', 6:'f', 7:'?', 10:'Q', 11:'q', 12:'d'}
        def value(kind, keep=True, depth=0):
            if depth > 3: fail('gguf_nesting')
            if kind in fmt:
                code = '<' + fmt[kind]
                return struct.unpack(code, exact(struct.calcsize(code)))[0]
            if kind == 8: return string(keep)
            if kind == 9:
                item, n = u32(), u64()
                if n > 10_000_000: fail('gguf_array')
                if item in fmt:
                    size = struct.calcsize('<' + fmt[item])
                    # per-layer values are kept (hybrid models give their recurrent layers no K/V heads)
                    if keep and n <= 65536:
                        return list(struct.unpack('<%d%s' % (n, fmt[item]), exact(n * size)))
                    f.seek(n * size, 1)
                else:
                    for _ in range(n): value(item, False, depth+1)
                return None
            fail('gguf_type')
        if exact(4) != b'GGUF' or u32() not in (2, 3):
            fail('gguf_version')
        tensors, count = u64(), u64()
        if count > 100000: fail('gguf_count')
        meta = {}
        for _ in range(count):
            key = string()
            # quantize.exl3.*: an EXL3 file's bits per weight for the catalog (tools/exl3/convert_exl3.py)
            keep = key in ('tokenizer.ggml.pre', 'dflash.block_size', 'dflash.target_layers',
                           'muse-glimmer.attention.sliding_window_pattern') or key.startswith(('general.', 'split.', 'quantize.exl3.')) or key.endswith(('.context_length', '.block_count',
                # what gpu_need_bytes sizes the KV pool from
                '.attention.head_count_kv', '.attention.key_length', '.attention.value_length', '.full_attention_interval',
                '.attention.indexer.key_length', '.attention.indexer.head_count', '.attention.indexer.top_k',
                '.attention.recurrent_layers', '.attention.compress_ratios', '.hyper_connection.count',
                '.ple.layers', '.ple.ngram_size', '.ple.conv_kernel', '.ssm.time_step_rank',
                '.vision.spatial_merge_size', '.vision.image_size', '.vision.patch_size', '.vision.projection_dim', '.projector_type',
                # and for other architectures (gpu_need_generic): their states, experts and appended MTP blocks
                '.embedding_length', '.attention.head_count', '.feed_forward_length', '.attention.sliding_window',
                '.ssm.conv_kernel', '.ssm.inner_size', '.ssm.state_size', '.ssm.group_count',
                '.expert_used_count', '.expert_feed_forward_length', '.nextn_predict_layers'))
            val = value(u32(), keep)
            if keep and val is not None: meta[key] = val
        return meta


def gguf_layout(path):
    """The byte layout of a GGUF v3 file: the key-value + tensor-info span, the alignment, the
    tensors as (name, dims, type, offset) and where the data section starts. Enough to splice two
    files together without decoding a tensor, which is all merge_draft_head needs."""
    path = Path(path)
    with path.open('rb') as f:
        def exact(n):
            b = f.read(n)
            if len(b) != n: fail('gguf_truncated')
            return b
        def u32(): return struct.unpack('<I', exact(4))[0]
        def u64(): return struct.unpack('<Q', exact(8))[0]
        fmt = {0:'B', 1:'b', 2:'H', 3:'h', 4:'I', 5:'i', 6:'f', 7:'?', 10:'Q', 11:'q', 12:'d'}
        def value(kind, depth=0):
            if depth > 3: fail('gguf_nesting')
            if kind in fmt:
                code = '<' + fmt[kind]
                return struct.unpack(code, exact(struct.calcsize(code)))[0]
            if kind == 8:
                n = u64()
                if n > 16 * 1024 * 1024: fail('gguf_string')
                return exact(n).decode('utf-8', 'replace')
            if kind == 9:
                item, n = u32(), u64()
                if n > 10_000_000: fail('gguf_array')
                if item in fmt: f.seek(n * struct.calcsize('<' + fmt[item]), 1)
                else:
                    for _ in range(n): value(item, depth + 1)
                return None
            fail('gguf_type')
        if exact(4) != b'GGUF' or u32() != 3: fail('gguf_version')
        n_tensors, n_kv = u64(), u64()
        if n_kv > 100000 or n_tensors > 100000: fail('gguf_count')
        kv_start, alignment = f.tell(), 32
        for _ in range(n_kv):
            key = value(8); val = value(u32())
            if key == 'general.alignment' and isinstance(val, int): alignment = val
        infos_start, tensors = f.tell(), []
        for _ in range(n_tensors):
            name = value(8); ndim = u32()
            if ndim > 8: fail('gguf_count')
            dims = [u64() for _ in range(ndim)]
            tensors.append((name, dims, u32(), u64()))
        infos_end = f.tell()
    return dict(n_kv=n_kv, span=(kv_start, infos_end), alignment=alignment, tensors=tensors,
                data_start=(infos_end + alignment - 1) // alignment * alignment, size=path.stat().st_size)


def merge_draft_head(base, head, out):
    """Write `out` = the draft `base` (Unsloth's mtp-*-shared-*.gguf) with the tensors of `head`
    appended - the file tools/make_draft_head.py produces, made here from a downloaded head instead of
    a 50 GB target shard and a toolchain. A head is either the draft's own quantised LM head
    (output.weight, *-head-iq4_xs) or, since 0.4.6, the low-rank pre-score that lets the draft use the
    target's head for a few candidates only (blk.N.nextn.lr_proj / lr_scores, *-head-lr512). The
    base's key-value and tensor-info bytes are copied verbatim, and so is the head's data section:
    offsets are relative to the data section, whose alignment is kept, so nothing is re-encoded."""
    base, head, out = Path(base), Path(head), Path(out)
    b, h = gguf_layout(base), gguf_layout(head)
    names = [t[0] for t in h['tensors']]
    if (not names or any(t[0] in names for t in b['tensors']) or h['alignment'] != b['alignment']
            or (names != ['output.weight'] and any(not n.startswith('blk.') or '.nextn.lr_' not in n for n in names))
            or metadata(head).get('general.architecture') != metadata(base).get('general.architecture')):
        fail('head_mismatch', head=head.name, base=base.name)
    # a file with no tensors ends before its (aligned) data section would start, hence the clamp
    align, base_bytes = b['alignment'], max(0, b['size'] - b['data_start'])
    offset = (base_bytes + align - 1) // align * align
    info = b''.join(struct.pack('<Q', len(name.encode())) + name.encode() + struct.pack('<I', len(dims))
                    + b''.join(struct.pack('<Q', d) for d in dims) + struct.pack('<IQ', ttype, offset + off)
                    for name, dims, ttype, off in h['tensors'])
    part = out.with_suffix('.part')
    with base.open('rb') as src, head.open('rb') as hd, part.open('wb') as dst:
        dst.write(b'GGUF' + struct.pack('<IQQ', 3, len(b['tensors']) + len(names), b['n_kv']))
        src.seek(b['span'][0]); dst.write(src.read(b['span'][1] - b['span'][0]))
        dst.write(info); dst.write(b'\0' * (-dst.tell() % align))
        src.seek(b['data_start'])
        for chunk in iter(lambda: src.read(16 << 20), b''): dst.write(chunk)
        dst.write(b'\0' * (offset - base_bytes))
        hd.seek(h['data_start'])
        for chunk in iter(lambda: hd.read(16 << 20), b''): dst.write(chunk)
    part.replace(out)
    return out


def draft_head_name(name):
    """mtp-<family>-head-<type>.gguf: a downloadable head, not a draft the loader could run."""
    low = name.lower()
    return low.startswith('mtp-') and '-head-' in low and '-shared-' not in low


def merge_heads(found):
    """For every downloaded head in the catalog whose family has Unsloth's shared draft in the same
    directory, make the merged draft once (<shared>-head-<type>.gguf) if it is not there yet.
    Returns (paths written, {head path: error})."""
    merged, errors = [], {}
    for head in found:
        if head.get('role') != 'head' or head.get('error'): continue
        low = head['filename'].lower()
        family, kind = head['filename'][4:low.index('-head-')], head['filename'][low.index('-head-') + 6:-5]
        folder = Path(head['path']).parent
        bases = [m for m in found if m.get('role') == 'draft' and not m.get('error') and Path(m['path']).parent == folder
                 and m['filename'].lower().startswith(f'mtp-{family}-shared-'.lower()) and '-head-' not in m['filename'].lower()]
        bases.sort(key=lambda m: ('Q4_K_M' not in m['filename'], m['filename']))
        if not bases: continue
        out = Path(bases[0]['path']).with_name(Path(bases[0]['path']).stem + f'-head-{kind}.gguf')
        if out.exists(): continue
        try: merged.append(str(merge_draft_head(bases[0]['path'], head['path'], out)))
        except (OSError, ValueError, struct.error) as exc: errors[head['path']] = str(exc)
    return merged, errors


def quant_label(name, meta):
    """the quantization the file name gives (UD-IQ4_XS -> IQ4_XS, Q8_0, ...), else an EXL3 file's bits per weight (no
    file_type exists for it), else general.file_type"""
    if meta.get('general.architecture') == 'nemochonk' and meta.get('general.file_type') == 7: return 'MXFP4-Q8_0'
    if meta.get('general.architecture') == 'muse-glimmer' and meta.get('general.file_type') == 14: return 'INT4-Q4_K'
    m = re.search(r'(?:UD-)?((?:IQ|Q|MXFP|BF|F)[A-Z0-9_]+)(?:-\d{5}-of|\.gguf)', name, re.I)
    if m: return m[1]
    if isinstance(meta.get('quantize.exl3.bits'), float): return 'EXL3 %.2f bpw' % meta['quantize.exl3.bits']
    return str(meta.get('general.file_type', ''))


def catalog(refresh=False, _after_merge=False, roots=None):
    cached = read_json(DATA / 'catalog.json', None)
    if roots is None: roots = settings()['roots']
    nemo_enabled = NEMO_PROFILE.get('enabled') is True
    if (cached and cached.get('version') == 4 and cached.get('nemochonk') is nemo_enabled
            and not refresh and cached.get('roots') == roots): return cached
    found = []
    seen = set()
    for root in roots:
        for parent, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = [d for d in dirs if not d.startswith('.') and not Path(parent, d).is_symlink()]
            for name in sorted(files):
                if not name.lower().endswith('.gguf') or re.search(r'-(?!00001)\d{5}-of-\d{5}\.gguf$', name): continue
                path = Path(parent, name).resolve()
                key = identifier(path)
                if key in seen: continue
                seen.add(key)
                try:
                    path = checked_file(path, roots)
                    meta = metadata(path)
                    arch = meta.get('general.architecture')
                    nemo, glimmer = arch == 'nemochonk', arch == 'muse-glimmer'
                    if nemo and (meta.get('nemochonk.embedding_length') != 3072 or meta.get('nemochonk.block_count') not in (40, 41)):
                        fail('model_unlisted')
                    if glimmer and (meta.get('tokenizer.ggml.pre') != 'inkling2' or meta.get('muse-glimmer.block_count') != 52
                                    or meta.get('muse-glimmer.embedding_length') != 6656): fail('model_unlisted')
                    if not nemo_enabled and (nemo or (meta.get('general.architecture') == 'clip'
                                                      and projector_family(path) == NEMO_FAMILY)): continue
                    split = re.search(r'-(\d{5})-of-(\d{5})\.gguf$', name)
                    shards = [path]
                    if split:
                        shards = [path.with_name(name[:split.start()] + f'-{i:05}-of-{int(split[2]):05}.gguf') for i in range(1, int(split[2])+1)]
                    missing = [p.name for p in shards if not p.exists()]
                    role = ('model' if nemo or glimmer else 'draft' if arch == 'dflash'
                            else 'projection' if name.lower().startswith('mmproj') or arch == 'clip'
                            else 'head' if draft_head_name(name) else 'draft' if name.lower().startswith('mtp-') else 'model')
                    label = NEMO_PROFILE['name'] if nemo else 'Muse Glimmer 1.5 30B' if glimmer else meta.get('general.name', path.stem)
                    found.append(dict(id=key, path=str(path), name=label,
                                      filename=name, architecture=meta.get('general.architecture', 'unknown'),
                                      size=sum(p.stat().st_size for p in shards if p.exists()), shards=len(shards),
                                      missing=missing, role=role, context=next((v for k,v in meta.items() if k.endswith('.context_length')), None),
                                      quant=quant_label(name, meta), family=NEMO_FAMILY if nemo else GLIMMER_FAMILY if glimmer else qwen4exp_family(meta)))
                except (OSError, ValueError, struct.error) as exc:
                    found.append(dict(id=key, path=str(path), filename=name, name=path.stem, error=str(exc), role='invalid', size=0))
    # a rescan is also when a downloaded draft head gets merged with its shared draft; the merged
    # file is then scanned like any other, once
    merged, errors = merge_heads(found) if refresh and not _after_merge else ([], {})
    if merged:
        result = catalog(True, _after_merge=True, roots=roots)
    else:
        result = {'version': 4, 'nemochonk': nemo_enabled, 'models': sorted(found, key=lambda x: (x['role'], x['filename'])),
                  'roots': roots, 'scanned_at': dt.datetime.now().astimezone().isoformat()}
    if refresh and not _after_merge:
        result.update(merged=merged, merge_errors=errors)
    atomic_json(DATA / 'catalog.json', result)
    return result


def model_by_id(model_id):
    for m in catalog()['models']:
        if m['id'] == model_id:
            if m.get('error') or m.get('missing'): fail('model_incomplete')
            checked_file(m['path'])
            return m
    fail('model_unlisted')


def is_exl3(model):
    """an EXL3 file (quant_label from quantize.exl3.bits)"""
    return bool(model) and str(model.get('quant', '')).startswith('EXL3')


def qwen4exp_family(meta):
    arch = 'qwen4exp'
    if meta.get('general.architecture') != arch: return None
    layers = meta.get(f'{arch}.block_count')
    nextn = meta.get(f'{arch}.nextn_predict_layers', 0)
    if not isinstance(layers, int) or not isinstance(nextn, int) or not 0 <= nextn < layers: return None
    trunk = layers - nextn
    shape = (trunk, meta.get(f'{arch}.embedding_length'), meta.get(f'{arch}.attention.head_count'),
             meta.get(f'{arch}.attention.head_count_kv'))
    if shape == (40, 2048, 16, 2): return QWEN4_FAMILY
    if shape == (48, 2560, 24, 2): return MODEL_FAMILY
    return None


def family_of(model):
    arch = model.get('architecture')
    if arch == 'muse-glimmer': return GLIMMER_FAMILY
    if arch == 'nemochonk': return NEMO_FAMILY
    if arch == 'qwen4exp':
        if 'family' in model: return model['family']
        try: return qwen4exp_family(metadata(Path(model['path'])))
        except (OSError, ValueError, struct.error): return None
    if arch in DRAFT_FILE_ARCHS:
        names = (Path(model['path']).name, re.sub(r'\s+', '-', str(model.get('name') or '')))
        if any(QWEN36_FAMILY.lower() in n.lower() for n in names): return QWEN36_FAMILY
    return None


def draft_of_family(model, path):
    """whether a draft file is named for this model's family (mtp-<family>-*.gguf)"""
    family = family_of(model)
    return bool(family) and Path(path).name.lower().startswith(f'mtp-{family}-'.lower())


def draft_candidates(model):
    """The same choices for automatic pairing and the settings page."""
    family = family_of(model) if model else MODEL_FAMILY
    arch = model['architecture'] if model else 'qwen4exp'
    if family == GLIMMER_FAMILY:
        return [entry['path'] for entry in catalog()['models'] if entry['role'] == 'draft'
                and entry.get('architecture') == 'dflash' and not entry.get('missing') and draft_matches(model, entry['path'])]
    return [entry['path'] for entry in catalog()['models']
            if entry['role'] == 'draft' and not entry.get('error') and not entry.get('missing')
            and entry.get('architecture') == arch and family
            and entry['filename'].lower().startswith(f'mtp-{family}-'.lower())
            and (not entry.get('family') or entry['family'] == family)
            and (family != MODEL_FAMILY or is_exl3(model) or '-ownhead' not in entry['filename'].lower())
            and (family != QWEN4_FAMILY or draft_matches(model, entry['path']))]


def file_draft(model):
    """The family's external draft in a registered root, preferring one beside the target."""
    if not family_of(model) or builtin_mtp(model): return None
    folder = Path(model['path']).parent
    drafts = draft_candidates(model)
    drafts.sort(key=lambda p: (Path(p).parent != folder, p))
    return drafts[0] if drafts else None


def draft_architecture(path):
    """a draft file's architecture: the catalog's, else its header's; None when it cannot be read"""
    target = str(Path(path).resolve())
    found = next((m.get('architecture') for m in catalog()['models'] if m.get('path') == target), None)
    if found: return found
    try: return metadata(Path(path)).get('general.architecture')
    except (OSError, ValueError, struct.error): return None


def draft_matches(model, path):
    """Check DFlash target taps or the MTP block against the target header."""
    arch = model.get('architecture')
    try: d, t = metadata(Path(path)), metadata(Path(model['path']))
    except (OSError, ValueError, struct.error): return False
    if arch == 'muse-glimmer':
        return (d.get('general.architecture') == 'dflash' and d.get('dflash.block_size') == 16
                and d.get('dflash.target_layers') == [2, 14, 26, 38, 50] and d.get('dflash.block_count') == 5
                and d.get('dflash.embedding_length') == t.get('muse-glimmer.embedding_length') == 6656)
    return (d.get('general.architecture') == arch and (arch != 'qwen4exp' or qwen4exp_family(d) == family_of(model))
            and bool(appended_blocks(d, arch))
            and d.get(f'{arch}.embedding_length') == t.get(f'{arch}.embedding_length'))


def family_draft(model=None):
    """Prefer a matching draft beside the model. Flash-Next ranks its merged heads by type;
    EXL3 prefers a draft with its own output head since its output rotation mixes 128 rows."""
    if model:
        family = family_of(model)
        if family in (QWEN36_FAMILY, QWEN4_FAMILY, GLIMMER_FAMILY): return file_draft(model)
        if family != MODEL_FAMILY: return None
    own = is_exl3(model)
    drafts = draft_candidates(model)
    if DEFAULT_DRAFT.is_file() and str(DEFAULT_DRAFT) not in drafts: drafts.append(str(DEFAULT_DRAFT))
    folder = Path(model['path']).parent if model else None
    # the low-rank head (0.4.6) drafts the same tokens as the others, faster
    drafts.sort(key=lambda p: (own and '-ownhead' not in p.lower(), bool(folder and Path(p).parent != folder),
                               Path(p) != DEFAULT_DRAFT, '-head-' not in p.lower() and '-ownhead' not in p.lower(),
                               '-head-lr' not in p.lower() and '-lr512' not in p.lower(), 'Q4_K_M' not in p, p))
    return drafts[0] if drafts else None


def profile(model):
    default = dict(DEFAULTS)
    # Companion files may be installed separately.
    default['draft'] = family_draft(model) or ''
    family = family_of(model)
    default['mtp'] = bool(default['draft']) or builtin_mtp(model)
    if family == GLIMMER_FAMILY:
        default.update(context=32768, kv='f16', parallel=1, gpu_layers=999, host_experts=False,
                       mtp=False, draft_max=15, thinking='xhigh', image_min_tokens=0)
    if family == NEMO_FAMILY:
        room = (dedicated_vram_bytes() or 0) * CARVE_USABLE - OTHERS_GROWTH
        default.update(context=32768, kv='f16', parallel=1, gpu_layers=99, host_experts=False, draft_max=2,
                       batch=2048, ubatch=2048 if room >= 63 << 30 else 1024,
                       thinking='high', image_min_tokens=0)
    if family == QWEN4_FAMILY:
        # Measured 2026-12-04 on the official Q4_K_M with its Q4_0 draft file, 8K context, two 400-token answers:
        # 54.5 tok/s without drafts, 72.3 with one drafted token a step, 72.2 with two, 63.0 with three (84% / 58% /
        # 38% of the drafts accepted); at temperature 0.7 over three seeds 55.2 / 68.9 / 68.5 / 60.9. A step of
        # 18.5 ms becomes 25.6 with one draft (the draft 2.4, one more token to verify 3.7, the draft's cache 0.9) and
        # 30.3 with two, so the second pays only on code. A confidence threshold only loses. Read-in of a ~24K-token
        # prompt by micro-batch: 512 -> 1,349 tok/s, 1024 -> 1,463, 2048 -> 1,510, 4096 -> 1,469.
        # The context stays the app's 262,144: with MTP and the projector the load takes 27.9 GiB of dedicated GPU
        # memory there, 33.8 at 524,288 and 45.7 at the model's 1,048,576 (measured, see gpu_need_qwen4).
        default.update(kv='q8_0', parallel=1, host_experts=False, draft_max=1, batch=2048, ubatch=2048)
    default['vision'] = bool(mmproj_path({}, model))
    # sparse attention is this architecture's, and above 64K context it is what makes the load fit
    default['qsa'] = model.get('architecture') == 'qwen4exp'
    if model.get('context'): default['context'] = min(default['context'], int(model['context']))
    saved = settings()['profiles'].get(model['id'], {})
    # A profile written by an earlier version can carry fields this one no longer has. They are
    # dropped here rather than echoed to the page, which would send them straight back and have
    # validate_profile() refuse the whole profile as unknown.
    cfg = {**default, **{k: v for k, v in saved.items() if k in DEFAULTS}}
    # a profile saved with an older merged head moves to the low-rank one once that is on disk (0.4.6): it
    # drafts the same tokens, faster, and nobody chose the older head over it
    if ('-head-lr' in Path(default['draft']).name.lower() and '-head-' in Path(cfg['draft'] or '').name.lower()
            and '-head-lr' not in Path(cfg['draft']).name.lower()):
        cfg['draft'] = default['draft']
    # thinking was a switch before it was a level. Normalise here and not only in
    # validate_profile(): this is what the configuration page displays, and a stored `true`
    # reached it as a level called "true" whose help text does not exist.
    # a draft that cannot run with this target (an EXL3 one needs its own head) gives way to the family default
    if cfg['draft'] and '-ownhead' in Path(cfg['draft']).name.lower() and not is_exl3(model):
        cfg['draft'] = default['draft']
    if is_exl3(model) and '-ownhead' in Path(default['draft']).name.lower() and '-ownhead' not in Path(cfg['draft'] or '').name.lower():
        cfg['draft'] = default['draft']
    # likewise a qwen35moe model's: a draft of another architecture cannot run beside it (a profile an earlier version
    # saved holds Qwen3.8-Flash-Next's, the default then for every model)
    if (model.get('architecture') in DRAFT_FILE_ARCHS and cfg['draft']
            and draft_architecture(cfg['draft']) != model.get('architecture')):
        cfg['draft'] = default['draft']
    if model.get('architecture') == 'qwen4exp' and cfg['draft'] and not draft_of_family(model, cfg['draft']):
        cfg['draft'], cfg['mtp'] = default['draft'], cfg['mtp'] and default['mtp']
    if family in (QWEN4_FAMILY, GLIMMER_FAMILY) and not (cfg['draft'] and draft_matches(model, cfg['draft'])):
        cfg['draft'], cfg['mtp'] = default['draft'], cfg['mtp'] and bool(default['draft'])
    if cfg['mmproj'] and not projector_matches(model, Path(cfg['mmproj'])):
        cfg['mmproj'], cfg['vision'] = '', cfg['vision'] and default['vision']
    if type(cfg['thinking']) is bool: cfg['thinking'] = 'high' if cfg['thinking'] else 'off'
    if family == QWEN4_FAMILY and cfg['thinking'] == 'medium': cfg['thinking'] = 'high'
    if family == GLIMMER_FAMILY:
        cfg.update(batch=GLIMMER_BATCH, ubatch=GLIMMER_BATCH)
        if cfg['thinking'] not in GLIMMER_EFFORTS: cfg['thinking'] = 'xhigh'
    if family in (NEMO_FAMILY, GLIMMER_FAMILY):
        cfg.update(gpu_layers=NATIVE_LAYERS[model['architecture']], host_experts=False, parallel=1, kv_pool=0,
                   kv='f16', flash_attention='on', ngram_spec=False, prompt_cache_disk=False, trunk_decode_q6k=False)
    if family == NEMO_FAMILY:
        cfg['thinking'] = {'off':'low', 'medium':'high', 'xhigh':'max'}.get(cfg['thinking'], cfg['thinking'])
        cfg['draft_max'] = min(cfg['draft_max'], 3)
        cfg['draft'], cfg['mtp'] = '', cfg['mtp'] and default['mtp']
    # draft_min 0.3 in a profile saved before PROFILE_VERSION 2 is the old default, not a choice (see DEFAULTS)
    if saved.get('version', 1) < 2 and saved.get('draft_min') == 0.3: cfg['draft_min'] = DEFAULTS['draft_min']
    # Qwen3.6-35B-A3B leaves most of the carve free: the pool holds several full-length conversations (carve_kv_pool)
    if model.get('architecture') in DRAFT_FILE_ARCHS and 'kv_pool' not in saved:
        cfg['kv_pool'] = carve_kv_pool(model, cfg)
    return cfg


def validate_profile(raw, model, *, check_fit=True):
    if isinstance(raw, dict): raw = {k: v for k, v in raw.items() if k not in RETIRED_FIELDS}
    if not isinstance(raw, dict) or set(raw) - set(DEFAULTS): fail('unknown_field')
    cfg = {**profile(model), **raw}
    family = family_of(model)
    if family == GLIMMER_FAMILY: cfg.update(batch=GLIMMER_BATCH, ubatch=GLIMMER_BATCH)
    if family == NEMO_FAMILY and NEMO_PROFILE.get('enabled') is not True: fail('model_unlisted')
    context_max = min(model.get('context') or KV_POOL_MAX, KV_POOL_MAX) if family in (QWEN4_FAMILY,NEMO_FAMILY,GLIMMER_FAMILY) else 262144
    maximum = 15 if family == GLIMMER_FAMILY else 3 if family == NEMO_FAMILY else 8
    bounds = dict(context=(512,context_max), gpu_layers=(0,999), threads=(1,32), batch=(32,32768), ubatch=(32,32768), draft_max=(1,maximum), parallel=(1,16),
                  prompt_cache_disk_mib=(1024,262144), kv_pool=(0,KV_POOL_MAX), image_min_tokens=(0,4096))
    for field, (low, high) in bounds.items():
        if type(cfg[field]) is not int or not low <= cfg[field] <= high: fail('out_of_range', field=field, low=low, high=high)
    for field in ('mtp', 'ngram_spec', 'qsa', 'trunk_decode_q6k', 'vision', 'prompt_cache_disk', 'host_experts'):
        if type(cfg[field]) is not bool: fail('not_boolean', field=field)
    if model.get('architecture') in NATIVE_LAYERS:
        if (cfg['host_experts'] or cfg['gpu_layers'] != NATIVE_LAYERS[model['architecture']] or cfg['parallel'] != 1
                or cfg['kv_pool'] or cfg['kv'] != 'f16' or cfg['flash_attention'] != 'on' or cfg['ngram_spec']
                or cfg['prompt_cache_disk'] or cfg['trunk_decode_q6k']): fail('full_offload')
    # thinking was a switch before it was a level; a profile saved back then still loads
    if type(cfg['thinking']) is bool: cfg['thinking'] = 'high' if cfg['thinking'] else ('low' if family == NEMO_FAMILY else 'off')
    levels = thinking_efforts(model)
    if cfg['thinking'] not in levels: fail('thinking_level', levels=', '.join(levels))
    if type(cfg['draft_min']) not in (int,float) or not 0 <= cfg['draft_min'] <= 1: fail('draft_min')
    if cfg['ubatch'] > cfg['batch']: fail('ubatch_gt_batch')
    if model.get('context') and cfg['context'] > model['context']: fail('context_exceeds')
    if cfg['kv_pool'] and cfg['kv_pool'] < cfg['context']: fail('kv_pool_below_context', context=cfg['context'])
    if cfg['kv'] not in KV_TYPES: fail('kv_type')
    if cfg['flash_attention'] not in ('on', 'off'): fail('flash_attention_value')
    if not isinstance(cfg['draft'], str): fail('draft_path')
    if not isinstance(cfg['mmproj'], str): fail('mmproj_path')
    if cfg['vision']:
        # a path the user picked goes through the full check (it must sit in a registered model root);
        # the automatic one ships beside the model, so only its existence matters
        if cfg['mmproj']:
            projector = checked_file(cfg['mmproj'])
            if not projector_matches(model, projector): fail('mmproj_mismatch', name=projector.name)
        elif not mmproj_path(cfg, model): fail('mmproj_missing', name='mmproj*.gguf')
    if cfg['qsa']:
        if model.get('architecture') != 'qwen4exp':
            fail('qsa_architecture')
        if cfg['flash_attention'] != 'on': fail('qsa_needs_fa')
    if cfg['mtp'] and family == GLIMMER_FAMILY:
        if not cfg['draft'] or not draft_matches(model, checked_file(cfg['draft'])): fail('glimmer_draft')
    elif cfg['mtp'] and model['architecture'] != 'qwen4exp':
        # a model with its own MTP block drafts from it; a qwen35moe one without from a draft file of the block alone
        if not builtin_mtp(model):
            if model['architecture'] not in DRAFT_FILE_ARCHS: fail('mtp_architecture')
            if not cfg['draft'] or not Path(cfg['draft']).is_file(): fail('draft_missing')
            checked_file(cfg['draft'])
            if not draft_matches(model, cfg['draft']): fail('draft_mismatch', name=Path(cfg['draft']).name)
    elif cfg['mtp']:
        if not cfg['draft'] or not Path(cfg['draft']).is_file(): fail('draft_missing')
        draft = checked_file(cfg['draft'])
        family = family_of(model)
        dm = metadata(draft)
        if (not draft_of_family(model, draft) or draft_head_name(draft.name)
                or dm.get('general.architecture') != 'qwen4exp' or qwen4exp_family(dm) not in (None, family)
                or (family == QWEN4_FAMILY and not draft_matches(model, draft))):
            fail('draft_mismatch', name=draft.name)
    if check_fit and family in (NEMO_FAMILY, GLIMMER_FAMILY):
        plan = context_plan(model, cfg)
        if plan.get('error'): fail(plan['error'], **plan['params'])
    return cfg


def bundled_rocm():
    """The installed layout: the ROCm DLLs sit beside llama-server (tools/make_runtime_bundle.py),
    so Windows finds them without a PATH entry and there is no SDK directory at all. A build tree
    carries only the HIP runtime DLLs that System32 would otherwise shadow (bootstrap.py --build) and
    takes the rest of the SDK through PATH, so the test is a library only the bundle carries."""
    return (RUNTIME.parent / 'hipblas.dll').is_file()


def runtime_available():
    return (RUNTIME.is_file() and (RUNTIME.parent/'ggml-hip.dll').is_file()
            and (bundled_rocm() or (ROCM_BIN.is_dir() and (ROCM_BIN/'amdhip64_7.dll').is_file())))


def selected_runtime(cfg):
    return RUNTIME


def managed_runtime(path):
    # a server an install before 0.2.5 started from bin/hip-rocm101 is still this runtime's to adopt and stop
    legacy = RUNTIME.parent.parent / 'hip-rocm101' / RUNTIME.name
    return bool(path) and Path(path).resolve() in (RUNTIME.resolve(), legacy.resolve())


def runtime_info():
    """The ROCm release the runtime was built and bundled with, and the GPU target it carries kernels for:
    from BUNDLE.json in an install (tools/make_runtime_bundle.py), else from the SDK's own package names."""
    try:
        bundle = RUNTIME.parents[2] / 'BUNDLE.json'
        if bundle.is_file():
            b = json.loads(bundle.read_text(encoding='utf-8'))
            m = re.search(r'-(\d[\w.]*)\.dist-info$', b.get('rocm') or '')
            return {'rocm': m.group(1) if m else None, 'gfx': b.get('gfx')}
        site = ROCM_BIN.parents[1]
        core = sorted(site.glob('rocm_sdk_core-*.dist-info'))
        device = sorted(site.glob('rocm_sdk_device_gfx*.dist-info'))
        gfx = re.match(r'rocm_sdk_device_(gfx\w+?)-', device[-1].name) if device else None
        return {'rocm': core[-1].name[len('rocm_sdk_core-'):-len('.dist-info')] if core else None,
                'gfx': gfx.group(1) if gfx else None}
    except (OSError, ValueError, IndexError):
        return {}


def dedicated_vram_bytes():
    """The GPU's dedicated memory as the display driver registered it - on this machine, the BIOS
    carve. Read from the registry rather than asked of HIP, so it costs nothing and needs no GPU
    context. None when it cannot be read (not Windows, no adapter entry)."""
    try:
        import winreg
    except ImportError:
        return None
    best = None
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}') as adapters:
            for i in range(64):
                try: name = winreg.EnumKey(adapters, i)
                except OSError: break
                try:
                    with winreg.OpenKey(adapters, name) as adapter:
                        size = winreg.QueryValueEx(adapter, 'HardwareInformation.qwMemorySize')[0]
                except OSError: continue
                if isinstance(size, int) and size > (best or 0): best = size
    except OSError:
        return None
    return best


def draft_ubatch(pool):
    """The MTP draft's ubatch for a KV pool of `pool` cells: HIP_GATES' 2048 up to 512K cells, then smaller in
    proportion, in steps of 256, never under 512."""
    base = int(HIP_GATES['STRIX_SPEC_DRAFT_UBATCH'])
    if pool <= DRAFT_UBATCH_FULL_POOL:
        return base
    return max(512, base * DRAFT_UBATCH_FULL_POOL // pool // 256 * 256)


def kv_pool_cells(cfg):
    """The cells of the KV pool a load allocates: the context, or with several slots the kv_pool setting when it
    is larger, rounded up to the 256 cells llama.cpp pads the pool to."""
    pool = cfg['context']
    if cfg.get('parallel', 1) > 1 and cfg.get('kv_pool', 0) > pool:
        pool = (cfg['kv_pool'] + 255) // 256 * 256
    return pool


# Experts that do not fit the carve live in pinned system memory, read by the GPU in place through ROCm_Host (0.4.7).
# Left to the display driver, the overflow lands on whatever is allocated last - the KV cache and the compute buffers,
# which every token reads in small pieces: at the 64 GB carve decode ran 28% slower (09-18), at the 96 GB carve a KV
# pool past the carve cost 10-12% at long context. Experts are read whole, and from system memory as fast as from the
# carve (tmp/vram64: ~230 GB/s either way; at the 64 GB carve with 12-16 layers' experts there, prefill and decode
# matched the 96 GB carve). The estimate below sums what a load puts on the GPU, from the GGUF and the profile, with
# the per-slot and per-ubatch terms measured from the runtime's own buffer report (tmp/vram64, v64_cal); the experts
# of the last layers go to system memory until the rest fits, leaving HOST_EXPERT_MARGIN of the carve.
MIB = 1 << 20
# llama.cpp keeps these in system memory (the input layer). The per-layer table, BF16 / IQ4_NL or the EXL3 row codec
# (39 GB at 6 bits), is read from the file by rows (--lazy-mode); the EXL3 one comes with a per-head bias beside it.
CPU_TENSORS = ('token_embd.weight', 'per_layer_token_embd.weight', 'per_layer_token_embd.bias')
# a layer's experts: the weights and, beside EXL3 ones, their rot_in / rot_out (F16 [K, experts] / [N, experts], 9.8 MB
# a layer of the 4.05 bpw Qwen3.8-Flash-Next). The runtime creates those in the buffer of their weight, so the -ot
# pattern that sends the weights to ROCm_Host takes them along, and their bytes move with the layer.
EXPERT_TENSOR = re.compile(r'blk\.(\d+)\.ffn_(gate|up|down)_exps\.(c\d\.)?(weight|rot_in|rot_out)$')
HOST_EXPERT_MARGIN = 2560 * MIB          # context overhead outside the buffer report (~1.5 GiB) plus headroom
CARVE_USABLE = 0.96                      # the driver keeps the rest: at the 64 GB carve, dedicated tops out at 62.1 GiB
# The carve is not all the server's. Other programs hold part of it (the desktop, browsers, Electron apps: 2.8 GiB on
# 2026-10-08), and a buffer of a load that does not fit what is left the driver places in system memory and tries to
# move back every ~5 s, stalling the GPU ~0.3 s each time: the decode pauses of 0.4.7 - 0.5.2 (a 1.5 GiB buffer moving,
# tmp/stall/vram_watch.py; three drafts' buffers are ~1.8 GiB more than one's, which is why 0.5.3's one-draft cap hid
# them). The margin above assumed others held OTHERS_BASELINE; what they hold past that at load time, plus
# OTHERS_GROWTH for them to grow afterwards, comes off the server's share.
OTHERS_BASELINE = 700 * MIB
OTHERS_GROWTH = 512 * MIB
VISION_EXTRA = 300 * MIB                 # the projector's compute buffer and context beside its file (F16: 1.12 GiB in all)
KV_ELEM_BYTES = {'f16': 2.0, 'bf16': 2.0, 'q8_0': 34 / 32, 'q5_1': 24 / 32, 'q5_0': 22 / 32, 'q4_1': 20 / 32, 'q4_0': 18 / 32,
                 'iq4_nl': 18 / 32}
RS_BYTES_PER_SLOT = 469 * MIB            # Flash-Next's delta-net and conv states, one conversation (3747 MiB for 8)
# the target's compute buffer is the larger of two graphs' needs, one that grows with the ubatch alone and one with
# the ubatch and the pool. Measured 10-17 (q8_0, 4 slots, MTP): 3473 MiB at 262144 cells / ub 8192, 6930 at 262144 /
# 16384, 4290 at 512000 / 8192, 7302 at 768000 / 16384 - all four within 10 MiB
COMPUTE_BYTES_PER_UBATCH_TOKEN = 0.4229 * MIB
COMPUTE_POOL_GRAPH_BYTES_PER_UBATCH_TOKEN = 0.2118 * MIB
COMPUTE_BYTES_PER_CELL = 5.11 * 1024
# what the server takes beyond its buffer report with its first long prompts, by the ubatch (~0.95 GiB at 8192)
PROMPT_GROWTH_BYTES_PER_UBATCH_TOKEN = 0.115 * MIB
# the MTP draft's compute buffer: its prompt graphs store K/V and reserve no outputs (LLAMA_MTP_STORE_ONLY, the
# default), so the pool no longer enters it - 449 MiB at 262144 and 512000 cells, 602 at 768000 (a smaller draft ubatch)
DRAFT_COMPUTE_BYTES = 600 * MIB
DRAFT_MASK_BYTES_PER_CELL = 4.8 * 1024   # other architectures' drafts, a cell (kv-pool-draft-mask)


def compute_bytes(ubatch, cells):
    """The target's compute buffer (qwen4exp), measured 10-17."""
    return max(ubatch * COMPUTE_BYTES_PER_UBATCH_TOKEN,
               ubatch * COMPUTE_POOL_GRAPH_BYTES_PER_UBATCH_TOKEN + cells * COMPUTE_BYTES_PER_CELL)
# Measured 10-17 (64 GB carve, q8_0, 4 slots, MTP; 262144-768000 cells, ub 8192-16384, image input): the estimate is
# 0.2-0.7 GiB above the peak. The 10-10 term for memory beyond the buffer report past 2^19 cells (10.9 KiB a cell) was
# the QSA block keys - the size of the indexer keys, outside the KV buffer report - and the draft's pool-wide buffer.
# What a load really takes corrects the next one with the same settings (placement.json).


# The server starts with drafts of up to draft_limit(cfg) tokens and caps them at the profile's draft_max
# (STRIX_SPEC_DRAFT_CAP), so a draft length up to the limit applies to a running server (POST /strix/spec) instead of
# taking a reload, which empties the slots and the RAM cache. The per-slot tables are the limit's, under the cap.
DRAFT_LIMIT_MIN = 3


def draft_limit(cfg):
    return max(int(cfg.get('draft_max') or 0), DRAFT_LIMIT_MIN)


def model_shards(model):
    path = Path(model['path'])
    split = re.search(r'-(\d{5})-of-(\d{5})\.gguf$', path.name)
    if not split: return [path]
    return [path.with_name(path.name[:split.start()] + f'-{i:05}-of-{int(split[2]):05}.gguf') for i in range(1, int(split[2]) + 1)]


def tensor_bytes(paths):
    """{tensor name: bytes in the file} over a model's shards, from consecutive offsets - no type table needed."""
    out = {}
    for path in paths:
        lay = gguf_layout(path)
        ts = sorted(lay['tensors'], key=lambda t: t[3])
        end = lay['size'] - lay['data_start']
        for i, t in enumerate(ts):
            out[t[0]] = (ts[i + 1][3] if i + 1 < len(ts) else end) - t[3]
    return out


GGML_Q8_0 = 8


def trunk_twin_bytes(paths, skip=()):
    """What trunk_decode_q6k adds on the GPU: a Q6_K copy (210 bytes per 256 weights against Q8_0's 272) of every 2-D
    Q8_0 weight but the token embedding, beside its original (build_decode_twins in the fork); 2.6 GB for
    Qwen3.8-Flash-Next UD-IQ4_XS. The estimate left it out, so the switch put that much more on the carve than
    placement allowed for (issue #18)."""
    n = 0
    for path in paths:
        for name, dims, ttype, _ in gguf_layout(path)['tensors']:
            if ttype == GGML_Q8_0 and name not in CPU_TENSORS and not name.startswith(skip) and dims and dims[0] % 256 == 0 and all(d == 1 for d in dims[2:]):
                n += (dims[0] // 256) * (dims[1] if len(dims) > 1 else 1) * 210
    return n


def gpu_need_bytes(model, cfg, tb):
    """What a load of `model` with profile `cfg` puts on the GPU, with room to spare: the estimate (gpu_need_raw) and
    what loads with these settings took beyond it when they ran (placement.json), else HOST_EXPERT_MARGIN."""
    raw = gpu_need_raw(model, cfg, tb)
    if raw is None: return None
    err = measured_error(model, cfg)
    return raw + (max(err, -1024 * MIB) + MEASURED_HEADROOM if err is not None else HOST_EXPERT_MARGIN)


# What loads really put on the GPU, against the estimate, by model and the settings that change it: the server's
# dedicated GPU memory as Windows counts it (GPU Process Memory), its peak while it ran - it grows by ~1 GiB with the
# first long prompt. Measured 10-10 on the 64 GB carve, the estimate was within 1.2 GiB at the defaults but 4.7 GiB
# short at ubatch 16384, a 768K pool and image input, enough to overfill the carve and bring back the decode pauses.
# The next load with the same settings places the experts by the measurement, with MEASURED_HEADROOM to spare.
MEASURED_HEADROOM = 768 * MIB
MEM_KEYS = ('kv', 'kv_pool', 'parallel', 'context', 'batch', 'ubatch', 'mtp', 'draft', 'vision', 'mmproj', 'qsa',
            'trunk_decode_q6k', 'gpu_layers', 'flash_attention', 'host_experts')
# a load that already fills the carve to within this when it is ready overfills it with its first long prompt: it is
# replaced once, placed by what was just measured
OVERFULL_SLACK = 768 * MIB


def mem_key(model, cfg):
    # host_experts only when off, so that the measurements 0.5.6 recorded before the switch keep their keys
    keys = {k: cfg.get(k) for k in MEM_KEYS if k != 'host_experts' or cfg.get(k) is False}
    if model.get('architecture') == 'qwen4exp' and family_of(model) == QWEN4_FAMILY:
        # The old qwen4exp residual used Flash-Next's graph. Share new observations only at equivalent dimensions.
        keys.update(qwen4_estimator=1, ngram_spec=bool(cfg.get('ngram_spec')))
        if cfg.get('mtp'): keys['draft_limit'] = draft_limit(cfg)
        if cfg.get('vision'):
            keys.update(image_min_tokens=cfg.get('image_min_tokens'), mmproj=str(mmproj_path(cfg, model) or ''))
    return model['id'] + ' ' + json.dumps(keys, sort_keys=True)


def measured_error(model, cfg):
    rec = read_json(DATA / 'placement.json', {}).get(mem_key(model, cfg))
    return rec.get('error') if isinstance(rec, dict) and isinstance(rec.get('error'), (int, float)) else None


def gpu_need_raw(model, cfg, tb):
    """The estimate: weights, KV pool, recurrent states, compute buffers and the MTP draft's own. The constants above
    are qwen4exp's; qwen35moe has its own terms (gpu_need_qwen35), other architectures get gpu_need_generic's."""
    meta = metadata(Path(model['path']))
    arch = meta.get('general.architecture')
    if arch == 'nemochonk': return gpu_need_nemo(model, meta, cfg, tb)
    if arch == 'muse-glimmer': return gpu_need_glimmer(model, meta, cfg, tb)
    if arch in DRAFT_FILE_ARCHS: return gpu_need_qwen35(model, meta, arch, cfg, tb)
    if qwen4exp_family(meta) == QWEN4_FAMILY: return gpu_need_qwen4(model, meta, cfg, tb)
    if arch != 'qwen4exp': return gpu_need_generic(model, meta, arch, cfg, tb)
    cells, slots = kv_pool_cells(cfg), cfg.get('parallel', 1)
    n_attn = meta[f'{arch}.block_count'] // max(1, meta.get(f'{arch}.full_attention_interval', 1))
    kvh, kl = meta[f'{arch}.attention.head_count_kv'], meta[f'{arch}.attention.key_length']
    vl, il = meta.get(f'{arch}.attention.value_length', kl), meta.get(f'{arch}.attention.indexer.key_length', 0)
    elem = KV_ELEM_BYTES.get(cfg['kv'], 2.0)
    # with QSA: the indexer keys (f16) and the block keys, as large again
    per_cell_layer = kvh * (kl + vl) * elem + (il * 2 * 2 if cfg.get('qsa') else 0)
    need = sum(v for k, v in tb.items() if k not in CPU_TENSORS) * 1.01        # rows padded on the GPU
    need += cells * n_attn * per_cell_layer + slots * RS_BYTES_PER_SLOT
    need += compute_bytes(cfg['ubatch'], cells) + cfg['ubatch'] * PROMPT_GROWTH_BYTES_PER_UBATCH_TOKEN
    if cfg.get('vision'):
        mm = mmproj_path(cfg, model)
        if mm and mm.is_file(): need += mm.stat().st_size + VISION_EXTRA
    if cfg.get('mtp') and cfg.get('draft') and Path(cfg['draft']).is_file():
        # the draft's K/V are f16 whatever the target's type
        need += Path(cfg['draft']).stat().st_size * 1.1 + cells * (kvh * (kl + vl) * 2 + (il * 2 if cfg.get('qsa') else 0)) + 300 * MIB
        need += DRAFT_COMPUTE_BYTES
    if cfg.get('trunk_decode_q6k'):
        need += trunk_twin_bytes(model_shards(model)) * 1.01
    return need


def appended_blocks(meta, arch):
    """The blocks a GGUF appends past its trunk for its own MTP head (nextn_predict_layers). This server never loads
    them - its drafts come from a file of their own - so they take no GPU memory and moving their experts frees none."""
    n, k = meta.get(f'{arch}.block_count'), meta.get(f'{arch}.nextn_predict_layers')
    return set(range(n - k, n)) if isinstance(n, int) and isinstance(k, int) and 0 < k < n else set()


# Other architectures: the same terms from the GGUF's own shape keys. The compute buffers and the MoE's scratch grow
# with the ubatch by what a token holds there - rows of the residual stream and of its experts' FFN - fitted to
# Nemotron 3.5 Super Q4_K_M (10-15, 262144 cells, 8 slots, 12 layers' experts in system memory: 59.7 GiB at its peak
# with ub 8192 and image input, 59.3 estimated; 51.4 with ub 2048, 51.8 estimated). Approximate; what a load really
# takes corrects the next one with the same settings (placement.json).
GENERIC_EMBD_ROWS = 16
GENERIC_FFN_ROWS = 3
# and the draft context of a model's own MTP block, at its ubatch: with it Nemotron peaked at 57.9 GiB against 55.8
# estimated at five rows (18 layers' experts in system memory, image input)
GENERIC_DRAFT_FFN_ROWS = 6


def gpu_need_generic(model, meta, arch, cfg, tb):
    if not arch or not isinstance(meta.get(f'{arch}.block_count'), int): return None
    mtp_blocks = appended_blocks(meta, arch) if cfg.get('mtp') else set()
    skip = appended_blocks(meta, arch) - mtp_blocks
    block = lambda name: int(name.split('.')[1]) if re.match(r'blk\.\d+\.', name) else -1
    need = sum(v for k, v in tb.items() if k not in CPU_TENSORS and block(k) not in skip) * 1.01
    n_layer = meta[f'{arch}.block_count'] - len(appended_blocks(meta, arch))

    def per_layer(key):
        v = meta.get(f'{arch}.{key}')
        return (list(v[:n_layer]) + [0] * (n_layer - len(v))) if isinstance(v, list) else [v or 0] * n_layer

    def biggest(key):
        v = meta.get(f'{arch}.{key}')
        return max(v or [0]) if isinstance(v, list) else (v or 0)
    kvh, ff = per_layer('attention.head_count_kv'), per_layer('feed_forward_length')
    interval = meta.get(f'{arch}.full_attention_interval')
    if interval and not isinstance(meta.get(f'{arch}.attention.head_count_kv'), list):
        kvh = [h if (i + 1) % interval == 0 else 0 for i, h in enumerate(kvh)]
    n_embd, n_head = biggest('embedding_length'), biggest('attention.head_count')
    kl = meta.get(f'{arch}.attention.key_length') or (n_embd // n_head if n_head else 0)
    vl = meta.get(f'{arch}.attention.value_length') or kl
    cells, slots, elem = kv_pool_cells(cfg), cfg.get('parallel', 1), KV_ELEM_BYTES.get(cfg['kv'], 2.0)
    # sliding-window layers (every other one) keep a window per conversation and a ubatch
    window = meta.get(f'{arch}.attention.sliding_window')
    for i, h in enumerate(kvh):
        n = min(cells, slots * window + cfg['ubatch']) if window and i % 2 == 0 else cells
        need += n * h * (kl + vl) * elem
    # recurrent layers (Mamba-2, gated delta net): no K/V heads, and no FFN where the model sizes FFNs per layer
    d_inner, d_state = meta.get(f'{arch}.ssm.inner_size'), meta.get(f'{arch}.ssm.state_size')
    if d_inner and d_state:
        per_ff = isinstance(meta.get(f'{arch}.feed_forward_length'), list)
        n_rec = sum(1 for h, f in zip(kvh, ff) if not h and not (per_ff and f))
        conv = ((meta.get(f'{arch}.ssm.conv_kernel') or 4) - 1) * (d_inner + 2 * (meta.get(f'{arch}.ssm.group_count') or 1) * d_state)
        need += (slots + 1) * n_rec * (conv + d_inner * d_state) * 4
    used, ff_exp = biggest('expert_used_count'), biggest('expert_feed_forward_length')
    ffn_rows = used * ff_exp if used and ff_exp else max(ff or [0])
    need += cfg['ubatch'] * (n_embd * GENERIC_EMBD_ROWS + ffn_rows * GENERIC_FFN_ROWS) * 4
    # the model's own MTP block: its weights are counted above; its draft context keeps f16 K/V for the block's
    # attention, a mask over the pool (DRAFT_MASK_BYTES_PER_CELL) and compute buffers at the draft ubatch
    if mtp_blocks:
        all_kvh = meta.get(f'{arch}.attention.head_count_kv')
        for b in mtp_blocks:
            h = all_kvh[b] if isinstance(all_kvh, list) and b < len(all_kvh) else (all_kvh or 0)
            need += cells * h * (kl + vl) * 2
        need += draft_ubatch(cells) * (n_embd * GENERIC_EMBD_ROWS + ffn_rows * GENERIC_DRAFT_FFN_ROWS) * 4 + cells * DRAFT_MASK_BYTES_PER_CELL
    if cfg.get('vision'):
        mm = mmproj_path(cfg, model)
        if mm and mm.is_file(): need += mm.stat().st_size + VISION_EXTRA
    return need


def glimmer_cache(meta, cfg):
    """Two separately padded pools: all global positions and the local rings plus a micro-batch."""
    attention = 'muse-glimmer.attention.'
    cells = (kv_pool_cells(cfg) + 255) // 256 * 256
    window = meta[attention + 'sliding_window'] * cfg['parallel'] + GLIMMER_BATCH
    local_cells = min(cells, (window + 255) // 256 * 256)
    pattern = meta[attention + 'sliding_window_pattern']
    local = sum(bool(item) for item in pattern)
    width = meta[attention + 'head_count_kv'] * (meta[attention + 'key_length'] + meta[attention + 'value_length'])
    return ((len(pattern) - local) * cells + local * local_cells) * width * KV_ELEM_BYTES[cfg['kv']]


def gpu_need_glimmer(model, meta, cfg, tb):
    """Full placement plus KV and estimated graph, capture and projector reserves; not a measured peak."""
    cells = (kv_pool_cells(cfg) + 255) // 256 * 256
    ubatch = GLIMMER_BATCH
    weights = sum(size for name, size in tb.items() if name not in CPU_TENSORS)
    need = weights * 1.01 + glimmer_cache(meta, cfg)
    hidden, ffn = meta['muse-glimmer.embedding_length'], meta['muse-glimmer.feed_forward_length']
    mask = 4 if cfg['flash_attention'] == 'on' else 4 * meta['muse-glimmer.attention.head_count']
    need += ubatch * (4 * (8 * hidden + 3 * ffn) + cells * mask)
    if cfg['mtp']:
        draft = Path(cfg['draft'])
        header = metadata(draft)
        layers = header['dflash.block_count']
        width = header['dflash.attention.head_count_kv'] * (header['dflash.attention.key_length'] + header['dflash.attention.value_length'])
        window = header['dflash.attention.sliding_window'] * cfg['parallel'] + ubatch
        need += draft.stat().st_size * 1.01 + layers * min(cells, (window + 255) // 256 * 256) * width * 2
        need += 4 * hidden * len(header['dflash.target_layers']) * cfg['batch']
    projector = mmproj_path(cfg, model) if cfg.get('vision') else None
    if projector and projector.is_file(): need += projector.stat().st_size + VISION_EXTRA
    return need


def gpu_need_nemo(model, meta, cfg, tb):
    """Planning estimate, not a measured peak. Include the dense DSA scores and masks pending row-list attention."""
    shape = {key.removeprefix('nemochonk.'): value for key,value in meta.items() if key.startswith('nemochonk.')}
    appended = appended_blocks(meta, 'nemochonk')
    trunk = shape['block_count'] - len(appended)
    heads = shape['attention.head_count_kv']
    attention = sum(bool(count) for count in heads[:trunk])
    draft = bool(cfg.get('mtp') and appended)
    draft_prefixes = tuple(f'blk.{layer}.' for layer in appended)
    weights = sum(size for name,size in tb.items() if name not in CPU_TENSORS and not name.startswith(draft_prefixes))
    need = weights * 1.01
    if model.get('quant') == NEMO_PROFILE.get('variant') and trunk == 40:
        need = max(need, 50.1 * (1 << 30))
    cells, slots, ubatch = kv_pool_cells(cfg), cfg['parallel'], cfg['ubatch']
    cells = (cells + 255) // 256 * 256
    width = shape['attention.key_length'] + shape['attention.value_length']
    index = 2 * shape['attention.indexer.key_length']
    need += cells * attention * (width * KV_ELEM_BYTES[cfg['kv']] + index)
    groups, state, inner = shape['ssm.group_count'], shape['ssm.state_size'], shape['ssm.inner_size']
    channels = groups * state + 3 * (groups * state + inner)
    recurrent = (shape['ssm.conv_kernel'] - 1) * channels + groups * state * state
    rollback = cfg['draft_max'] if draft else 0
    need += 4 * slots * (1 + rollback) * (trunk - attention) * recurrent
    rows = 4 * max(qwen35_token_rows(meta, 'nemochonk'), 3 * channels + 3 * groups * state)
    mask = 8 if cfg['flash_attention'] == 'on' else 12 + 4 * shape['attention.head_count']
    need += ubatch * (rows + PROMPT_GROWTH_BYTES_PER_UBATCH_TOKEN + cells * mask)
    if draft:
        need += sum(size for name,size in tb.items() if name.startswith(draft_prefixes)) * 1.01
        need += cells * (2 * width + index + DRAFT_MASK_BYTES_PER_CELL)
        need += min(ubatch, draft_ubatch(cells)) * rows
    projector = mmproj_path(cfg, model) if cfg.get('vision') else None
    if projector and projector.is_file(): need += projector.stat().st_size + VISION_EXTRA
    return need


def qwen4_cache(meta, layers, cells, elem, block_keys):
    """K/V, the f16 MQA indexer keys and its optional block-key cache. Four indexer query heads share one key."""
    k = 'qwen4exp.'
    kv = meta[k+'attention.head_count_kv'] * (meta[k+'attention.key_length'] + meta[k+'attention.value_length']) * elem
    index = meta[k+'attention.indexer.key_length'] * 2
    total = 0
    for layer in layers:
        ratio = max(1, meta[k+'attention.compress_ratios'][layer])
        block_rows = (cells // ratio + 1) * ratio if block_keys else 0
        total += cells * (kv + index) + block_rows * index
    return total


# Measured 2026-12-04 on the official files (the app's own launch line, dedicated GPU memory of the loaded server):
# contexts of 8,192 / 262,144 / 524,288 / 1,048,576, MTP on and off, q8_0 and f16 K/V, sparse attention on. Against the
# caches and score rows below the load grew 2,922 bytes a cell more (2,048 of them are the read-in kernel's packed f16
# copy of one layer's K and V), 1,000 more with the draft context, and held about 0.25 GiB more at every size. With
# these the estimate is 0.0 to 0.4 GiB above each of the eight loads (22.6 to 45.7 GiB); a ~200K-token prompt added
# 0.2 GiB to the load.
QWEN4_CELL_BYTES = 2922
QWEN4_DRAFT_CELL_BYTES = 1000
QWEN4_FIXED_BYTES = 256 << 20


def gpu_need_qwen4(model, meta, cfg, tb):
    """Dedicated GPU budget for full offload. Tensor spans and cache dimensions come from the selected GGUF; the
    per-cell and fixed terms above are measured loads. The image workspace is still to be measured with an image."""
    k = 'qwen4exp.'
    appended = appended_blocks(meta, 'qwen4exp')
    trunk = meta[k+'block_count'] - len(appended)
    recurrent = meta[k+'attention.recurrent_layers'][:trunk]
    attention = [i for i, rec in enumerate(recurrent) if not rec]
    cells = (kv_pool_cells(cfg) + 255) // 256 * 256
    slots, ub = cfg.get('parallel', 1), min(cfg['ubatch'], cells)
    hidden, hc = meta[k+'embedding_length'], meta[k+'hyper_connection.count']
    draft = Path(cfg['draft']) if cfg.get('mtp') and cfg.get('draft') else None
    skip = tuple(f'blk.{i}.' for i in appended)
    weights = sum(size for name, size in tb.items() if name not in CPU_TENSORS and not name.startswith(skip))
    if cfg.get('trunk_decode_q6k'): weights += trunk_twin_bytes(model_shards(model), skip)
    need = weights * 1.01 + qwen4_cache(meta, attention, cells, KV_ELEM_BYTES[cfg['kv']], cfg.get('qsa'))

    # llama_memory_recurrent: f32 S/R and PLE history, with one extra row per rollback position.
    # The two alternating GDN record sets hold at least eight positions (STRIX_GDN_ACC).
    inner, state, groups = (meta[k+s] for s in ('ssm.inner_size', 'ssm.state_size', 'ssm.group_count'))
    hv = meta[k+'ssm.time_step_rank']
    rollback = max(draft_limit(cfg) if draft else 0, 8 if cfg.get('ngram_spec') else 0)
    rs = sum(recurrent) * (inner * state + (meta[k+'ssm.conv_kernel'] - 1) * (inner + 2 * groups * state))
    ple = len(meta.get(k+'ple.layers', [])) * (meta.get(k+'ple.conv_kernel', 1) - 1) * meta.get(k+'ple.ngram_size', 0) * hc * hidden
    records = sum(recurrent) * 2 * max(8, rollback + 1) * (hv * state + groups * state + hv)
    need += 4 * slots * ((rs + ple) * (rollback + 1) + records)

    # To measure: reserve the widest recurrent/MoE token rows plus HC streams, or the attention graph.
    # Sweep ubatch and pool separately; compare the reserve log, then peak dedicated usage on a full prompt.
    stream = 4 * hc * hidden
    rows = 4 * qwen35_token_rows(meta, 'qwen4exp') + stream
    if cfg.get('qsa'):
        strip = min(ub, 512)  # LLAMA_QSA_QUERY_STRIP
        ratio = min(meta[k+'attention.compress_ratios'][i] for i in attention)
        scores = 4 * meta[k+'attention.indexer.head_count'] * strip * ((cells + ratio - 1) // ratio)
        need += cells * QWEN4_CELL_BYTES + QWEN4_FIXED_BYTES
    else:
        mask_bytes = 2 if cfg.get('flash_attention') == 'on' else 4 + 4 * meta[k+'attention.head_count']
        scores = cells * ub * mask_bytes
    need += max(ub * rows, ub * stream + scores) + ub * stream

    if draft and draft.is_file():
        dm = metadata(draft)
        blocks = sorted(appended_blocks(dm, 'qwen4exp'))
        need += sum(v for n, v in tensor_bytes([draft]).items() if n not in CPU_TENSORS) * 1.01
        need += qwen4_cache(dm, blocks, cells, 2, cfg.get('qsa')) + cells * QWEN4_DRAFT_CELL_BYTES
        for i in blocks:
            ratio = dm[k+'attention.compress_ratios'][i] or meta[k+'attention.compress_ratios'][attention[-1]]
            need += 4 * (dm[k+'attention.indexer.top_k'] + ratio - 1) * (slots * 8 + 2)
        # To measure with the separate draft on/off at equal target settings: store-only graph at the draft ubatch.
        need += min(ub, draft_ubatch(cells)) * (4 * qwen35_token_rows(dm, 'qwen4exp') + stream)
    mm = mmproj_path(cfg, model) if cfg.get('vision') else None
    if mm and mm.is_file():
        vm = metadata(mm)
        need += sum(tensor_bytes([mm]).values()) * 1.01
        # To measure with an image: workspace at the profile's minimum image tokens (larger images can need more).
        native_grid = vm['clip.vision.image_size'] // vm['clip.vision.patch_size']
        patches = max(native_grid ** 2, cfg.get('image_min_tokens', 0) * vm['clip.vision.spatial_merge_size'] ** 2)
        need += 4 * patches * (4 * vm['clip.vision.embedding_length'] + 2 * vm['clip.vision.feed_forward_length'])
    return need


# qwen35moe (Qwen3.6-35B-A3B): the terms from its own graph and memory, not fitted yet - no load of it has been measured
# here; the first load with each setting corrects the next through placement.json, as for every model.
# - Recurrent states: a row per conversation in each gated-delta-net layer, f32: the conv rows ((d_conv - 1) x the q/k/v
#   channels) and the state (d_state x d_inner), 2.1 MiB a layer. With MTP every conversation keeps as many rows again
#   as a draft is long (n_rs_seq = --spec-draft-n-max) to roll a rejected draft back: 8 slots x 4 rows x 30 layers, 2 GiB.
# - Compute buffer: the graph is reserved for a ubatch over the whole pool, so the f16 attention mask, cells x ubatch,
#   is in it (16 KiB a cell at ubatch 8192, near the K/V's 20); then the rows a token holds at once in the widest layer
#   (qwen35_token_rows), and PROMPT_GROWTH as for qwen4exp.
# - MTP draft context (its own block, or a draft file of the block alone): f16 K/V of the one layer, its mask and rows
#   at the draft ubatch (draft_ubatch).
def qwen35_token_rows(meta, arch):
    """f32 values a token holds at once in the widest layer of a qwen35moe graph: a delta-net layer's q/k/v projection,
    conv input and output, z, the net's output and its gated norm, and the residuals; or an MoE layer's gate, up and
    their product and the down rows of each used expert, and the residual, norm and sum"""
    def one(key):
        v = meta.get(f'{arch}.{key}')
        return max(v or [0]) if isinstance(v, list) else (v or 0)
    n_embd, d_inner, d_state, groups = (one(k) for k in ('embedding_length', 'ssm.inner_size', 'ssm.state_size', 'ssm.group_count'))
    used, ff = one('expert_used_count'), one('expert_feed_forward_length')
    channels = d_inner + 2 * groups * d_state
    return max(3 * channels + 3 * d_inner + 2 * n_embd, used * (3 * ff + 2 * n_embd) + 3 * n_embd)


def qwen35_need(model, meta, arch, cfg, weights, draft, drafts):
    """What a qwen35moe load puts on the GPU besides `weights` (the target's on the GPU) and `draft` (a draft file's):
    see above. `drafts`: whether an MTP draft context runs."""
    def one(key):
        v = meta.get(f'{arch}.{key}')
        return max(v or [0]) if isinstance(v, list) else (v or 0)
    nextn = appended_blocks(meta, arch)
    n_layer = meta[f'{arch}.block_count'] - len(nextn)
    interval = one('full_attention_interval') or 4
    n_attn = sum(1 for i in range(n_layer) if (i + 1) % interval == 0)
    kvh, n_head, n_embd = one('attention.head_count_kv'), one('attention.head_count'), one('embedding_length')
    kl = one('attention.key_length') or (n_embd // n_head if n_head else 0)
    vl = one('attention.value_length') or kl
    d_inner, d_state, groups = one('ssm.inner_size'), one('ssm.state_size'), one('ssm.group_count')
    d_conv = one('ssm.conv_kernel') or 4
    cells, slots, ub = kv_pool_cells(cfg), cfg.get('parallel', 1), cfg['ubatch']
    # f16 with flash attention; without it the mask is f32 and the scores of every head are a tensor of their own
    mask = 2 if cfg.get('flash_attention', 'on') != 'off' else 4 + 4 * n_head
    rows = qwen35_token_rows(meta, arch) * 4
    need = weights + draft + cells * n_attn * kvh * (kl + vl) * KV_ELEM_BYTES.get(cfg['kv'], 2.0)
    rs_rows = slots * (1 + (draft_limit(cfg) if cfg.get('mtp') else 0))
    need += rs_rows * (n_layer - n_attn) * ((d_conv - 1) * (d_inner + 2 * groups * d_state) + d_state * d_inner) * 4
    need += ub * (rows + PROMPT_GROWTH_BYTES_PER_UBATCH_TOKEN) + cells * ub * mask
    if drafts:
        # the draft context caps its ubatch below the target's (STRIX_SPEC_DRAFT_UBATCH); its K/V are f16
        dub = min(ub, draft_ubatch(cells))
        need += cells * max(1, len(nextn)) * kvh * (kl + vl) * 2 + dub * rows + cells * dub * mask
    if cfg.get('vision'):
        mm = mmproj_path(cfg, model)
        if mm and mm.is_file(): need += mm.stat().st_size + VISION_EXTRA
    return need


def gpu_need_qwen35(model, meta, arch, cfg, tb):
    nextn = appended_blocks(meta, arch)
    builtin = bool(cfg.get('mtp')) and bool(nextn)
    block = lambda name: int(name.split('.')[1]) if re.match(r'blk\.\d+\.', name) else -1
    # the MTP block is loaded only when it drafts (the fork skips its tensors otherwise)
    weights = sum(v for k, v in tb.items() if k not in CPU_TENSORS and (builtin or block(k) not in nextn))
    draft = 0
    if cfg.get('mtp') and not nextn and cfg.get('draft') and Path(cfg['draft']).is_file():
        # a draft file of the block alone: its embeddings stay in system memory, its head and block go to the GPU
        draft = sum(v for k, v in tensor_bytes([Path(cfg['draft'])]).items() if k not in CPU_TENSORS)
    if cfg.get('trunk_decode_q6k'):
        weights += trunk_twin_bytes(model_shards(model))      # the runtime makes them for every model's Q8_0 matrices
    return qwen35_need(model, meta, arch, cfg, weights * 1.01, draft * 1.01, builtin or draft > 0)


# Qwen3.6-35B-A3B leaves most of a carve free, so its pool (kv_pool) holds the most full-length conversations of
# POOL_CONVERSATIONS that the estimate fits in the carve with nothing in system memory - with the defaults two at the
# 64 GB carve and four at the 96 GB one (~42 KiB a cell: K/V 20, the target's mask 16, the draft's K/V and mask 6) -
# else the context alone. Other programs' share of the carve is taken as POOL_OTHERS, not read, so that the default
# stays the same from one call to the next; a saved kv_pool is the user's.
# 11-03: off (pool = context, as for Flash-Next) until measured: qwen35moe's hybrid memory has no KV regions, so a
# conversation late in a larger pool reads every earlier conversation's cells on each step
POOL_CONVERSATIONS = ()
POOL_OTHERS = 2 << 30


def carve_kv_pool(model, cfg, dedicated=None):
    if cfg.get('parallel', 1) < 2: return 0
    dedicated = dedicated_vram_bytes() if dedicated is None else dedicated
    if not dedicated: return 0
    try:
        meta = metadata(Path(model['path']))
        arch = meta.get('general.architecture')
        if arch not in DRAFT_FILE_ARCHS: return 0
        # the files' sizes: no tensor table to read, and the embeddings and the MTP block they count are room to spare
        weights = model.get('size') or sum(p.stat().st_size for p in model_shards(model))
        nextn = appended_blocks(meta, arch)
        draft = Path(cfg['draft']).stat().st_size if cfg.get('mtp') and not nextn and cfg.get('draft') and Path(cfg['draft']).is_file() else 0
        drafts = bool(cfg.get('mtp')) and (bool(nextn) or draft > 0)
        room = dedicated * CARVE_USABLE - POOL_OTHERS - OTHERS_GROWTH - HOST_EXPERT_MARGIN
        for n in POOL_CONVERSATIONS:
            pool = min(KV_POOL_MAX, n * cfg['context'])
            if pool > cfg['context'] and qwen35_need(model, meta, arch, dict(cfg, kv_pool=pool), weights, draft, drafts) <= room:
                return pool
    except (OSError, ValueError, KeyError, TypeError, struct.error):
        pass
    return 0


def builtin_mtp(model):
    """Whether the model carries its own MTP block (nextn_predict_layers), which the server drafts from with no draft
    file - the draft context on the model's weights. qwen4exp drafts from a file of its own (family_draft)."""
    if model.get('architecture') == 'qwen4exp': return False
    if model.get('architecture') == 'nemochonk' and not (NEMO_PROFILE.get('enabled') is True
                                                        and NEMO_PROFILE.get('mtp_enabled') is True): return False
    try:
        meta = metadata(Path(model['path']))
    except (OSError, ValueError):
        return False
    if model.get('architecture') == 'nemochonk':
        return meta.get('general.architecture') == 'nemochonk' and len(appended_blocks(meta, 'nemochonk')) == 1
    return bool(appended_blocks(meta, meta.get('general.architecture')))


def total_ram_bytes():
    if os.name != 'nt': return None
    ms = _MemoryStatus(); ms.dwLength = ctypes.sizeof(ms)
    return ms.ullTotalPhys if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)) else None


_PDH_ITEM = None


def gpu_dedicated_usage():
    """(all processes, llama-server processes) dedicated GPU memory in use now, from the counters Task Manager reads
    ("GPU Adapter Memory" and "GPU Process Memory"); None when they cannot be read."""
    global _PDH_ITEM
    if os.name != 'nt': return None
    try:
        pdh = ctypes.windll.pdh
        if _PDH_ITEM is None:
            class FMT(ctypes.Structure):
                _fields_ = [('CStatus', wintypes.DWORD), ('pad', wintypes.DWORD), ('largeValue', ctypes.c_longlong)]

            class ITEM(ctypes.Structure):
                _fields_ = [('szName', ctypes.c_wchar_p), ('FmtValue', FMT)]
            _PDH_ITEM = ITEM
        q = ctypes.c_void_p()
        if pdh.PdhOpenQueryW(None, 0, ctypes.byref(q)): return None
        try:
            hs = []
            for path in ('\\GPU Adapter Memory(*)\\Dedicated Usage', '\\GPU Process Memory(*)\\Dedicated Usage',
                         '\\Process(*)\\ID Process'):
                h = ctypes.c_void_p()
                if pdh.PdhAddEnglishCounterW(q, path, 0, ctypes.byref(h)): return None
                hs.append(h)
            if pdh.PdhCollectQueryData(q): return None

            def values(h):
                size, count = wintypes.DWORD(0), wintypes.DWORD(0)
                pdh.PdhGetFormattedCounterArrayW(h, 0x400, ctypes.byref(size), ctypes.byref(count), None)
                if not size.value: return []
                buf = (ctypes.c_byte * size.value)()
                if pdh.PdhGetFormattedCounterArrayW(h, 0x400, ctypes.byref(size), ctypes.byref(count), buf): return []
                it = ctypes.cast(buf, ctypes.POINTER(_PDH_ITEM))
                return [(it[i].szName or '', it[i].FmtValue.largeValue) for i in range(count.value)]
            adapter = values(hs[0])
            if not adapter: return None
            # the llama-server processes, by name from the Process counters (instances "llama-server", "llama-server#1")
            servers = {'pid_%d_' % v for n, v in values(hs[2]) if n.lower().startswith('llama-server')}
            ours = sum(v for n, v in values(hs[1]) if any(n.startswith(t) for t in servers))
            return max(v for _, v in adapter), ours
        finally:
            pdh.PdhCloseQuery(q)
    except (OSError, AttributeError, ValueError):
        return None


def other_programs_dedicated():
    """Dedicated GPU memory other programs hold now (any llama-server's left out: a reload replaces it)."""
    u = gpu_dedicated_usage()
    return None if u is None else max(0, u[0] - u[1])


def expert_bytes_by_layer(tb, skip=()):
    """{layer: bytes of its experts (EXPERT_TENSOR)} from tensor_bytes, the layers in `skip` left out"""
    out = {}
    for name, size in tb.items():
        m = EXPERT_TENSOR.match(name)
        if m and int(m[1]) not in skip: out[int(m[1])] = out.get(int(m[1]), 0) + size
    return out


def host_expert_layers(model, cfg, dedicated=None, ram=None, others=None):
    """The layers whose experts this load keeps in system memory: none when it fits the carve, else the last layers'
    until the rest does. Bounded by system memory, leaving 16 GiB of it to Windows and everything else. The carve's
    share is less what other programs hold beyond OTHERS_BASELINE (measured now when the carve is), less OTHERS_GROWTH."""
    # leave the overflow to the display driver: the profile's switch, or STRIX_HOST_EXPERTS=0 for every profile
    if os.environ.get('STRIX_HOST_EXPERTS') == '0' or cfg.get('host_experts') is False: return []
    if dedicated is None:
        dedicated = dedicated_vram_bytes()
        if others is None: others = other_programs_dedicated()
    if not dedicated: return []
    try:
        tb = tensor_bytes(model_shards(model))
        need = gpu_need_bytes(model, cfg, tb)
        meta = metadata(Path(model['path']))
        skip = appended_blocks(meta, meta.get('general.architecture'))
        if cfg.get('mtp') and builtin_mtp(model): skip = set()   # loaded: its experts move first
    except (OSError, ValueError, KeyError, struct.error):
        return []
    dedicated = dedicated * CARVE_USABLE
    if others is not None:
        dedicated -= max(0, others - OTHERS_BASELINE) + OTHERS_GROWTH
    if need is None or need <= dedicated: return []
    ram = total_ram_bytes() if ram is None else ram
    cap = max(0, (ram or 0) - (16 << 30)) if ram else float('inf')
    per_layer = expert_bytes_by_layer(tb, skip)
    moved, out = 0, []
    for layer in sorted(per_layer, reverse=True):
        if need - moved <= dedicated or moved + per_layer[layer] > cap: break
        out.append(layer); moved += per_layer[layer]
    return sorted(out)


# How the runtime says it ran out of device memory: ggml's allocator ("cudaMalloc failed: out of
# memory"), the KV cache and graph reserves ("failed to allocate ... buffer"), and HIP's own name.
OOM_SIGNS = ('out of memory', 'cudamalloc failed', 'hiperroroutofmemory', 'failed to allocate')


def exit_reason(log):
    """Why a load ended, from the tail of its log: ('oom', line) when it ran out of memory, ('error',
    line) for the last line that looks like one, ('exited', '') when the log says nothing."""
    try:
        path = Path(log)
        with path.open('rb') as f:
            f.seek(max(0, path.stat().st_size - 65536))
            tail = f.read().decode('utf-8', 'replace')
    except OSError:
        return 'exited', ''
    lines = [l.strip() for l in reversed(tail.splitlines()) if l.strip()]
    oom = next((l for l in lines if any(s in l.lower() for s in OOM_SIGNS)), None)
    if oom: return 'oom', oom
    err = next((l for l in lines if re.search(r'\berror\b|failed|abort|exception|\bE\b', l, re.I)), None)
    return ('error', err) if err else ('exited', '')


# When Windows' commit (RAM + page file) runs out under a loaded server, a decode step fails with
# "bad allocation" and every answer in flight is stopped with an error; an optional copy - checkpoints
# handed to the disk tier - is skipped instead ("not enough memory"). The chat shows only an answer that ends
# mid-sentence, so status() reports both from the log, and the pages say what happened and what to change.
MEMORY_EVENTS_READ = 64 << 20   # most of a log one status call reads; the rest waits for the next


def memory_events(log):
    """Answers stopped and saves skipped for lack of memory in a server's log, with the wall-clock time of the
    last of each; None when there were none. Log lines carry minutes.seconds.ms since the launch, which the
    log's own name records. The status poll asks every few seconds, so only what the log gained since the last
    call is read (DATA/memory_events.json keeps the place and the counts): reading it whole each time took longer
    and longer as it grew (issue #22). A log that got shorter (the server cuts it at STRIX_LOG_MAX_MB) is read
    again from its start."""
    try:
        path = Path(log)
        size = path.stat().st_size
    except (OSError, TypeError):
        return None
    seen = read_json(DATA/'memory_events.json', {})
    if not isinstance(seen, dict) or seen.get('log') != str(path) or not 0 <= seen.get('offset', -1) <= size:
        seen = {'log': str(path), 'offset': 0, 'events': {'answers_stopped': 0, 'saves_skipped': 0}}
    offset, budget = seen['offset'], MEMORY_EVENTS_READ
    try:
        with path.open('rb') as f:
            f.seek(offset)
            data = f.read(min(size - offset, budget))
    except OSError:
        return None
    # whole lines only: an unfinished last line is read again next time
    end = data.rfind(b'\n') + 1 if len(data) < budget or b'\n' in data else len(data)
    data = data[:end]
    seen['offset'] = offset + end
    out = seen['events']
    if b'bad allocation' in data or b'not enough memory' in data:
        count_memory_events(path, data, out)
    if end: atomic_json(DATA/'memory_events.json', seen)
    return dict(out) if out['answers_stopped'] or out['saves_skipped'] else None


def count_memory_events(path, data, out):
    """add the lines of `data` that report an answer stopped or a save skipped for lack of memory to `out`"""
    m = re.search(r'jan-managed-(\d{8}-\d{6})', path.name)
    start = dt.datetime.strptime(m.group(1), '%Y%m%d-%H%M%S') if m else None

    def when(line):
        t = re.match(r'(\d+)\.(\d{2})\.(\d{3})', line)
        if not (start and t): return None
        return (start + dt.timedelta(minutes=int(t[1]), seconds=int(t[2]), milliseconds=int(t[3]))).isoformat(timespec='seconds')

    for line in data.decode('utf-8', 'replace').splitlines():
        if 'send_error' in line and 'bad allocation' in line:
            out['answers_stopped'] += 1
            out['last_stop'] = when(line)
        elif 'not enough memory' in line:
            out['saves_skipped'] += 1
            out['last_skip'] = when(line)


LOG_KEEP_RUNS = 10          # server runs whose logs are kept (the newest two whatever their size)
LOG_KEEP_BYTES = 4 << 30    # and at most this much in all


def prune_logs(keep=()):
    """Before a server starts: the logs of older runs go, oldest first, past the newest LOG_KEEP_RUNS runs or
    LOG_KEEP_BYTES in all (issue #22: 112.8 GB in 36 hours). A run's console log, its request log and that one's
    later parts go together; the newest two runs and the runs of the paths in `keep` stay whatever their size."""
    d = ROOT/'logs'
    try: names = [p for p in d.iterdir() if p.is_file()]
    except OSError: return
    runs = {}
    for p in names:
        m = re.match(r'(jan-managed-\d{8}-\d{6}-[0-9a-f]{6})\.', p.name)
        if m: runs.setdefault(m.group(1), []).append(p)
    kept = {re.match(r'(jan-managed-\d{8}-\d{6}-[0-9a-f]{6})', Path(k).name).group(1)
            for k in keep if k and re.match(r'jan-managed-\d{8}-\d{6}-[0-9a-f]{6}', Path(k).name)}
    total = 0
    for n, run in enumerate(sorted(runs, reverse=True), 1):     # the names sort by start time
        files = runs[run]
        for f in files:
            try: total += f.stat().st_size
            except OSError: pass
        if n <= 2 or run in kept or (n <= LOG_KEEP_RUNS and total <= LOG_KEEP_BYTES):
            continue
        for f in files:
            try: f.unlink()
            except OSError: pass


def runtime_environment(cfg, model=None):
    # start from a clean slate: a stray LLAMA_*/GGML_*/STRIX_* from a shell would silently change
    # the graph, and an inherited value is never what the profile asked for
    env = {k: v for k, v in os.environ.copy().items()
           if not k.upper().startswith(('LLAMA_', 'GGML_', 'STRIX_', 'GLIM_', 'FORK_', 'NEMO_'))}
    if model and model.get('architecture') in NATIVE_LAYERS:
        if model['architecture'] == 'muse-glimmer' and os.environ.get('GLIM_BLAS') == '0': env['GLIM_BLAS'] = '0'
        if not bundled_rocm(): env['PATH'] = str(ROCM_BIN) + os.pathsep + os.environ.get('PATH', '')
        return env
    env.update({k: str(v) for k, v in HIP_GATES.items()})
    on = cfg.get('qsa', False)
    env.update({k: ('1' if on else '0') for k in HIP_QSA_GATES})
    env['LLAMA_QSA_QUERY_STRIP'] = '512' if on else '0'
    # No *_ENABLE_UNIFIED_MEMORY: up to 0.1.14 this set GGML_HIP_ENABLE_UNIFIED_MEMORY, which nothing reads - ggml
    # checks only GGML_CUDA_ENABLE_UNIFIED_MEMORY, and only for being set (so "0" would turn it on) - and the clean
    # slate above drops both from the inherited environment. Allocations go to the carve, and to shared GPU
    # memory when the display driver puts them there.
    # Q6_K decode twins of the Q8_0 trunk (llama-model.cpp build_decode_twins): batches of <= 8 tokens
    # read 23% fewer trunk bytes; prefill keeps the Q8_0 originals. No UI control - measured
    # prefill-neutral and 4% on decode for 2.9 GB, and at ctx 262144 it can stop a long prompt loading.
    env['LLAMA_TRUNK_DECODE_Q6K'] = '1' if cfg.get('trunk_decode_q6k', False) else '0'
    # the server's prompt cache gets a disk tier (see DEFAULTS); the directory lives with the settings
    if cfg.get('prompt_cache_disk', False):
        env['STRIX_PROMPT_CACHE_DIR'] = str(DATA / 'prompt-cache')
        env['STRIX_PROMPT_CACHE_MIB'] = str(cfg.get('prompt_cache_disk_mib') or PROMPT_CACHE_DISK_MIB)
        env['STRIX_PROMPT_CACHE_BLOCK'] = str(PROMPT_CACHE_BLOCK_TOKENS)
    # A draft pays for itself on one conversation, less on several at once: each drafted token is verified, and
    # in this mixture of experts a verified token reads ~10 more experts' weights, which conversations decoding
    # together cannot share. So the server drafts draft_max tokens for one generating slot, at most 2 for two to
    # four, none from five on (STRIX_SPEC_DRAFT_BY_SLOTS). Measured 2026-09-26, tok/s summed: four conversations
    # 55.7 without drafts -> 62.6 with 2 at ~4K tokens each, 50.6 -> 56.1 at ~20K; six 64.4 without, 60.7 with 2;
    # eight 70.7 without, 64.0 with 2 (greedy). Before 0.2.3's small-batch router and expert kernels four had been
    # better without.
    if cfg.get('mtp') and cfg.get('parallel', 1) > 1:
        dm = draft_limit(cfg)
        env['STRIX_SPEC_DRAFT_BY_SLOTS'] = ','.join(str(x) for x in (dm, min(dm, 2), min(dm, 2), min(dm, 2), 0))
    # A request that samples (temperature above 0) has its drafts drawn and verified by speculative sampling since 0.4.1
    # and accepted less often than a greedy one's - at temperature 0.7 on prose ~67% at the first position, ~86% greedy -
    # so a draft position pays less, and it has its own table, also with one slot (STRIX_SPEC_DRAFT_BY_SLOTS_SAMPLED).
    # Measured 2026-10-01 on Chinese prose at Jan's sampling (temperature 0.7, top_k 20, top_p 0.8), tok/s summed:
    # one conversation 36.3 with 2 drafts against 35.5 with 3 (three seed sets); two 55.6 with 2, 54.6 with 1; three
    # 67.6 with 1 against 63.5 with 2; four 77.0 with 1 against 71.2 with 2 and 70.7 without; six 87.0 with 1 against
    # 89.2 without. With draft_min 0 (2026-10-12, eight real tasks) one sampled conversation drafts draft_max: 50.3 tok/s
    # with 3, 48.0 with 4, 46.4 as before (2, or 3 by issue #18's choice, at 0.3). For two and more the server measures
    # the draft lengths itself (STRIX_SPEC_ADAPT) and the table is where it starts.
    if cfg.get('mtp'):
        dm = draft_limit(cfg)
        env['STRIX_SPEC_DRAFT_BY_SLOTS_SAMPLED'] = ','.join(str(x) for x in (dm, min(dm, 2), min(dm, 1), min(dm, 1), 0))
        env['STRIX_SPEC_DRAFT_CAP'] = str(int(cfg['draft_max']))
    # Several conversations decoding together: from seven tokens a step the routed experts leave the vector kernel's
    # single pass - for chunks of it up to 16 tokens since 0.2.3, for the tiled kernel past that, which dequantizes an
    # expert once for all its tokens (eight conversations +6% summed, measured before the chunks). Not with one slot,
    # where the limit stays upstream's and the results stay those of earlier versions.
    if cfg.get('parallel', 1) > 1:
        env['STRIX_MOE_VEC_MAX'] = '6'
    # The draft context reserves a dense mask over the whole KV pool for its ubatch, ~4.8 KiB a cell at the 2048 above:
    # 2.4 GB at 512K cells, and at 768K the load died on the draft's 3.9 GB compute buffer with the target already in
    # (a user's log, 2026-09-26). Past 512K cells the draft takes a smaller ubatch, so its reserve stays at the 512K
    # figure; only the draft's share of a prefill (its one layer) runs in more, smaller passes.
    if cfg.get('mtp'):
        env['STRIX_SPEC_DRAFT_UBATCH'] = str(draft_ubatch(kv_pool_cells(cfg)))
    if not bundled_rocm():
        env['PATH'] = str(ROCM_BIN) + os.pathsep + os.environ.get('PATH', '')
    return env


def api_model_name(model):
    """The name /v1/models lists for the loaded model, the one API clients send as "model": the file's name without
    the shard suffix, e.g. Qwen3.8-Flash-Next-UD-IQ4_XS. Without --alias llama-server lists the full path. With one
    model loaded it answers whatever name a request carries, but some clients check the name against that list
    first (issue #9). --alias splits its value at commas."""
    return re.sub(r'(-\d{5}-of-\d{5})?\.gguf$', '', Path(model['path']).name, flags=re.I).replace(',', '_')


def thinking_efforts(model):
    if family_of(model) == GLIMMER_FAMILY: return {level: level for level in GLIMMER_EFFORTS}
    if family_of(model) == NEMO_FAMILY: return {'low': 'low', 'high': 'high', 'max': 'max'}
    if family_of(model) == QWEN4_FAMILY: return {'off': None, 'low': 'low', 'high': 'high', 'xhigh': 'xhigh'}
    return THINKING


def argv(model, cfg, net=None):
    glimmer = model.get('architecture') == 'muse-glimmer'
    if glimmer: cfg = dict(cfg, batch=GLIMMER_BATCH, ubatch=GLIMMER_BATCH)
    if model.get('architecture') == 'nemochonk':
        if NEMO_PROFILE.get('enabled') is not True: fail('model_unlisted')
        if cfg.get('mtp') and not builtin_mtp(model): fail('mtp_architecture')
        if cfg.get('thinking') not in thinking_efforts(model): fail('thinking_level', levels=', '.join(thinking_efforts(model)))
    net = net or network()
    pool = kv_pool_cells(cfg)
    args = [str(selected_runtime(cfg)), '-m', model['path'], '-ngl', str(cfg['gpu_layers']), '-c', str(pool),
            '-b', str(cfg['batch']), '-ub', str(cfg['ubatch']), '-t', str(cfg['threads']), '--poll', '0',
            '--fit', 'off', '-np', str(cfg.get('parallel', 1)), '-fa', cfg['flash_attention'], '-ctk', cfg['kv'], '-ctv', cfg['kv'], '--jinja',
            '--host', net['host'], '--port', str(net['port']), '--alias', api_model_name(model)]
    if net['api_key']:
        # every endpoint but /health then wants it: the manager's own requests and the app's chat send it
        args += ['--api-key', net['api_key']]
    if model.get('architecture') in NATIVE_LAYERS:
        args += ['--offline', '--no-ui', '--reasoning-effort', thinking_efforts(model)[cfg['thinking']], '--temp', '1',
                 '--top-p', '0.95' if glimmer else '1', '--top-k', '64' if glimmer else '0', '--min-p', '0' if glimmer else '0.005']
        if cfg.get('vision'):
            args += ['--mmproj', str(mmproj_path(cfg, model))]
            if cfg.get('image_min_tokens'): args += ['--image-min-tokens', str(cfg['image_min_tokens'])]
        else:
            args += ['--no-mmproj']
        if not cfg['mtp']: return args + ['--spec-type', 'none']
        if glimmer:
            args += ['--spec-type', 'draft-dflash', '--spec-draft-model', cfg['draft'], '--spec-draft-ngl', str(cfg['gpu_layers'])]
        else:
            args += ['--spec-type', 'draft-mtp', '--spec-draft-p-min', str(cfg['draft_min'])]
        return args + ['--spec-draft-n-max', str(cfg['draft_max'])]
    if cfg.get('parallel', 1) > 1:
        # without it the pool is split evenly and each slot would see context/parallel tokens; -kvu keeps one
        # shared pool so a single conversation can still use the whole context when the others are idle
        args += ['-kvu']
        if pool > cfg['context']:
            # a pool larger than one conversation (kv_pool): each conversation is still capped at the context
            args += ['--kv-unified-per-slot', str(cfg['context'])]
    think = cfg['thinking'] if not isinstance(cfg['thinking'], bool) else ('high' if cfg['thinking'] else 'off')
    # --reasoning / --reasoning-effort (issue #15): what --chat-template-kwargs '{"enable_thinking":...}' used to set,
    # without upstream's deprecation warning. They set the same template kwargs, and a request's own
    # chat_template_kwargs or reasoning_effort still override them.
    reasoning = (['--reasoning', 'off'] if think == 'off'
                 else ['--reasoning', 'on', '--reasoning-effort', thinking_efforts(model)[think]])
    # --no-cache-idle-slots: upstream saves AND clears every idle slot on each new task when the KV is unified
    # (-kvu, i.e. more than one slot), so talking to A, then B, then A read A back from disk and wrote B out,
    # ~6 s a switch for long conversations, although the cells were already allocated. Without it they stay
    # in their slots until the pool is actually full, and the disk tier, when it is on, writes their rows as they
    # are computed and their state when they leave.
    args += ['--cache-prompt', '--cache-ram', str(PROMPT_CACHE_RAM_MIB), '--no-cache-idle-slots',
             '--ctx-checkpoints', str(CTX_CHECKPOINTS), '--checkpoint-min-step', str(CHECKPOINT_MIN_STEP)] + reasoning
    if cfg.get('vision', False):
        args += ['--mmproj', str(mmproj_path(cfg, model))]
        if cfg.get('image_min_tokens'):
            args += ['--image-min-tokens', str(cfg['image_min_tokens'])]
    host = host_expert_layers(model, cfg)
    if host:
        args += ['-ot', r'blk\.(%s)\.ffn_(gate|up|down)_exps\.weight=ROCm_Host' % '|'.join(map(str, host))]
    # this runtime reads the per-layer embedding table itself with offset I/O, so it must not be
    # pinned to CPU memory. A model whose direct-read load stopped making progress on this PC loads through mmap
    # instead (issue #29: load_stalled / loader.json)
    if loader_of(model) == 'mmap':
        args += ['--load-mode', 'mmap', '--lazy-mode', 'on']
    else:
        args += ['--load-mode', 'none', '--lazy-mode', 'on-direct']
    spec_types = []
    if cfg.get('ngram_spec', False):
        spec_types.append('ngram-mod')
        # Bound recurrent rollback storage separately from the MTP draft length.
        args += ['--spec-ngram-mod-n-match', '24', '--spec-ngram-mod-n-min', '4', '--spec-ngram-mod-n-max', '8']
    if cfg['mtp']:
        spec_types.append('draft-mtp')
        # a model with its own MTP block drafts from it, the draft context on the model's weights (no -md)
        if model['architecture'] == 'qwen4exp' or not builtin_mtp(model):
            args += ['-md', cfg['draft'], '-ngld', str(cfg['gpu_layers'])]
        args += ['--spec-draft-n-max', str(draft_limit(cfg)), '--spec-draft-p-min', str(cfg['draft_min'])]
    if spec_types: args += ['--spec-type', ','.join(spec_types)]
    return args


def masked(args):
    """A command with the API key's value replaced, for what is kept and shown: process.json, the Logs page."""
    return [('***' if i and args[i - 1] == '--api-key' else a) for i, a in enumerate(args)]


def masked_command(cmd):
    return re.sub(r'(--api-key\s+)(?:"[^"]*"|\S+)', r'\g<1>***', cmd)


class _MemoryStatus(ctypes.Structure):
    _fields_ = [('dwLength', wintypes.DWORD), ('dwMemoryLoad', wintypes.DWORD)] + \
               [(name, ctypes.c_ulonglong) for name in ('ullTotalPhys', 'ullAvailPhys', 'ullTotalPageFile', 'ullAvailPageFile',
                                                         'ullTotalVirtual', 'ullAvailVirtual', 'ullAvailExtendedVirtual')]


def commit_bytes():
    """Windows' commit limit (RAM + page file) and what is left of it, or None where it cannot be read.

    On this machine the GPU's large allocations count against it one for one - the weights, the target's K/V,
    the compute buffers - and so do the context checkpoints a long conversation keeps in RAM (~113 MiB every
    ~8K tokens, up to 32 a slot). When it runs out, whatever allocates next fails and the server reports
    "bad allocation", however much GPU memory is free (docs/measuring.md)."""
    if os.name != 'nt': return None
    ms = _MemoryStatus(); ms.dwLength = ctypes.sizeof(ms)
    if not ctypes.WinDLL('kernel32').GlobalMemoryStatusEx(ctypes.byref(ms)): return None
    return ms.ullTotalPageFile, ms.ullAvailPageFile


def process_identity(pid, terminate=False, expected=None, exe_name='llama-server.exe'):
    """Hold the same process handle while checking identity and terminating it."""
    if os.name != 'nt': fail('windows_only')
    k = ctypes.WinDLL('kernel32', use_last_error=True)
    k.OpenProcess.argtypes = [wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
    k.OpenProcess.restype = wintypes.HANDLE
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    k.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE,wintypes.DWORD,wintypes.LPWSTR,ctypes.POINTER(wintypes.DWORD)]
    k.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)]*4
    k.TerminateProcess.argtypes = [wintypes.HANDLE,wintypes.UINT]
    k.WaitForSingleObject.argtypes = [wintypes.HANDLE,wintypes.DWORD]
    handle = k.OpenProcess(0x1000 | 0x100000 | (1 if terminate else 0), False, int(pid))
    if not handle:
        if ctypes.get_last_error() == 87:
            return None
        raise HostError('owner_unknown')
    try:
        if k.WaitForSingleObject(handle,0)==0:
            return None
        buf, size = ctypes.create_unicode_buffer(32768), wintypes.DWORD(32768)
        if not k.QueryFullProcessImageNameW(handle,0,buf,ctypes.byref(size)): raise HostError('owner_unknown')
        times = [wintypes.FILETIME() for _ in range(4)]
        if not k.GetProcessTimes(handle,*[ctypes.byref(t) for t in times]): raise HostError('owner_unknown')
        birth = times[0].dwHighDateTime << 32 | times[0].dwLowDateTime
        result = {'pid':int(pid), 'exe':str(Path(buf.value).resolve()), 'birth':birth}
        if terminate:
            # the identity (pid, executable, birth time) is what was adopted or started; that it
            # matches, and that it is a llama-server at all, is the check - so a server another
            # copy of this manager started can be unloaded too, and nothing else ever is
            if result != expected or Path(result['exe']).name.lower() != exe_name:
                fail('identity_changed')
            if not k.TerminateProcess(handle,0): fail('stop_failed')
            if k.WaitForSingleObject(handle,10000) != 0: raise HostError('stop_timeout')
        return result
    finally: k.CloseHandle(handle)


def listening(s):
    """The address and API key of the server state() found, as its launch or adoption recorded them: the manager's
    own requests go there, and the pages show it, until it stops - a network setting saved meanwhile applies to the
    next load. A server an earlier version started has only its command line, which named the port, and no key.
    Without a server, the next load's: network()."""
    if not s.get('identity'):
        return network()
    cmd = s.get('command') or ''
    port, host = s.get('port'), s.get('host')
    if type(port) is not int:
        found = re.search(r'--port\s+(\d+)', cmd)
        port = int(found.group(1)) if found else network()['port']
    if not isinstance(host, str):
        found = re.search(r'--host\s+(\S+)', cmd)
        host = found.group(1) if found else LOOPBACK
    return {'host': host, 'port': port, 'api_key': s.get('api_key') or ''}


def base_url(server):
    # a server on 0.0.0.0 listens on loopback too, and this PC reaches it there
    return f'http://{LOOPBACK if server["host"] == ANY_ADDRESS else server["host"]}:{server["port"]}'


def auth_headers(server):
    # with a key, llama-server answers only /health without it
    return {'Authorization': 'Bearer ' + server['api_key']} if server.get('api_key') else {}


def public(s):
    """A process record without the API key it keeps for the manager's own requests: what status() and start hand
    to the pages, which never get the key that way."""
    return {k: v for k, v in s.items() if k not in ('api_key','admin_token','owner','launch_id')}


def listener_matches(record):
    """Match the IPv4 listening socket and the full launch identity before attaching credentials."""
    ident = record.get('identity') or {}
    if not ident or type(record.get('port')) is not int:
        return False
    size = wintypes.DWORD()
    table = ctypes.windll.iphlpapi.GetExtendedTcpTable
    if table(None,ctypes.byref(size),False,socket.AF_INET,3,0) != 122:
        return False
    buf = ctypes.create_string_buffer(size.value)
    if table(buf,ctypes.byref(size),False,socket.AF_INET,3,0) != 0:
        return False
    count, = struct.unpack_from('<I',buf)
    for i in range(count):
        state,addr,port,_,_,pid = struct.unpack_from('<6I',buf,4+24*i)
        if (state == 2 and pid == ident['pid'] and socket.ntohs(port & 65535) == record['port']
                and socket.inet_ntoa(struct.pack('<I',addr)) in (ANY_ADDRESS,record.get('host',LOOPBACK))):
            return process_identity(pid) == ident
    return False


def can_poll(record):
    return (record.get('adopted') is False and isinstance(record.get('api_key'),str)
            and record['api_key'] != '***' and listener_matches(record))


def lan_addresses():
    """This PC's IPv4 addresses other devices may reach it at, best effort: the one the default route leaves by
    first, then the others its name resolves to, without loopback and link-local (169.254.x) ones. The UDP connect
    sends nothing; it only picks the route."""
    found = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(('192.0.2.1', 9))   # TEST-NET-1 (RFC 5737): reserved, never routed anywhere real
            found.append(probe.getsockname()[0])
    except OSError: pass
    try: found += [info[4][0] for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)]
    except OSError: pass
    return [a for a in dict.fromkeys(found) if isinstance(a, str) and not a.startswith(('127.', '169.254.', '0.'))]


def lan_endpoints(server):
    """The endpoints other devices use for a server bound to server['host']: one per lan_addresses() for 0.0.0.0,
    the address itself for another one, none for loopback."""
    try:
        if ipaddress.IPv4Address(server['host']).is_loopback: return []
    except ValueError:
        return []
    addresses = lan_addresses() if server['host'] == ANY_ADDRESS else [server['host']]
    return [f'http://{a}:{server["port"]}/v1' for a in addresses]


def network_view(s=None):
    """Configuration › Network: settings.json's values (`saved`, what the page edits and save_network takes); those
    in effect for the next load, RULITH_* applied, and which fields a variable forces; this PC's addresses, for the
    endpoints other devices use; and in `server` the endpoint and key a client of this PC uses now - the running
    server's, else the next load's - which the app's chat follows. The one answer that carries a key."""
    s = state() if s is None else s
    net, srv = network(), listening(s)
    return {'saved': saved_network(), **{k: net[k] for k in ('port', 'lan', 'host', 'api_key', 'forced')},
            'addresses': lan_addresses(), 'server': {'endpoint': base_url(srv) + '/v1', 'api_key': srv['api_key']}}


def apply_live(s, m, cfg):
    """A saved profile that differs from the running server's only in the draft length, within the limit the server
    started with, goes to the server (POST /strix/spec) and the record of what runs: True. Anything else waits for a
    reload: False."""
    run = s.get('profile') or {}
    if m.get('architecture') in NATIVE_LAYERS: return False
    if not s.get('identity') or s.get('model_id') != m['id'] or not run.get('mtp') or not cfg.get('mtp'): return False
    if not can_poll(s): return False
    changed = {k for k in set(cfg) | set(run) if cfg.get(k) != run.get(k)}
    if changed != {'draft_max'} or int(cfg['draft_max']) > draft_limit(run): return False
    try:
        srv = listening(s)
        req = urllib.request.Request(base_url(srv) + '/strix/spec', data=json.dumps({'draft_max': int(cfg['draft_max'])}).encode(),
                                     method='POST', headers={'Content-Type': 'application/json', **auth_headers(srv)})
        with HTTP.open(req, timeout=10) as res: res.read()
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return False
    s['profile'] = {**run, 'draft_max': int(cfg['draft_max'])}
    atomic_json(DATA / 'process.json', s)
    return True


def discover():
    """Enumerate candidate servers without reading any process command line."""
    class Entry(ctypes.Structure):
        _fields_=[('size',wintypes.DWORD),('usage',wintypes.DWORD),('pid',wintypes.DWORD),
                  ('heap',ctypes.c_size_t),('module',wintypes.DWORD),('threads',wintypes.DWORD),
                  ('parent',wintypes.DWORD),('priority',wintypes.LONG),('flags',wintypes.DWORD),
                  ('exe',wintypes.WCHAR*260)]
    k=ctypes.WinDLL('kernel32',use_last_error=True)
    k.CreateToolhelp32Snapshot.restype=wintypes.HANDLE
    snapshot=wintypes.HANDLE(k.CreateToolhelp32Snapshot(2,0))
    if snapshot.value==wintypes.HANDLE(-1).value: raise HostError('owner_unknown')
    try:
        row=Entry()
        row.size=ctypes.sizeof(row)
        present=k.Process32FirstW(snapshot,ctypes.byref(row))
        result=[]
        while present:
            if row.exe.lower()=='llama-server.exe':
                try:
                    ident=process_identity(row.pid)
                except HostError:
                    result.append({'ProcessId':row.pid,'ExecutablePath':None})
                else:
                    if ident:
                        result.append({'ProcessId':row.pid,'ExecutablePath':ident['exe']})
            present=k.Process32NextW(snapshot,ctypes.byref(row))
        if ctypes.get_last_error()!=18: raise HostError('owner_unknown')
        return result
    finally:
        k.CloseHandle(snapshot)


def state():
    saved = read_json(DATA / 'process.json', {})
    ident = saved.get('identity')
    if ident and managed_runtime(ident.get('exe')) and process_identity(ident['pid']) == ident: return saved
    if ident and saved.get('adopted') is False and saved.get('log'):
        # A process this manager started is gone without a stop. Record why, once, so the page can
        # say what happened instead of silently going back to "not loaded".
        reason, line = exit_reason(saved['log'])
        saved = {'last_log': saved['log'], 'exited': dict(reason=reason, line=line, model_id=saved.get('model_id'),
                 profile=saved.get('profile'), log=saved['log'])}
        atomic_json(DATA / 'process.json', saved)
        return saved
    # Discovery reports other processes to the coordinator without importing their command lines.
    result = {'last_log':saved.get('log', saved.get('last_log',''))}
    if saved.get('exited'): result['exited'] = saved['exited']
    return result


def http_json(path, server):
    """GET one of the server's JSON endpoints at `server` (listening(), network()), with its key."""
    req = urllib.request.Request(base_url(server) + path, headers=auth_headers(server))
    with HTTP.open(req, timeout=1.5) as res: return json.load(res)


def status():
    s = state()
    # the endpoint is the running server's, else the one the next load takes; never the key, only whether there is one
    srv = listening(s)
    result = {**public(s), 'status':'stopped', 'endpoint':base_url(srv)+'/v1', 'api_key_set':bool(srv['api_key']),
              'runtime':s.get('identity', {}).get('exe', str(RUNTIME)),
              'runtime_available': runtime_available(), 'runtime_info': runtime_info(),
              'dedicated_vram': dedicated_vram_bytes()}
    lan = lan_endpoints(srv)
    if lan: result['lan_endpoints'] = lan
    e = s.get('exited') or {}
    if e.get('reason') in ('oom', 'error'):
        # a plain exit with nothing in the log is not reported: the app closing takes the server
        # with it, and "the last load failed" would be the wrong thing to say about that
        result['failure'] = e.get('line') or FAILURES[e['reason']]
        # the code only when the text is ours to translate, not a line quoted from the log
        result['failure_code'] = None if e.get('line') else e['reason']
    if s.get('identity'):
        result['status']='loading'
        result['model_name'] = next((x.get('name') for x in catalog()['models'] if x.get('path') == s.get('model_path')), None) or Path(s.get('model_path', '')).stem
        # a network setting saved while it runs applies when it loads again; the pages say so meanwhile
        net = network()
        result['network_pending'] = (srv['host'], srv['port'], srv['api_key']) != (net['host'], net['port'], net['api_key'])
        if not can_poll(s):
            result.update(failure='Live server credentials or listener identity unavailable.',failure_code='status_unavailable')
            return result
        try:
            if http_json('/health', srv).get('status')=='ok':
                result['status']='ready'
                models=http_json('/v1/models', srv)['data']
                result['served_models']=models
        except Exception: pass
        # a loaded server with little commit left fails its next allocation with "bad allocation"; say so
        # while there is still time to shrink the pool or enlarge the page file
        commit = commit_bytes()
        if commit and result['status'] == 'ready':
            result['commit_limit'], result['commit_available'] = commit
            result['commit_low'] = commit[1] < COMMIT_LOW_BYTES
        events = memory_events(s.get('log'))
        if events:
            result['memory_events'] = events
        if result['status'] == 'ready' and note_gpu_use(s):
            result['replacement_needed'] = 'placement'
    return result


def slots():
    """What each of the running server's slots is doing, for the Logs page: from llama-server's /slots, which
    answers with counters only (no prompt text unless LLAMA_SERVER_SLOTS_DEBUG is set), and the requests waiting in its
    queue. A server busy with a large batch answers late; None then, and the page keeps what it showed."""
    s = state()
    if not s.get('identity'):
        return {'slots': []}
    if not can_poll(s):
        return {'slots':None}
    srv = listening(s)
    try:
        with HTTP.open(urllib.request.Request(base_url(srv) + '/slots', headers=auth_headers(srv)), timeout=2) as res:
            data = json.load(res)
            # requests waiting for a slot or for room in the KV pool (since 0.3.3; older runtimes do not say)
            waiting = int(res.headers.get('X-Strix-Waiting') or 0)
    except Exception:
        return {'slots': None}
    out = []
    for x in data if isinstance(data, list) else []:
        nt = (x.get('next_token') or [{}])[0]
        out.append({'id': x.get('id'), 'active': bool(x.get('is_processing')), 'task': x.get('id_task'),
                    'context': x.get('n_prompt_tokens', 0), 'prompt_processed': x.get('n_prompt_tokens_processed', 0),
                    'prompt_cached': x.get('n_prompt_tokens_cache', 0), 'generated': nt.get('n_decoded', 0)})
    return {'slots': out, 'waiting': waiting}


def logs(offset=0):
    s = state()
    path = Path(s.get('log') or s.get('last_log') or ROOT/'logs'/'not-started.log')
    if not path.resolve().is_relative_to((ROOT/'logs').resolve()): fail('log_path')
    if not path.exists(): return {'text':'','offset':0,'file':str(path),'reset':False}
    size = path.stat().st_size
    offset = max(0,int(offset))
    reset = offset > size
    if reset: offset=0
    if offset == 0: offset=max(0,size-65536)
    with path.open('rb') as f:
        f.seek(offset)
        b=f.read(65536)
        # Do not split a UTF-8 sequence across polling boundaries.
        tail=0
        for n in range(0,4):
            try: text=b[:len(b)-n if n else None].decode('utf-8'); tail=n; break
            except UnicodeDecodeError:
                if n==3: text=b.decode('utf-8','replace')
        return {'text':text,'offset':offset+len(b)-tail,'file':str(path),'reset':reset}


def profile_gpu_budget(model, cfg):
    """Full-offload planning figure for the saved profile, including placement headroom."""
    if family_of(model) not in (QWEN4_FAMILY, NEMO_FAMILY, GLIMMER_FAMILY): return None
    try:
        return round(gpu_need_bytes(model, cfg, tensor_bytes(model_shards(model))))
    except (OSError, ValueError, KeyError, TypeError, IndexError, struct.error):
        return None


def context_plan(model, cfg):
    """Offer only contexts that fit the same placement budget used for launch."""
    carve = dedicated_vram_bytes()
    room = carve * CARVE_USABLE - OTHERS_GROWTH if carve else None
    plan = {'contexts': [], 'gpu_budget': None}
    if not carve: plan.update(error='fit_unknown', params={})
    if carve and family_of(model) == NEMO_FAMILY and carve < 64 << 30:
        plan.update(contexts=[], error='nano_carve', params={'carve': round(carve / (1 << 30), 1)})
    try:
        tensors = tensor_bytes(model_shards(model))
        need = round(gpu_need_bytes(model, cfg, tensors))
        plan['gpu_budget'] = need
        if not room or plan.get('error'): return plan
        sizes = {512 << power for power in range(12)} | {cfg['context']}
        maximum = min(model.get('context') or KV_POOL_MAX, cfg['kv_pool'] or KV_POOL_MAX, KV_POOL_MAX)
        plan['contexts'] = [size for size in sorted(sizes) if size <= maximum
                            and gpu_need_bytes(model, dict(cfg, context=size), tensors) <= room]
        if need > room:
            plan.update(error='profile_too_large', params={'need': round(need / (1 << 30), 2), 'room': round(room / (1 << 30), 2)})
    except (OSError, ValueError, KeyError, TypeError, IndexError, struct.error):
        if not plan.get('error'): plan.update(error='fit_unknown', params={})
    return plan


def gpu_share_estimate(m, cfg):
    """{key, est}: the estimate of what this load puts on the GPU (experts in system memory left out), to set against
    what it takes once it runs (note_gpu_use). None when there is no estimate for the model, or the driver places the
    overflow: the carve is full then by design, and nothing is learnt about the app's placement."""
    if os.environ.get('STRIX_HOST_EXPERTS') == '0' or cfg.get('host_experts') is False: return None
    try:
        tb = tensor_bytes(model_shards(m))
        raw = gpu_need_raw(m, cfg, tb)
        if raw is None: return None
        host = set(host_expert_layers(m, cfg))
        moved = sum(v for layer, v in expert_bytes_by_layer(tb).items() if layer in host)
        return {'key': mem_key(m, cfg), 'est': raw - moved, 'host_layers': len(host)}
    except (OSError, ValueError, KeyError, struct.error):
        return None


def note_gpu_use(s):
    """While a load runs: its dedicated GPU memory against the estimate, the peak kept in placement.json for the next
    load with these settings. True when the load fills the carve already as it becomes ready - replace it once."""
    mem = s.get('mem')
    if not isinstance(mem, dict) or 'est' not in mem: return False
    u = gpu_dedicated_usage()
    if not u or not u[1]: return False
    adapter, server = u
    err = server - mem['est']
    rec = read_json(DATA / 'placement.json', {})
    old = rec.get(mem['key']) if isinstance(rec.get(mem['key']), dict) else None
    if old is None or err > old.get('error', err) + 128 * MIB:
        rec[mem['key']] = {'error': err if old is None else max(err, old['error']), 'peak': server,
                           'host_layers': mem.get('host_layers'), 'at': dt.datetime.now().astimezone().isoformat()}
        try: atomic_json(DATA / 'placement.json', rec)
        except OSError: pass
    carve = dedicated_vram_bytes()
    try: age = (dt.datetime.now().astimezone() - dt.datetime.fromisoformat(s.get('started_at'))).total_seconds()
    except (TypeError, ValueError): age = 1e9
    return bool(carve) and adapter >= carve - OVERFULL_SLACK and not s.get('replaced') and age < 300


# issue #29: a direct-read load that stops making progress (no log line for this long; the runtime writes one every
# 10 s while it reads weights) is started again through mmap, and that model keeps the mmap loader on this PC
LOAD_STALL_S = 240
LOAD_BEAT = b'loading weights: '


def loader_of(model):
    """'mmap' for a model whose direct-read load stopped on this PC (DATA/loader.json), else 'direct'"""
    if isinstance(model, dict) and model.get('architecture') in NATIVE_LAYERS: return 'native'
    try:
        data = json.loads((DATA/'loader.json').read_text(encoding='utf-8'))
    except Exception:
        return 'direct'
    key = str(model.get('id') or model.get('path') or '') if isinstance(model, dict) else str(model)
    return 'mmap' if data.get(key) == 'mmap' else 'direct'


def remember_loader(model, loader):
    try:
        data = json.loads((DATA/'loader.json').read_text(encoding='utf-8'))
    except Exception:
        data = {}
    data[str(model.get('id') or model.get('path') or '')] = loader
    atomic_json(DATA/'loader.json', data)


def load_stalled(s):
    """the running load reads weights (its log says so) and its log has not grown for LOAD_STALL_S"""
    try:
        log = Path(s.get('log') or '')
        st = log.stat()
        if time.time() - st.st_mtime < LOAD_STALL_S:
            return False
        with log.open('rb') as f:
            f.seek(max(0, st.st_size - 65536))
            tail = f.read()
        return LOAD_BEAT in tail.rstrip(b' \t\r\n.').rsplit(b'\n',1)[-1]
    except Exception:
        return False


def launch(m, cfg, context=None):
    """Start the runtime for model m with the already validated profile cfg: check the port, write
    the log banner, record the process identity."""
    net = network()
    # Binding checks the port without sending credentials to an unknown listener.
    # Check port before allocating model memory; do not stop unrelated engines. A server on 0.0.0.0
    # also answers on loopback, where the manager and the chat reach it, so both must be free.
    for host in (net['host'], LOOPBACK) if net['host'] == ANY_ADDRESS else (net['host'],):
        with socket.socket() as sock:
            try: sock.bind((host, net['port']))
            except OSError as e:
                # RULITH_HOST naming an address this PC does not have (WSAEADDRNOTAVAIL) is not a busy port
                if e.errno in (errno.EADDRNOTAVAIL, 10049): fail('host_unavailable', host=host)
                fail('port_busy', port=net['port'])
    runtime = selected_runtime(cfg)
    if not runtime.is_file() or not (runtime.parent/'ggml-hip.dll').is_file():
        fail('runtime_missing', name=runtime.parent.name)
    prior = state()
    prune_logs(keep=(prior.get('log'), prior.get('last_log')))
    log=ROOT/'logs'/('jan-managed-'+dt.datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6]+'.log')
    log.parent.mkdir(exist_ok=True)
    command=argv(m,cfg,net)
    env=runtime_environment(cfg,m)
    admin = os.urandom(32).hex()
    env['RULITH_LAUNCH_ADMIN'] = admin
    # the server's request log beside its console log: every request as received, the raw output and the parsed tool
    # calls, for debugging (STRIX_REQUEST_LOG, since 0.5.2; repeated long parts are written once per file).
    # RULITH_REQUEST_LOG=0 in the environment turns it off
    if os.environ.get('RULITH_REQUEST_LOG') != '0':
        env['STRIX_REQUEST_LOG']=str(log.with_suffix('.requests.jsonl'))
        env['STRIX_REQUEST_LOG_KEEP']='2'
    # a server left running for days (issue #22): its console log is cut back to the end of the load past 1 GB, its
    # request log keeps its newest two 1 GB files; RULITH_LOG_MAX_MB=0 turns the console cut off
    env['STRIX_LOG_MAX_MB']=os.environ.get('RULITH_LOG_MAX_MB', '1024')
    banner = (f'[Rulith] runtime={runtime.parent.name}; architecture={m["architecture"]}; '
              f'draft={command[command.index("--spec-type") + 1]}; vision={cfg["vision"]}; listen={net["host"]}:{net["port"]}\n'
              if m.get('architecture') in NATIVE_LAYERS else
              f'[strixllama] runtime={runtime.parent.name} (HIP/ROCm); LLAMA_MMB_HC16={env["LLAMA_MMB_HC16"]} '
              f'(must stay 0 on Windows); gates={sum(1 for k in env if k.startswith("LLAMA_"))}; '
              f'QSA={"on" if cfg["qsa"] else "off"} (this runtime has no context threshold); '
              f'MTP={"on" if cfg["mtp"] else "off"}'
              f'{f" (draft ubatch capped to {env['STRIX_SPEC_DRAFT_UBATCH']})" if cfg["mtp"] else ""}; '
              f'n-gram draft={"on (match=24, min=4, max=8)" if cfg["ngram_spec"] else "off"}; '
              f'vision={"on" if cfg["vision"] else "off"}; '
              f'PLE reader={"mmap (a direct-read load stopped here before)" if loader_of(m) == "mmap" else "on-direct"}; rocm={"bundled beside the server" if bundled_rocm() else ROCM_BIN}; '
              f'listen={net["host"]}:{net["port"]}{" (API key required)" if net["api_key"] else ""}\n')
    with log.open('wb') as f:
        f.write(banner.encode('utf-8'))
        f.flush()
        proc=subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env=env,creationflags=HIDDEN,cwd=ROOT)
    ident=process_identity(proc.pid)
    if not ident: fail('launch_failed')
    # the address and key it listens with stay recorded while it runs, for the manager's own requests: a network
    # setting saved meanwhile is for the next load. The key itself only here, never in the command kept and shown.
    saved=dict(identity=ident,model_id=m['id'],model_path=m['path'],log=str(log),command=subprocess.list2cmdline(masked(command)),profile=cfg,
               loader=loader_of(m),architecture=m.get('architecture'),
               started_at=dt.datetime.now().astimezone().isoformat(),adopted=False,
               runtime_env={k:v for k,v in env.items() if k.startswith(('LLAMA_','GGML_','STRIX_'))},
               host=net['host'],port=net['port'],api_key=net['api_key'],mem=gpu_share_estimate(m,cfg))
    if context:
        saved.update(owner=context['owner'],launch_id=context.get('launch_id') or str(uuid.uuid4()),admin_token=admin)
    atomic_json(DATA/'process.json',saved)
    return public(saved)

# ---- model downloads (tools/downloader.py; tmp/downloads/DESIGN.md) ----

DL_KEEP_JOBS = 20


def _dl():
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path: sys.path.insert(0, here)
    import downloader
    return downloader


def dl_fail(e):
    """a downloader error as the manager's coded error"""
    code = 'dl_' + e.code
    if code not in ERRORS: code = 'dl_failed'
    params = dict(e.params)
    for k in ('reason', 'host', 'repo', 'status', 'name'): params.setdefault(k, '')
    fail(code, **params)


def dl_jobs_dir():
    return DATA / 'downloads'


def dl_find(names):
    """name -> [(path, size)] of files with these names in the model folders"""
    found = {}
    for root in settings()['roots']:
        for parent, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = [d for d in dirs if not d.startswith('.') and not Path(parent, d).is_symlink()]
            for name in files:
                if name in names:
                    p = Path(parent, name)
                    try: found.setdefault(name, []).append((str(p), p.stat().st_size))
                    except OSError: pass
    return found


def dl_fits(size, repo=''):
    """whether a model of this many bytes can load here at all: the carve plus what Windows has, less ~12 GiB for the
    system, the app and the context (the load's own estimate decides placement)"""
    # Its 14 GB lazy table makes file size unsuitable for a fit verdict. Configuration sizes the local tensors.
    if repo.casefold() == f'{QWEN4_FAMILY}-GGUF'.casefold(): return None
    ram, carve = total_ram_bytes(), dedicated_vram_bytes()
    if repo.casefold() == f'{GLIMMER_FAMILY}-GGUF'.casefold(): return carve >= 32 << 30 if carve else None
    if repo.casefold() in (f'{NEMO_FAMILY}-GGUF'.casefold(), f'{NEMO_FAMILY}-Rulith-GGUF'.casefold()):
        return carve >= 64 << 30 if carve else None
    if not ram: return None
    return size <= (carve or 0) + ram - (12 << 30)


def dl_catalog():
    D = _dl()
    cat = D.load_catalog()
    found = dl_find({f['name'] for m in cat['models'] for f in m['files']})
    models = []
    for m in cat['models']:
        files = []
        for f in m['files']:
            have = next((p for p, n in found.get(f['name'], []) if n == f['size']), None)
            files.append({'name': f['name'], 'role': f['role'], 'required': f['required'], 'size': f['size'], 'present': have})
        need = sum(f['size'] for f in files if f['required'])
        spec = D.SPEC.fullmatch(next((f.get('hf', '') for f in m['files'] if f.get('hf', '').startswith(m['owner'] + '/')), ''))
        models.append({**{k: m.get(k) for k in ('id', 'name', 'variant', 'owner', 'repo', 'license', 'capabilities')},
                       'catalog_variants_only': bool(m.get('catalog_variants_only')), 'commit': spec[3] if spec else None,
                       'files': files, 'missing': sum(f['size'] for f in files if not f['present']), 'fits': dl_fits(need, m['repo'])})
    try: root = D.models_root()
    except D.DownloadError: root = None
    return {'models': models, 'sources': {k: v['name'] for k, v in cat['sources'].items()}, 'drives': D.drives_view(),
            'default_root': root, **dl_status()}


# the files this build has its own kernels for (README, "Model files"): marked in search results and listings
TUNED = ('IQ4_XS', 'Q4_K_XL', 'EXL3 ')


def dl_tuned(name, quant):
    return MODEL_FAMILY.lower() in name.lower() and any(quant.startswith(t) for t in TUNED)


def dl_fallback(cat, source, fn):
    """fn(source) on the source asked for, and on the other Hugging Face source when that one cannot be reached
    (huggingface.co from China without a proxy, a mirror that is down): (result, the source that answered)"""
    D = _dl()
    order = [source] + [k for k, v in cat['sources'].items() if v['kind'] == 'hf' and k != source]
    # a source that could not be reached in the last 15 minutes goes last: one timeout per page, not one per request
    reach = read_json(DATA / 'dl_reach.json', {}) or {}
    order.sort(key=lambda k: time.time() - reach.get(k, 0) < 900)
    for i, s in enumerate(order):
        try:
            result = fn(s)
            if reach.pop(s, None) is not None: atomic_json(DATA / 'dl_reach.json', reach)
            return result, s
        except D.DownloadError as e:
            unreachable = e.code == 'network' or (e.code == 'http' and (e.params.get('status') or 0) >= 500)
            if unreachable:
                reach[s] = time.time()
                atomic_json(DATA / 'dl_reach.json', reach)
            if not unreachable or i == len(order) - 1: dl_fail(e)


def dl_search(data):
    D = _dl()
    cat = D.load_catalog()
    source = data.get('source') or 'hf'
    if source not in cat['sources']: fail('dl_source')
    query = str(data.get('query') or '').strip()
    # an owner's repositories ("More from <owner>"), else a search
    author = str(data.get('author') or '')
    if author and not re.fullmatch(r'[\w.-]{1,96}', author): fail('dl_repo_invalid')
    if not query and not author: return {'source': source, 'results': []}
    limit = 12 if author else 40
    results, used = dl_fallback(cat, source, lambda s: D.search_repos(cat, s, query, limit, author or None))
    for r in results:
        r['family'] = any(f.lower() in r['repo'].lower() for f in (MODEL_FAMILY, QWEN4_FAMILY, GLIMMER_FAMILY, NEMO_FAMILY))
    return {'source': used, 'results': results}


def dl_readme(data):
    D = _dl()
    cat = D.load_catalog()
    source = data.get('source') or 'hf'
    if source not in cat['sources']: fail('dl_source')
    owner, repo, commit = (str(data.get(k) or '') for k in ('owner', 'repo', 'commit'))
    if not (D.REPO_ID.match(f'{owner}/{repo}') and re.fullmatch(r'[0-9a-f]{40}|main', commit)): fail('dl_repo_invalid')
    text, used = dl_fallback(cat, source, lambda s: D.readme(cat, s, owner, repo, commit))
    return {'text': text, 'source': used}


def dl_info(data):
    D = _dl()
    cat = D.load_catalog()
    source = data.get('source') or 'hf'
    if source not in cat['sources']: fail('dl_source')
    owner, repo = (str(data.get(k) or '') for k in ('owner', 'repo'))
    if not D.REPO_ID.match(f'{owner}/{repo}'): fail('dl_repo_invalid')
    info, used = dl_fallback(cat, source, lambda s: D.repo_info(cat, s, owner, repo))
    return {'info': info, 'source': used}


def dl_repo(data):
    D = _dl()
    cat = D.load_catalog()
    try:
        src, owner, repo, rev = D.parse_repo(data.get('url', ''), data.get('source'))
        if src not in cat['sources']: fail('dl_source')
    except D.DownloadError as e: dl_fail(e)
    listing, _ = dl_fallback(cat, src, lambda s: D.list_repo(cat, s, owner, repo, rev))
    found = dl_find({f['name'] for g in listing['groups'] for f in g['files']})
    for g in listing['groups']:
        for f in g['files']:
            f['present'] = next((p for p, n in found.get(f['name'], []) if n == f['size']), None)
        g['fits'] = dl_fits(g['size'], repo) if g['role'] == 'model' else None
        g['tuned'] = g['role'] == 'model' and dl_tuned(g['name'], g['quant'])
    try: listing['folder'] = str(Path(D.models_root()) / D.safe_dir(owner) / D.safe_dir(repo))
    except D.DownloadError: listing['folder'] = None
    return listing


def dl_alive(jobdir):
    w = read_json(jobdir / 'worker.json', None)
    if not w or os.name != 'nt': return False
    # A finished worker's PID can be reused by a privileged process, making OpenProcess fail with
    # ERROR_ACCESS_DENIED -> HostError('owner_unknown'). That process cannot be our download worker.
    try: return process_identity(w['pid']) == w
    except HostError: return False


def dl_view(jobdir):
    job = read_json(jobdir / 'job.json', {}) or {}
    st = read_json(jobdir / 'state.json', {}) or {}
    alive = dl_alive(jobdir)
    status = st.get('status', 'starting')
    if not alive and status in ('starting', 'running'): status = 'stopped'          # killed, crashed or a reboot
    if status == 'done' and not (jobdir / 'scanned').exists():
        (jobdir / 'scanned').write_text(dt.datetime.now().astimezone().isoformat(), encoding='utf-8')
        catalog(True)                                                                  # also merges a draft head
    files, done_bytes = [], 0
    for f in job.get('files', []):
        fs = st.get('files', {}).get(f['name'], {})
        got = f['size'] if fs.get('status') == 'done' else int(fs.get('bytes', 0))
        done_bytes += got
        files.append({'name': f['name'], 'size': f['size'], 'bytes': got, 'status': fs.get('status', 'pending'),
                      'verified': fs.get('verified'), 'source': fs.get('source', 0)})
    total = sum(f['size'] for f in job.get('files', []))
    speed = float(st.get('speed', 0)) if alive else 0.0
    return {'id': job.get('id'), 'kind': job.get('kind'), 'title': job.get('title'), 'model': job.get('model'),
            'folder': job.get('folder'), 'source': job.get('source'), 'created_at': job.get('created_at'),
            'status': status, 'alive': alive, 'error': st.get('error'), 'files': files, 'bytes': done_bytes,
            'total': total, 'speed': speed, 'eta': (total - done_bytes) / speed if speed > 1 else None}


def dl_job_dirs():
    d = dl_jobs_dir()
    if not d.is_dir(): return []
    return sorted((p for p in d.iterdir() if (p / 'job.json').is_file()), key=lambda p: p.name, reverse=True)


def dl_status():
    jobs = [dl_view(p) for p in dl_job_dirs()[:DL_KEEP_JOBS]]
    return {'jobs': jobs, 'active': next((j['id'] for j in jobs if j['alive']), None)}


def dl_job(job_id):
    if not isinstance(job_id, str) or not re.fullmatch(r'[0-9a-z-]{8,40}', job_id): fail('dl_unknown')
    p = dl_jobs_dir() / job_id
    if not (p / 'job.json').is_file(): fail('dl_unknown')
    return p


def dl_launch(jobdir):
    (jobdir / 'control.json').unlink(missing_ok=True)
    with (jobdir / 'worker.out').open('ab') as f:
        proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve().with_name('downloader.py')), str(jobdir)],
                                stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=HIDDEN,
                                cwd=ROOT)
    ident = process_identity(proc.pid)
    if not ident: fail('launch_failed')
    atomic_json(jobdir / 'worker.json', ident)


def dl_check_folder(folder):
    D = _dl()
    f = Path(folder)
    if not f.is_absolute() or not D.is_fixed(f): fail('dl_folder')
    lms = lmstudio_models_dir()
    if lms and (f.resolve() == Path(lms).resolve() or Path(lms).resolve() in f.resolve().parents): fail('dl_folder_lmstudio')
    return f


def dl_start(data, *, present=None):
    D = _dl()
    if dl_status()['active']: fail('dl_running')
    cat = D.load_catalog()
    source = data.get('source') or 'hf'
    if source not in cat['sources']: fail('dl_source')
    try:
        if data.get('kind') == 'repo':
            src, owner, repo, rev = D.parse_repo(data.get('url', ''), source)
            listing = D.list_repo(cat, src, owner, repo, rev)
            groups = [g for g in listing['groups'] if g['key'] in set(data.get('groups') or [])]
            if not groups: fail('dl_groups')
            files = [{'name': D.safe_name(f['path']), 'size': f['size'], 'sha256': f['sha256'],
                      'urls': D.repo_urls(cat, source, owner, repo, listing['commit'], f['path'])}
                     for g in groups for f in g['files']]
            title, model = f'{owner}/{repo}: ' + ', '.join(g['name'] for g in groups), None
            meta = {'repo': f'{owner}/{repo}', 'commit': listing['commit']}
        else:
            m = next((x for x in cat['models'] if x['id'] == data.get('model')), None)
            if m is None: fail('dl_model')
            optional = ['projection'] if 'dflash' in m.get('capabilities', []) else ['draft', 'projection', 'head']
            include = set(data.get('include', optional))
            owner, repo = m['owner'], m['repo']
            if present is None:
                found = dl_find({f['name'] for f in m['files']})
                present = {f['name'] for f in m['files']
                           if any(size == f['size'] for _, size in found.get(f['name'], ()))}
            files = [{'name': f['name'], 'size': f['size'], 'sha256': f['sha256'], 'urls': D.entry_urls(cat, f, source)}
                     for f in m['files'] if (f['required'] or f['role'] in include)
                     and f['name'] not in present]
            title, model, meta = f"{m['name']} ({m['variant']})", m['id'], {}
    except D.DownloadError as e: dl_fail(e)
    names = [f['name'] for f in files]
    clash = next((n for n in names if names.count(n) > 1), None)
    if clash: fail('dl_name_clash', name=clash)
    if not files: fail('dl_nothing')
    default = not data.get('folder')
    try: folder = dl_check_folder(data.get('folder') or Path(D.models_root()) / D.safe_dir(owner) / D.safe_dir(repo))
    except D.DownloadError as e: dl_fail(e)
    need = sum(f['size'] for f in files if not (folder / f['name']).is_file())
    free = D.free_bytes(folder)
    if free < need + D.SPACE_MARGIN:
        fail('dl_space', drive=folder.drive or str(folder.anchor), need=round(need / 1e9, 1), free=round(free / 1e9, 1))
    folder.mkdir(parents=True, exist_ok=True)
    # the folder joins the model folders (the drive's "Rulith Models" folder for a default one), unless one holds it
    root = folder.parent.parent if default else folder
    cfg = settings()
    roots = [Path(r).resolve() for r in cfg['roots']]
    if not any(r == root.resolve() or r in root.resolve().parents for r in roots):
        if len(roots) >= 12: fail('roots_count')
        cfg['roots'] = cfg['roots'] + [str(root.resolve())]
        atomic_json(DATA / 'settings.json', cfg)
    job_id = dt.datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:6]
    jobdir = dl_jobs_dir() / job_id
    jobdir.mkdir(parents=True)
    atomic_json(jobdir / 'job.json', {'id': job_id, 'kind': data.get('kind') or 'catalog', 'title': title, 'model': model,
                                      'source': source, 'folder': str(folder), 'connections': D.CONNECTIONS,
                                      'created_at': dt.datetime.now().astimezone().isoformat(), 'files': files, **meta})
    for old in dl_job_dirs()[DL_KEEP_JOBS:]:                                           # the job records, not files
        if not dl_alive(old):
            import shutil
            shutil.rmtree(old, ignore_errors=True)
    dl_launch(jobdir)
    return dl_view(jobdir)


def dl_stop(jobdir):
    """ask the worker to stop and wait for it; terminate it when it does not"""
    if not dl_alive(jobdir): return
    atomic_json(jobdir / 'control.json', {'stop': True})
    for _ in range(50):
        time.sleep(0.1)
        if not dl_alive(jobdir): return
    w = read_json(jobdir / 'worker.json', None)
    process_identity(w['pid'], True, w, exe_name=Path(w['exe']).name.lower())


def dl_resume(jobdir):
    if dl_alive(jobdir): return dl_view(jobdir)
    if dl_status()['active']: fail('dl_running')
    if (read_json(jobdir / 'state.json', {}) or {}).get('status') == 'done': return dl_view(jobdir)
    dl_launch(jobdir)
    return dl_view(jobdir)


def dl_cancel(jobdir, delete_parts=True):
    D = _dl()
    dl_stop(jobdir)
    job = read_json(jobdir / 'job.json', {}) or {}
    if delete_parts and job.get('folder'):
        for f in job.get('files', []):
            try: (Path(job['folder']) / (D.safe_name(f['name']) + '.part')).unlink(missing_ok=True)
            except (OSError, D.DownloadError): pass
    import shutil
    shutil.rmtree(jobdir, ignore_errors=True)
    return dl_status()


def handle(op, data, context=None):
    if op=='catalog': return catalog(bool(data.get('refresh')))
    if op=='dl_catalog': return dl_catalog()
    if op=='dl_search': return dl_search(data)
    if op=='dl_readme': return dl_readme(data)
    if op=='dl_info': return dl_info(data)
    if op=='dl_repo': return dl_repo(data)
    if op=='dl_start': return dl_start(data)
    if op=='dl_status': return dl_status()
    if op=='dl_pause': j=dl_job(data.get('id')); dl_stop(j); return dl_view(j)
    if op=='dl_resume': return dl_resume(dl_job(data.get('id')))
    if op=='dl_cancel': return dl_cancel(dl_job(data.get('id')),bool(data.get('delete_parts',True)))
    if op=='status': return status()
    if op=='logs': return logs(data.get('offset',0))
    if op=='slots': return slots()
    if op=='profile':
        m=model_by_id(data['id'])
        # what the companion switches can be turned on with: the page explains an off switch by it. mtp_file: the model
        # drafts from a draft file - qwen4exp, or a file of a known qwen35moe family without its MTP block - which the
        # page then offers
        draft,builtin,family=family_draft(m),builtin_mtp(m),family_of(m)
        companions={'draft':draft,'mmproj':bool(mmproj_path({},m)),
                    'draft_head':any('-head-' in Path(p).name.lower() for p in [draft or '']),
                    'mtp_builtin':builtin,'family':family,'thinking_levels':list(thinking_efforts(m)),
                    'embedded_draft_pending':family==QWEN4_FAMILY and bool(appended_blocks(metadata(Path(m['path'])),'qwen4exp')),
                    'mtp_file':family==GLIMMER_FAMILY or (m.get('architecture')=='qwen4exp' and bool(family)) or (m.get('architecture') in DRAFT_FILE_ARCHS and bool(family) and not builtin)}
        entries = catalog()['models']
        companions['draft_paths'] = draft_candidates(m) if companions['mtp_file'] else []
        companions['projector_paths'] = [x['path'] for x in entries if x['role'] == 'projection'
                                         and projector_matches(m, Path(x['path']))]
        cfg = profile(m)
        if family in (GLIMMER_FAMILY, NEMO_FAMILY):
            if 'preview' in data: cfg = validate_profile(data['preview'], m, check_fit=False)
            plan = context_plan(m, cfg)
            companions['fit'] = plan
            return {'model':m,'profile':cfg,'companions':companions,'gpu_budget':plan['gpu_budget']}
        return {'model':m,'profile':cfg,'companions':companions,'gpu_budget':profile_gpu_budget(m,cfg)}
    if op=='roots':
        roots=data['roots']
        if not isinstance(roots,list) or not 1 <= len(roots) <= 12: fail('roots_count')
        parsed=[str(Path(r).resolve(strict=True)) for r in roots]
        if any(not Path(r).is_dir() for r in parsed): fail('root_missing')
        cfg=settings();cfg['roots']=list(dict.fromkeys(parsed));atomic_json(DATA/'settings.json',cfg)
        return catalog(True)
    if op=='save':
        m=model_by_id(data['id']); cfg=validate_profile(data['profile'],m,check_fit=False)
        plan = context_plan(m, cfg) if family_of(m) in (NEMO_FAMILY, GLIMMER_FAMILY) else None
        if plan and plan.get('error'): fail(plan['error'], **plan['params'])
        all_cfg=settings();all_cfg['profiles'][m['id']]={**cfg,'version':PROFILE_VERSION};atomic_json(DATA/'settings.json',all_cfg)
        s=state(); live=False
        if context and context.get('permit') and s.get('owner')==context.get('owner'):
            live=apply_live(s,m,cfg)
        return {'profile':cfg,'fit':plan,'gpu_budget':plan['gpu_budget'] if plan else profile_gpu_budget(m,cfg),
                'restart_required':bool(s.get('identity')) and not live,'applied_live':live,'argv':masked(argv(m,cfg))}
    if op=='network': return network_view()
    if op=='save_network':
        # settings.json's own values; a RULITH_* variable still overrides what it sets
        net=check_network(data)
        all_cfg=settings();all_cfg['network']=net;atomic_json(DATA/'settings.json',all_cfg)
        s=state()
        return {'network':network_view(s),'restart_required':bool(s.get('identity'))}
    if op in ('start','stop'):
        return host_request(op,data)
    fail('unknown_op')


# read-only operations that wait on the network: run without the manager lock (main)
UNLOCKED_OPS = ('dl_search', 'dl_repo', 'dl_readme', 'dl_info')
INFERENCE_OPS = frozenset('catalog status logs slots profile roots save start stop network save_network dl_catalog '
                          'dl_search dl_repo dl_readme dl_info dl_start dl_status dl_pause dl_resume dl_cancel'.split())


def host_request(op, data, context=None):
    from brain_host_abi import BrainHostV1, DOWNLOAD, OPS as MODULE_OPS, frame_data, frame_result, log_slice, ui_store
    from mode_coordinator import Coordinator, Engines, OPS as MODE_OPS, identity
    runtime = Runtime(brain_home())
    if op in RUNTIME_OPS:
        return runtime.operation(op,data)
    ctx = context or {}
    host = BrainHostV1(runtime, ROOT, settings()['roots'], context, ctx.get('host_kind','inference'))
    engines = Engines(sys.modules[__name__],host,context)
    journal_owner = {**ctx['owner'],**ctx.get('parent_identity',{})} if ctx.get('owner') else None
    coordinator = Coordinator(runtime.config,journal_owner,engines)
    def load_failed(code, **fields):
        # issue #37: a Load that failed and left nothing running is over - 'launch_failed' without a target, so the next
        # Load is accepted (it was refused with switch_busy, and only the Brain page offered a retry). A process that is
        # still there keeps the journal 'blocked', as the switch does. The readiness check reports a process that exited
        # as owner_busy (no engine of ours): with nothing running it is the load that failed
        try: live = engines.current()[0]
        except Exception: live = True
        if not live and code in ('owner_busy','owner_unknown'): code = 'launch_failed'
        coordinator.update(**(dict(state='blocked') if live else dict(state='launch_failed',target=None)),
                           error=dict(code=code,params={}),**fields)
    if op=='mode_status':
        if data: fail('request_invalid')
        if ctx.get('permit'):
            coordinator.recover()
        return coordinator.status()
    if op=='host_replay' and context:
        prior=coordinator.replay(coordinator.read(),data['op'],data['data'])
        if prior is not None:
            return coordinator.status(prior)
        fail('switch_busy')
    if op=='save' and context:
        from mode_coordinator import BUSY
        if coordinator.read()['state'] in BUSY:fail('switch_busy')
        if ctx.get('permit'):
            active,r=engines.current()
            if active=='inference':
                engines.check(active,r)
        from brain_runtime_host import lease
        with lease(DATA/'manager.lock'):
            return handle('save',data,ctx)
    if op in MODE_OPS or op in ('host_run','host_finish_start','host_accept','start','stop','host_close','host_replace'):
        if not ctx.get('permit'): fail('owner_required')
        coordinator.recover()
        if op=='host_finish_start':
            j=coordinator.read()
            if j['state']!='waiting_ready' or j['owner']!=journal_owner:fail('transition_stale')
            try:
                mode,record=engines.current()
                if mode!='inference' or identity(record)!=j['dest_identity']:raise HostError('owner_unknown')
                tid = j['transition_id']
                direct = record.get('loader')=='direct' and record.get('launch_id')==tid
                try:
                    engines.ready(mode,record,tid,watch_loader=direct)
                except HostError as exc:
                    if exc.code!='load_stalled' or not direct: raise
                    model = model_by_id(record['model_id'])
                    engines.check(mode,record)
                    coordinator.update(state='stopping')
                    engines.stop(mode,record)
                    remember_loader(model,'mmap')
                    coordinator.update(state='starting',dest_identity=None)
                    if engines.current()[0]: raise HostError('owner_busy')
                    engines.prepare_launch(tid)
                    record = engines.start(mode,record)
                    coordinator.update(state='waiting_ready',dest_identity=identity(record))
                    engines.ready(mode,record,tid)
                engines.admission(mode,record,j['transition_id'],True)
                coordinator.update(state='inference_ready',selected='inference',target=None,error=None)
            except Exception as e:
                load_failed(getattr(e,'code','ready_timeout'))
            return coordinator.status()
        if op=='host_run':
            return coordinator.run()
        if op=='host_accept':
            j,fresh = coordinator.accept(data['op'],data['data'])
            return dict(fresh=fresh,status=coordinator.status(j))
        if op in MODE_OPS:
            j,fresh = coordinator.accept(op,data)
            return coordinator.run() if fresh else coordinator.status(j)
        j = coordinator.read()
        from mode_coordinator import BUSY
        # A load that died can leave a terminal error and a target in the journal.
        # Preserve it for recovery. A verified empty installation has nothing to save.
        if op=='host_close' and j['target']:
            # The native host has also joined its direct-load readiness worker.
            # A worker that crashed can leave waiting_ready behind.
            direct_load = j['state']=='waiting_ready' and any(
                r['op']=='start' and r['request_id']==j['transition_id'] for r in j['requests'])
            if (j['state'] not in BUSY or direct_load) and not engines.current()[0]:
                return {'status':'stopped'}
        if j['state'] in BUSY or j['target']: fail('switch_busy')
        mode,record = engines.current()
        if op=='host_close' or op=='stop':
            if mode:
                if op=='stop' and mode!=ctx.get('scope','inference'): fail('owner_busy')
                tid = str(uuid.uuid4())
                snap = engines.snapshot(mode,record)
                coordinator.update(state='checking',source=mode,source_identity=identity(record),dest_identity=None,
                                   target=mode,restore=snap,transition_id=tid,owner=journal_owner,error=None,
                                   requests=[*j['requests'][-31:],dict(op='host_stop',data={},request_id=tid,transition_id=tid)])
                try:
                    coordinator.barrier(mode,record,tid)
                except Exception as exc:
                    code = getattr(exc,'code','save_failed')
                    # issue #37: the stop is over, whether the engine runs on (a failed save opens its admission again)
                    # or not: no target, so the next Unload is accepted instead of refused with switch_busy
                    coordinator.update(state='save_failed' if code in ('persist_failed','save_failed') else 'blocked',
                                       target=None,error=dict(code=code,params={}))
                    raise HostError(code) from None
                coordinator.update(state='idle',target=None)
            elif op=='stop':
                path=engines.paths[ctx.get('scope','inference')]
                prior=read_json(path,{})
                if 'exited' in prior:
                    atomic_json(path,{'last_log':prior.get('last_log','')})
            return {'status':'stopped'}
        if op=='host_replace':
            if mode!='inference': fail('owner_busy')
            model = model_by_id(record['model_id'])
            host_request('stop',{},ctx)
            data = dict(id=model['id'],profile=record['profile'])
        if j['selected']!='inference': fail('switch_busy')
        if engines.current()[0]: fail('already_loaded')
        tid = str(uuid.uuid4())
        try:
            model = model_by_id(data['id'])
            if model['role']!='model': fail('not_a_model')
            cfg = validate_profile(data.get('profile',{}),model)
        except (ManagerError, OSError, struct.error):
            load_failed('launch_failed',transition_id=tid,owner=journal_owner,source=None,
                        source_identity=None,dest_identity=None,restore=None)
            raise
        ctx['launch_id']=tid
        coordinator.update(state='starting',source=None,target='inference',transition_id=tid,owner=journal_owner,
                           restore=engines.snapshot('inference',None),dest_identity=None,error=None,
                           requests=[*j['requests'][-31:],dict(op='start',data=dict(model_id=model['id'],model_path=model['path'],
                                      profile=cfg),request_id=tid,transition_id=tid)])
        try:
            result = launch(model,cfg,ctx)
            mode,record = engines.current()
            if mode!='inference': raise HostError('owner_unknown')
        except Exception:
            load_failed('launch_failed')
            raise
        coordinator.update(state='waiting_ready',dest_identity=identity(record))
        return {**result,'status':'loading'}
    if op in ('ui_store_read','ui_store_write') and context:
        return ui_store(runtime.config,op,data)
    if op=='host_verify' and context:
        with runtime.generation():
            _,digest = runtime.verified(runtime.live)
            if ctx.get('digest') != digest: raise HostError('runtime_untrusted')
            return {'verified':True}
    if op=='host_launch_view' and context:
        r = host.process_state()
        if not r: raise HostError('brain_not_running')
        return dict(status='loading',model_id=r['model_id'],started_at=r['started_at'],
                    brain={k:r['brain'][k] for k in ('dir','read_only')})
    if op=='host_endpoint' and context:
        mode,r = engines.current()
        if mode!='brain': raise HostError('brain_not_running')
        if coordinator.read()['state'] in ('draining','saving_brain','stopping','starting','waiting_ready'):
            raise HostError('switch_busy')
        url,headers = engines.endpoint('brain',r)
        return dict(url=url,headers=headers)
    if ctx.get('frame'):
        approved = {Path(p).resolve() for p in ctx.get('picked',[])}
        if op!='brain_folder_add':
            prefs = host.read_json(host.config_dir/'settings.json',{})
            app = prefs.get('brain_app') or {}
            approved.update(Path(p).resolve() for p in [*prefs.get('roots',[]),*app.get('known',[]),
                app.get('memory_dir'),host.brain_home,*ctx.get('offered',[])] if isinstance(p,(str,Path)) and p)
        frame_data(op,data,approved)
        if op in ('status','logs'):
            active,record=engines.current()
            r=record if active=='brain' else {}
            if op=='logs':
                log = Path(r.get('log') or host.read_json(host.config_dir/'process.json',{}).get('last_log',''))
                if not log.resolve().is_relative_to(host.brain_home/'logs') or not log.is_file():
                    return dict(file='',offset=0,reset=False,text='')
                return log_slice(log,data.get('offset',0),r)
            if not r: return dict(status='stopped',endpoint='')
            base=base_url(listening(r))
            ready=False
            if listener_matches(r):
                try: ready = engines.request('brain',r,'/health').get('status')=='ok'
                except OSError: pass
            return dict(status='ready' if ready else 'loading',endpoint=base,started_at=r['started_at'],
                        brain={k:r['brain'][k] for k in ('dir','read_only')})
        if op=='roots':
            from brain_runtime_host import lease
            with lease(host.config_dir/'manager.lock'):
                cfg = host.read_json(host.config_dir/'settings.json',{})
                cfg['roots'] = list(dict.fromkeys(data['roots']))
                host.atomic_json(host.config_dir/'settings.json',cfg)
            return dict(roots=cfg['roots'])
        if op in DOWNLOAD:
            return host.download(op,data)
        if op in ('brain_memory','brain_app_start'): fail('op_denied')
        if op not in ('brain_app','brain_licence','brain_capacity','brain_self','brain_room','brain_web_settings'):
            host.process_state()
            if coordinator.read()['state'] in ('draining','saving_brain','stopping'): fail('switch_busy')
    if op in MODULE_OPS:
        if op=='brain_app_start' and not ctx.get('permit'): fail('owner_required')
        result=host.invoke(op,data)
        return frame_result(result) if ctx.get('frame') else result
    fail('unknown_op')


def native_context():
    # Only a child of this installation's actual desktop process consumes the private pipe header.
    raw = sys.stdin.buffer.readline(65537)
    if len(raw)>65536 or not raw.endswith(b'\n'): fail('request_invalid')
    import msvcrt
    if ctypes.windll.kernel32.GetFileType(wintypes.HANDLE(msvcrt.get_osfhandle(sys.stdin.fileno())))!=3:
        fail('owner_required')
    ctx = json.loads(raw)
    if not isinstance(ctx,dict): fail('owner_required')
    ident = process_identity(os.getppid())
    if not ident: fail('owner_required')
    exe = Path(ident['exe'])
    if exe.name.lower() not in ('rulith-inference.exe','rulith-brain.exe','jan.exe'): fail('owner_required')
    installed = exe.parent/'runtime'
    dev = ROOT/'src/jan/src-tauri'
    if not (installed.resolve()==ROOT or exe.is_relative_to(ROOT) and dev.is_dir()): fail('owner_required')
    ctx['owner'] = {k:ctx['owner'][k] for k in ('host','install_id','instance_id')}
    ctx['parent_identity'] = {**ident,'birth':str(ident['birth'])}
    return ctx


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    try:
        context = native_context() if sys.argv[1:]==['--native'] else None
        limit = (16<<20)+8192 if context and context.get('store') else 65536
        raw=sys.stdin.buffer.read(limit+1)
        if len(raw)>limit: fail('request_too_large')
        try:
            request=json.loads(raw.decode('utf-8'))
        except (UnicodeError,ValueError):
            fail('request_invalid')
        if (not isinstance(request,dict) or set(request)-{'op','data'} or not isinstance(request.get('op'),str)
                or not isinstance(request.get('data',{}),dict)): fail('request_invalid')
        op = request['op']
        if context and context.get('store') and op not in ('ui_store_read','ui_store_write'): fail('op_denied')
        # Serialize all access across the short-lived native IPC helpers - except the Downloads reads that wait on the
        # network (search, a repository's files or model card) and change nothing here: holding the lock through a
        # 1-2 s request made the page's other calls queue past msvcrt's 10 s limit ([Errno 36], 0.6.1).
        if (op.startswith(('brain_','mode_','host_','ui_store_')) or op in ('brain','start','stop')
                or context and (op=='save' or context.get('frame'))):
            result=host_request(op,request.get('data',{}),context)
        elif op not in INFERENCE_OPS:
            fail('unknown_op')
        elif request.get('op') in UNLOCKED_OPS:
            result=handle(request['op'],request.get('data',{}))
        else:
            DATA.mkdir(parents=True,exist_ok=True)
            with (DATA/'manager.lock').open('a+b') as lock:
                import msvcrt
                if lock.tell()==0: lock.write(b'0');lock.flush()
                lock.seek(0)
                # LK_LOCK gives up after 10 tries a second apart; a page that fires a dozen calls at once can queue
                # longer than that, so wait in short steps for up to two minutes instead
                deadline=time.time()+120
                while True:
                    try: msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1); break
                    except OSError:
                        if time.time()>deadline: raise
                        time.sleep(0.02)
                try: result=handle(request['op'],request.get('data',{}))
                finally: lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
        print(json.dumps({'ok':True,'data':result},ensure_ascii=False))
    except (ManagerError,HostError) as exc:
        print(json.dumps({'ok':False,'error':str(exc),'code':exc.code,'params':exc.params},ensure_ascii=False))
        sys.exit(1)
    except Exception:
        print(json.dumps({'ok':False,'error':'The manager could not complete the request.','code':'manager_failed','params':{}}))
        sys.exit(1)


if __name__=='__main__': main()
