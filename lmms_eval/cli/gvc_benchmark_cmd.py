"""lmms-eval gvc-benchmark - evaluate original and GVC-processed videos."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


DEFAULT_GVC_CANNY_CNT = 100
DEFAULT_BATCH_SIZE = "1"
DEFAULT_EVAL_NUM_PROCESSES = 8
DEFAULT_GVC_MODEL = "qwen3_vl"
DEFAULT_GVC_PRETRAINED = "/ddn/gemini/gemini-sharedata/space/dx9ywsmxu6ql/Models/Qwen3-VL-8B-Instruct"
DEFAULT_GVC_MAX_PIXELS = "12845056"
GVC_SAMPLING_STRATEGY = "qwen_aligned_32x29_v1"
ORIGINAL_TASK_SUFFIX = "__original"
RECONSTRUCTED_TASK_SUFFIX = "__gvc"
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm"}
QUALITY_BENCHMARK_MODEL_NAME = "gvc-quality"
CAPTION_BENCHMARK_MODEL_NAME = "gvc-caption"
SEGMENTATION_BENCHMARK_MODEL_NAME = "gvc-segmentation"
ULTRAVIDEO_DATASET_REPO = "APRIL-AIGC/UltraVideo"
DEFAULT_ULTRAVIDEO_ROOT = "/workspace/s/yuanc/Datasets/UltraVideo"
DEFAULT_SACO_ROOT = "/yuanc/Datasets/SACo-VEval"
DEFAULT_SACO_SAM3_MODEL_DIR = "/yuanc/Models/sam3"
GVC_SUPPORTED_DATASETS = (
    ("videomme", "VideoMME video question answering"),
    ("ultravideo", "UltraVideo reconstruction quality benchmark"),
    ("saco_veval", "SACo-VEval segmentation benchmark"),
)
GVC_DATASET_MODES = {
    "videomme": "vlm",
    "ultravideo": "caption",
    "saco_veval": "segmentation",
}
VIDEOMME_VIDEO_TYPES = ["short", "medium", "long"]
VIDEOMME_CATEGORIES = ["Knowledge", "Film & Television", "Sports Competition", "Artistic Performance", "Life Record", "Multilingual"]
VIDEOMME_SUB_CATEGORIES = [
    "Humanity & History",
    "Literature & Art",
    "Biology & Medicine",
    "Finance & Commerce",
    "Astronomy",
    "Geography",
    "Law",
    "Life Tip",
    "Technology",
    "Animation",
    "Movie & TV Show",
    "Documentary",
    "News Report",
    "Esports",
    "Basketball",
    "Football",
    "Athletics",
    "Other Sports",
    "Stage Play",
    "Magic Show",
    "Variety Show",
    "Acrobatics",
    "Handicraft",
    "Food",
    "Fashion",
    "Daily Life",
    "Travel",
    "Pet & Animal",
    "Exercise",
    "Multilingual",
]
VIDEOMME_TASK_CATEGORIES = [
    "Temporal Perception",
    "Spatial Perception",
    "Attribute Perception",
    "Action Recognition",
    "Object Recognition",
    "OCR Problems",
    "Counting Problem",
    "Temporal Reasoning",
    "Spatial Reasoning",
    "Action Reasoning",
    "Object Reasoning",
    "Information Synopsis",
]

GVC_BANNER_FONT = {
    "G": (" ### ", "#   #", "#    ", "# ###", "#   #", "#   #", " ### "),
    "V": ("#   #", "#   #", "#   #", "#   #", " # # ", " # # ", "  #  "),
    "C": (" ### ", "#   #", "#    ", "#    ", "#    ", "#   #", " ### "),
    "-": ("     ", "     ", "     ", " ### ", "     ", "     ", "     "),
    "B": ("#### ", "#   #", "#   #", "#### ", "#   #", "#   #", "#### "),
    "E": ("#####", "#    ", "#    ", "#### ", "#    ", "#    ", "#####"),
    "N": ("#   #", "##  #", "##  #", "# # #", "#  ##", "#  ##", "#   #"),
    "H": ("#   #", "#   #", "#   #", "#####", "#   #", "#   #", "#   #"),
}


def _pixel_text(text: str) -> list[str]:
    font_height = len(next(iter(GVC_BANNER_FONT.values())))
    rows = [""] * font_height
    for char in text:
        glyph = GVC_BANNER_FONT.get(char.upper())
        if glyph is None:
            glyph = ("     ",) * font_height
        for row_index, glyph_row in enumerate(glyph):
            rows[row_index] += glyph_row + " "
    return [row.rstrip() for row in rows]


def _print_gvc_benchmark_banner(*, no_banner: bool = False) -> None:
    if no_banner or os.environ.get("GVC_BENCHMARK_NO_BANNER"):
        return
    if not sys.stdout.isatty():
        return

    lines = _pixel_text("GVC-BENCH")
    terminal_width = shutil.get_terminal_size((80, 20)).columns or 80
    if max(len(line) for line in lines) > terminal_width:
        print("\nGVC-BENCH\n", flush=True)
        return

    term = os.environ.get("TERM", "")
    if term == "dumb":
        print("\n" + "\n".join(lines) + "\n", flush=True)
        return

    use_ansi = "NO_COLOR" not in os.environ
    white = "\033[97m" if use_ansi else ""
    dim = "\033[2m" if use_ansi else ""
    reset = "\033[0m" if use_ansi else ""
    frames = (".", "#", "\u2588")

    print()
    for frame_index, pixel in enumerate(frames):
        if frame_index:
            sys.stdout.write(f"\033[{len(lines)}A")
        prefix = white if pixel == "\u2588" else dim
        for line in lines:
            sys.stdout.write("\033[2K" + prefix + line.replace("#", pixel) + reset + "\n")
        sys.stdout.flush()
        time.sleep(0.06)
    print(flush=True)


def _add_gvc_benchmark_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--username", default=None, help="Benchmark username. Required for organizing output directories.")
    p.add_argument("--gvc-model-version", "--gvc_model_version", dest="gvc_model_version", default=None, help="GVC model version. Defaults to today's date, e.g. 20260616.")
    p.add_argument("--dataset", "--tasks", dest="dataset", default="videomme", help="Evaluation dataset/task name(s), comma-separated for multiple leaf tasks.")
    p.add_argument("--model-preset", default=None, help="Named model preset from the selected task's gvc_benchmark.model_presets.")
    p.add_argument("--model", default=None, help="lmms-eval model backend. Defaults to the selected task's gvc_benchmark.model.")
    p.add_argument(
        "--model-args",
        default=None,
        help=argparse.SUPPRESS,
    )
    p.add_argument(
        "--pretrained",
        default=None,
        help="Convenience shortcut used to build --model-args when --model-args is omitted. Defaults to the selected task's gvc_benchmark.pretrained.",
    )
    p.add_argument("--max-pixels", default=None, help=argparse.SUPPRESS)
    p.add_argument("--gvc-ckpt-path", default=None, help="GVC DiT checkpoint path used by daily_check_1_3b_v1_canny.py")
    p.add_argument("--gvc-gpu-ids", default="0,1,2,3,4,5,6,7", help="Comma-separated GPU IDs for GVC preprocessing.")
    p.add_argument("--gvc-enable-key-frame", action="store_true", help="Enable key frame coding in the GVC script.")
    p.add_argument("--hf-home", default=os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")), help="HF_HOME for the original dataset.")
    p.add_argument("--include-path", default=None, help="Additional task directory passed to lmms-eval TaskManager.")
    p.add_argument("--output-root", default=None, help=argparse.SUPPRESS)
    p.add_argument("--limit", default=None, help="Limit examples per task. GVC preprocessing only processes source videos referenced by those examples.")
    p.add_argument("--batch-size", default=None, help=argparse.SUPPRESS)
    p.add_argument("--eval-num-processes", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--eval-port", type=int, default=12346, help="Accelerate main process port for the combined eval.")
    p.add_argument("--python", default=sys.executable, help="Python executable used for subprocesses.")
    p.add_argument("--force-qwenvl-video-reader", default="decord", help="FORCE_QWENVL_VIDEO_READER value for Qwen evals.")
    p.add_argument("--no-banner", action="store_true", help="Do not print the GVC-BENCH startup banner.")
    p.add_argument("--ultravideo-root", default=None, help=f"Local UltraVideo directory. Defaults to {DEFAULT_ULTRAVIDEO_ROOT} when present.")
    p.add_argument("--ultravideo-video-dir", default=None, help="UltraVideo source video directory. Defaults to <ultravideo-root>/v_1.")
    p.add_argument("--ultravideo-caption-csv", default=None, help="UltraVideo caption CSV. Defaults to <ultravideo-root>/short.csv.")
    p.add_argument("--ultravideo-gvc-script", default=None, help="UltraVideo GVC reconstruction shell script. Defaults to GVC/Teletron2/examples/teleai/infer/run_all_combos-yc-videoufo.sh.")
    p.add_argument("--ultravideo-caption-eval-script", default=None, help="UltraVideo caption evaluator script. Defaults to GVC/eval_caption.py.")
    p.add_argument("--caption-model-path", default=DEFAULT_GVC_PRETRAINED, help="Caption model path used by UltraVideo eval_caption.py.")
    p.add_argument("--caption-metrics", default="cider,bleu,rouge,meteor", help="Comma-separated UltraVideo caption metrics: cider,bleu,rouge,meteor,spice,bertscore.")
    p.add_argument("--caption-force", action="store_true", help="Regenerate UltraVideo caption predictions even when prediction files exist.")
    p.add_argument("--caption-skip-inference", action="store_true", help="Only evaluate existing UltraVideo caption prediction files.")
    p.add_argument("--quality-metrics", default="bpp,kbps,flop,psnr,fvd,lpips,dists", help="Comma-separated quality metrics for quality-only datasets.")
    p.add_argument("--quality-device", default=None, help="Device for quality metrics. Defaults to cuda when available, otherwise cpu.")
    p.add_argument("--quality-max-frames", type=int, default=64, help="Maximum frames sampled per video for tensor quality metrics.")
    p.add_argument("--quality-frame-size", type=int, default=224, help="Square frame size used for tensor quality metrics.")
    p.add_argument("--saco-root", default=None, help=f"Local SACo-VEval root directory. Defaults to {DEFAULT_SACO_ROOT} when present.")
    p.add_argument("--saco-video-dir", default=None, help="SACo-VEval source video directory. Defaults to <saco-root>/v_1.")
    p.add_argument("--saco-annotation", default=None, help="SACo-VEval annotation JSON. Defaults to <saco-root>/annotation/saco_veval_smartglasses_test.json.")
    p.add_argument("--saco-sam3-model-dir", default=None, help=f"SAM3 model directory containing *.pt. Defaults to {DEFAULT_SACO_SAM3_MODEL_DIR} when present.")
    p.add_argument("--saco-sam3-eval-script", default=None, help="SAM3 SACo evaluator script. Defaults to <saco-root>/sam3/sam3/eval/saco_veval_eval.py.")
    p.add_argument("--sam3-gpu-ids", "--saco-sam3-gpu-ids", dest="sam3_gpu_ids", default=None, help="Comma-separated GPU IDs for SACo SAM3 segmentation. Defaults to the current CUDA device.")
    p.add_argument("--saco-gvc-script", default=None, help="GVC reconstruction script for SACo-VEval. Defaults to GVC/Teletron2/examples/teleai/infer/run-0610.py.")
    p.add_argument("--saco-gvc-steps", type=int, default=2, help="SACo GVC num_inference_steps.")
    p.add_argument("--saco-down-stride-ratio", type=int, default=1, help="SACo GVC down_stride_ratio.")
    p.add_argument("--saco-qp", type=int, default=42, help="SACo GVC QP used for both qp_i and qp_p.")
    p.add_argument("--saco-max-frames", type=int, default=-1, help="Maximum SACo frames passed to run-0610.py; -1 means full video.")
    p.add_argument("--saco-cfg-scale", type=float, default=1.0, help="SACo GVC cfg_scale.")


def add_gvc_benchmark_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "gvc-benchmark",
        help="Run a benchmark on original videos and GVC-processed videos",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    _add_gvc_benchmark_arguments(p)
    p.set_defaults(func=run_gvc_benchmark)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_gvc_model_version() -> str:
    return datetime.now().strftime("%Y%m%d")


def _safe_path_component(value: str, label: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError(f"{label} is required")
    value = re.sub(r"[\\/:\s]+", "_", value)
    value = value.strip("._")
    if not value or value in {".", ".."}:
        raise ValueError(f"{label} is not a valid path component")
    return value


def _model_output_name(model: str, pretrained: str | None) -> str:
    if pretrained:
        name = Path(pretrained).expanduser().name
        if name:
            return name
    return model


def _benchmark_name(dataset: str, model_name: str) -> str:
    task_component = "+".join(_safe_path_component(task, "dataset") for task in _task_names(dataset))
    model_component = _safe_path_component(model_name, "model")
    return f"{task_component}+{model_component}"


def _dataset_mode(dataset: str) -> str:
    modes = {GVC_DATASET_MODES.get(task, "vlm") for task in _task_names(dataset)}
    if len(modes) != 1:
        raise ValueError(f"gvc-benchmark cannot mix dataset modes in one run: {sorted(modes)}")
    return next(iter(modes))


def _is_quality_dataset(dataset: str) -> bool:
    return _dataset_mode(dataset) == "quality"


def _is_caption_dataset(dataset: str) -> bool:
    return _dataset_mode(dataset) == "caption"


def _uses_vlm_eval(dataset: str) -> bool:
    return _dataset_mode(dataset) == "vlm"


def _resolve_output_root(raw: str | None, repo_root: Path, username: str, gvc_model_version: str, dataset: str, model_name: str) -> Path:
    username_component = _safe_path_component(username, "username")
    version_component = _safe_path_component(gvc_model_version, "gvc_model_version")
    benchmark_component = _benchmark_name(dataset, model_name)
    base_root = Path(raw).expanduser().resolve() if raw else repo_root / "outputs"
    return base_root / username_component / version_component / benchmark_component


def _prompt_text(label: str, default: str | None = None, *, required: bool = False) -> str | None:
    while True:
        suffix = f" [{default}]" if default not in (None, "") else ""
        value = input(f"{label}{suffix}: ").strip()
        if value:
            return value
        if default not in (None, ""):
            return default
        if not required:
            return None
        print(f"{label} is required.")


def _parse_dataset_selection(selection: str, supported_datasets: list[str]) -> str:
    selected = []
    dataset_by_lower = {dataset.lower(): dataset for dataset in supported_datasets}

    for raw_item in selection.split(","):
        item = raw_item.strip()
        if not item:
            continue
        if item.isdigit():
            index = int(item)
            if index < 1 or index > len(supported_datasets):
                raise ValueError(f"dataset number {index} is out of range")
            dataset = supported_datasets[index - 1]
        else:
            dataset = dataset_by_lower.get(item.lower())
            if dataset is None:
                raise ValueError(f"unsupported dataset: {item}")
        if dataset not in selected:
            selected.append(dataset)

    if not selected:
        raise ValueError("at least one dataset must be selected")
    return ",".join(selected)


def _prompt_dataset_choice_text(default: str | None = None) -> str:
    supported_datasets = [dataset for dataset, _description in GVC_SUPPORTED_DATASETS]
    default = default or supported_datasets[0]

    print("\nSupported datasets:")
    for index, (dataset, description) in enumerate(GVC_SUPPORTED_DATASETS, start=1):
        marker = " (default)" if dataset == default else ""
        print(f"  {index}. {dataset} - {description}{marker}")
    if default not in supported_datasets:
        print(f"  Current value: {default} (press Enter to keep it)")

    while True:
        suffix = f" [{default}]" if default else ""
        value = input(f"dataset number/name{suffix}: ").strip()
        if not value and default:
            return default
        try:
            return _parse_dataset_selection(value, supported_datasets)
        except ValueError as exc:
            print(f"Invalid dataset selection: {exc}")


def _prompt_dataset_choice_menu(default: str | None = None) -> str | None:
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        return None

    try:
        import curses
    except ImportError:
        return None

    options = list(GVC_SUPPORTED_DATASETS)
    supported_datasets = [dataset for dataset, _description in options]
    if default and default not in supported_datasets:
        options.insert(0, (default, "Current --dataset value"))

    def safe_addstr(stdscr, y: int, x: int, text: str, attr: int = 0) -> None:
        height, width = stdscr.getmaxyx()
        if y < 0 or y >= height or x >= width:
            return
        try:
            stdscr.addnstr(y, x, text, max(0, width - x - 1), attr)
        except curses.error:
            pass

    def run_menu(stdscr) -> str:
        curses.cbreak()
        stdscr.keypad(True)
        try:
            curses.curs_set(0)
        except curses.error:
            pass
        try:
            curses.mousemask(curses.ALL_MOUSE_EVENTS)
        except curses.error:
            pass

        selected = 0
        for index, (dataset, _description) in enumerate(options):
            if dataset == default:
                selected = index
                break

        top = 0
        start_y = 3
        while True:
            height, _width = stdscr.getmaxyx()
            visible_count = max(1, height - start_y - 2)
            if selected < top:
                top = selected
            elif selected >= top + visible_count:
                top = selected - visible_count + 1

            stdscr.erase()
            safe_addstr(stdscr, 0, 0, "Select dataset")
            safe_addstr(stdscr, 1, 0, "Use Up/Down, mouse click, or Enter. Press q/Esc to cancel.")
            for row, option_index in enumerate(range(top, min(len(options), top + visible_count)), start=start_y):
                dataset, description = options[option_index]
                prefix = "> " if option_index == selected else "  "
                marker = " (default)" if dataset == default else ""
                attr = curses.A_REVERSE if option_index == selected else 0
                safe_addstr(stdscr, row, 0, f"{prefix}{dataset} - {description}{marker}", attr)
            if top > 0:
                safe_addstr(stdscr, 2, 0, f"... {top} more above")
            hidden_below = len(options) - (top + visible_count)
            if hidden_below > 0:
                safe_addstr(stdscr, height - 1, 0, f"... {hidden_below} more below")
            stdscr.refresh()

            key = stdscr.getch()
            if key in (curses.KEY_UP, ord("k")):
                selected = max(0, selected - 1)
            elif key in (curses.KEY_DOWN, ord("j")):
                selected = min(len(options) - 1, selected + 1)
            elif key in (curses.KEY_ENTER, 10, 13):
                return options[selected][0]
            elif key in (27, ord("q")):
                raise KeyboardInterrupt
            elif key == curses.KEY_MOUSE:
                try:
                    _mouse_id, _x, y, _z, bstate = curses.getmouse()
                except curses.error:
                    continue
                if bstate & getattr(curses, "BUTTON4_PRESSED", 0):
                    selected = max(0, selected - 1)
                    continue
                if bstate & getattr(curses, "BUTTON5_PRESSED", 0):
                    selected = min(len(options) - 1, selected + 1)
                    continue
                item_index = top + y - start_y
                if 0 <= item_index < len(options):
                    selected = item_index
                    return options[selected][0]

    try:
        return curses.wrapper(run_menu)
    except curses.error:
        return None


def _prompt_dataset_choice(default: str | None = None) -> str:
    selected = _prompt_dataset_choice_menu(default)
    if selected is not None:
        print(f"dataset: {selected}")
        return selected
    return _prompt_dataset_choice_text(default)


def _default_gvc_ckpt(repo_root: Path) -> str | None:
    candidate = repo_root / "GVC" / "checkpoints" / "distilled_f29_bfcanny.pt"
    return str(candidate) if candidate.exists() else None


def _default_gvc_script(repo_root: Path) -> Path:
    return repo_root / "GVC" / "Teletron" / "examples" / "teleai" / "infer" / "daily_check_1_3b_v1_canny.py"


def _fill_interactive_args(args: argparse.Namespace, repo_root: Path) -> None:
    if (
        args.username is not None
        and args.gvc_model_version is not None
        and args.gvc_ckpt_path is not None
        and (not _uses_vlm_eval(args.dataset) or args.model_preset is not None)
    ):
        return
    if not sys.stdin.isatty():
        missing_args = []
        if args.username is None:
            missing_args.append("--username")
        if args.gvc_ckpt_path is None:
            missing_args.append("--gvc-ckpt-path")
        if missing_args:
            raise ValueError(f"{', '.join(missing_args)} required in non-interactive mode")
        if args.gvc_model_version is None:
            args.gvc_model_version = _default_gvc_model_version()
        return

    print("GVC benchmark configuration. Press Enter to accept defaults where shown.")
    args.username = _prompt_text("username", args.username, required=True)
    args.gvc_model_version = _prompt_text("gvc_model_version", args.gvc_model_version or _default_gvc_model_version(), required=True)
    args.dataset = _prompt_dataset_choice(args.dataset or GVC_SUPPORTED_DATASETS[0][0])
    if _uses_vlm_eval(args.dataset):
        args.model_preset = _prompt_model_preset(args.dataset, args.include_path, args.model_preset)
    args.gvc_ckpt_path = _prompt_text("gvc_ckpt_path", _default_gvc_ckpt(repo_root), required=True)
    args.gvc_gpu_ids = _prompt_text("gvc_gpu_ids", args.gvc_gpu_ids or "0,1,2,3,4,5,6,7", required=True)


def _build_model_args(args: argparse.Namespace) -> str:
    if args.model_args:
        return args.model_args
    if args.model == "qwen3_vl":
        return f"pretrained={args.pretrained},max_pixels={args.max_pixels},interleave_visuals=False"
    if args.pretrained:
        return f"pretrained={args.pretrained}"
    raise ValueError("--model-args is required when --pretrained is not enough for the selected model")


def _task_names(raw_tasks: str) -> list[str]:
    task_names = [task.strip() for task in raw_tasks.split(",") if task.strip()]
    if not task_names:
        raise ValueError("At least one task must be specified")
    return task_names


def _merge_gvc_benchmark_defaults(defaults_by_task: dict[str, dict]) -> dict:
    configured_defaults = [defaults for defaults in defaults_by_task.values() if defaults]
    if not configured_defaults:
        return {}

    merged = dict(configured_defaults[0])
    for task_name, defaults in defaults_by_task.items():
        if not defaults:
            continue
        for key in ("model", "pretrained", "model_args", "max_pixels", "interleave_visuals", "limit", "eval_batch_size", "eval_num_processes", "output_task_name"):
            if defaults.get(key) != merged.get(key):
                raise ValueError(f"GVC benchmark tasks must use one model config per run; task '{task_name}' differs on gvc_benchmark.{key}")
    return merged


def _task_config_search_roots(include_path: str | None) -> list[Path]:
    roots = []
    if include_path:
        roots.extend(Path(path) for path in include_path.split(os.pathsep) if path)
    roots.append(_repo_root() / "lmms_eval" / "tasks")
    return roots


def _find_task_config_file(task_name: str, include_path: str | None) -> Path | None:
    for root in _task_config_search_roots(include_path):
        direct_candidates = [
            root / task_name / f"{task_name}.yaml",
            root / f"{task_name}.yaml",
        ]
        for candidate in direct_candidates:
            if candidate.is_file():
                return candidate

        matches = list(root.rglob(f"{task_name}.yaml")) if root.is_dir() else []
        if len(matches) == 1:
            return matches[0]
    return None


def _load_task_config_file(path: Path) -> dict:
    import yaml

    class IgnoreUnknownTagLoader(yaml.SafeLoader):
        pass

    def construct_unknown_tag(loader, tag_suffix, node):
        if isinstance(node, yaml.ScalarNode):
            return loader.construct_scalar(node)
        if isinstance(node, yaml.SequenceNode):
            return loader.construct_sequence(node)
        if isinstance(node, yaml.MappingNode):
            return loader.construct_mapping(node)
        return None

    IgnoreUnknownTagLoader.add_multi_constructor("!", construct_unknown_tag)
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.load(handle, Loader=IgnoreUnknownTagLoader) or {}
    return config if isinstance(config, dict) else {}


def _gvc_benchmark_defaults_from_task_files(task_names: list[str], include_path: str | None) -> dict | None:
    defaults_by_task = {}
    for task_name in task_names:
        config_path = _find_task_config_file(task_name, include_path)
        if config_path is None:
            return None

        config = _load_task_config_file(config_path)
        if isinstance(config.get("task"), list):
            return None
        defaults = config.get("gvc_benchmark") or {}
        if defaults and not isinstance(defaults, dict):
            raise ValueError(f"Task '{task_name}' has invalid gvc_benchmark config; expected a mapping")
        defaults_by_task[task_name] = defaults

    return _merge_gvc_benchmark_defaults(defaults_by_task)


def _resolve_task_name_from_manager(task_manager, task_name: str) -> str:
    if task_name in task_manager.task_index:
        return task_name
    matches = task_manager.match_tasks([task_name])
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise ValueError(f"Task not found: {task_name}")
    raise ValueError(f"GVC benchmark requires explicit leaf task names; '{task_name}' matched multiple tasks: {matches}")


def _gvc_benchmark_defaults_from_tasks(task_names: list[str], include_path: str | None, model_name: str | None) -> dict:
    from lmms_eval.tasks import TaskManager

    task_manager = TaskManager("INFO", include_path=include_path, model_name=model_name)
    defaults_by_task = {}

    for task_name in task_names:
        resolved_task_name = _resolve_task_name_from_manager(task_manager, task_name)
        config = task_manager._get_config(resolved_task_name)
        if isinstance(config.get("task"), list):
            raise ValueError(f"GVC benchmark currently expects leaf tasks, not group task '{resolved_task_name}'")
        defaults = config.get("gvc_benchmark") or {}
        if defaults and not isinstance(defaults, dict):
            raise ValueError(f"Task '{resolved_task_name}' has invalid gvc_benchmark config; expected a mapping")
        defaults_by_task[resolved_task_name] = defaults

    return _merge_gvc_benchmark_defaults(defaults_by_task)


def _model_presets(defaults: dict) -> dict:
    presets = defaults.get("model_presets") or {}
    return presets if isinstance(presets, dict) else {}


def _model_preset_names(defaults: dict) -> list[str]:
    return list(_model_presets(defaults).keys())


def _default_model_preset_name(defaults: dict) -> str | None:
    preset_names = _model_preset_names(defaults)
    return preset_names[0] if len(preset_names) == 1 else None


def _resolve_model_preset(defaults: dict, preset_name: str | None) -> tuple[dict, str | None]:
    presets = _model_presets(defaults)
    if not presets:
        return defaults, None

    preset_name = preset_name or _default_model_preset_name(defaults)
    if preset_name is None:
        valid = ", ".join(presets)
        raise ValueError(f"--model-preset is required for this dataset. Available presets: {valid}")
    if preset_name not in presets:
        valid = ", ".join(presets)
        raise ValueError(f"unknown model preset '{preset_name}'. Available presets: {valid}")

    return {**defaults, **presets[preset_name]}, preset_name


def _prompt_model_preset(dataset: str, include_path: str | None, default: str | None = None) -> str | None:
    task_names = _task_names(dataset)
    defaults = _gvc_benchmark_defaults_from_task_files(task_names, include_path)
    if defaults is None:
        defaults = _gvc_benchmark_defaults_from_tasks(task_names, include_path, None)
    preset_names = _model_preset_names(defaults)
    if not preset_names:
        return default
    if default is not None:
        if default not in preset_names:
            valid = ", ".join(preset_names)
            raise ValueError(f"unknown model preset '{default}'. Available presets: {valid}")
        return default

    print("\nSupported pretrained model presets:")
    for index, preset_name in enumerate(preset_names, start=1):
        print(f"  {index}. {preset_name}")

    while True:
        value = input("model preset number/name: ").strip()
        if value.isdigit():
            index = int(value)
            if 1 <= index <= len(preset_names):
                return preset_names[index - 1]
        elif value in preset_names:
            return value
        print("Invalid model preset selection.")


def _apply_task_model_defaults(args: argparse.Namespace) -> None:
    defaults = _gvc_benchmark_defaults_from_tasks(_task_names(args.dataset), args.include_path, args.model)
    defaults, selected_preset = _resolve_model_preset(defaults, args.model_preset)
    args.model_preset = selected_preset
    args.model = args.model or defaults.get("model") or DEFAULT_GVC_MODEL
    args.pretrained = args.pretrained or defaults.get("pretrained") or DEFAULT_GVC_PRETRAINED
    args.max_pixels = str(args.max_pixels or defaults.get("max_pixels") or DEFAULT_GVC_MAX_PIXELS)

    if args.model_args is None and defaults.get("model_args"):
        args.model_args = str(defaults["model_args"])

    if args.model_args is None and args.model == "qwen3_vl":
        interleave_visuals = defaults.get("interleave_visuals", False)
        args.model_args = f"pretrained={args.pretrained},max_pixels={args.max_pixels},interleave_visuals={interleave_visuals}"

    if args.limit in (None, "") and defaults.get("limit") not in (None, ""):
        args.limit = str(defaults["limit"])

    if args.batch_size in (None, ""):
        args.batch_size = str(defaults.get("eval_batch_size", DEFAULT_BATCH_SIZE))
    if args.eval_num_processes is None:
        args.eval_num_processes = int(defaults.get("eval_num_processes", DEFAULT_EVAL_NUM_PROCESSES))

    args.output_dataset_name = defaults.get("output_task_name") or args.dataset
    args.output_model_name = _model_output_name(args.model, args.pretrained)


def _processed_video_dir(processed_hf_home: Path) -> Path:
    return processed_hf_home / "gvc_processed_videos" / "data"


def _task_stem(task_name: str) -> tuple[str, str | None]:
    if task_name.endswith(ORIGINAL_TASK_SUFFIX):
        return task_name[: -len(ORIGINAL_TASK_SUFFIX)], "original"
    if task_name.endswith(RECONSTRUCTED_TASK_SUFFIX):
        return task_name[: -len(RECONSTRUCTED_TASK_SUFFIX)], "reconstructed"
    return task_name, None


def _run_combined_eval(
    *,
    python: str,
    hf_home: Path,
    processed_hf_home: Path,
    output_path: Path,
    model: str,
    model_args: str,
    dataset: str,
    include_path: str | None,
    batch_size: str,
    limit: str | None,
    num_processes: int,
    port: int,
    force_qwenvl_video_reader: str,
) -> None:
    payload_path = output_path / "gvc_eval_payload.json"
    worker_path = output_path / "gvc_combined_eval_worker.py"
    output_path.mkdir(parents=True, exist_ok=True)
    payload = {
        "hf_home": str(hf_home),
        "processed_hf_home": str(processed_hf_home),
        "processed_video_dir": str(_processed_video_dir(processed_hf_home)),
        "output_path": str(output_path),
        "model": model,
        "model_args": model_args,
        "dataset": dataset,
        "include_path": include_path,
        "batch_size": batch_size,
        "limit": limit,
    }
    payload_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    env = os.environ.copy()
    env["HF_HOME"] = str(hf_home)
    env["GVC_PROCESSED_HF_HOME"] = str(processed_hf_home)
    env["FORCE_QWENVL_VIDEO_READER"] = force_qwenvl_video_reader

    worker_code = r'''
import json
import sys
from pathlib import Path

import datetime as _datetime

import torch
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs

from lmms_eval import evaluator, models, utils
from lmms_eval.loggers import EvaluationTracker
from lmms_eval.tasks import TaskManager, get_task_dict


ORIGINAL_TASK_SUFFIX = "__original"
RECONSTRUCTED_TASK_SUFFIX = "__gvc"


payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
hf_home = Path(payload["hf_home"])
processed_hf_home = Path(payload["processed_hf_home"])
processed_data_dir = Path(payload["processed_video_dir"])
output_path = Path(payload["output_path"])
task_names = [task.strip() for task in payload["dataset"].split(",") if task.strip()]
include_path = payload.get("include_path")


def _processed_visual_path(original_path):
    original_path = Path(original_path)
    candidate = processed_data_dir / f"{original_path.stem}.mp4"
    if candidate.is_file():
        return str(candidate)
    for suffix in (".MP4", ".mkv", original_path.suffix):
        candidate = processed_data_dir / f"{original_path.stem}{suffix}"
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(f"GVC processed video not found for source visual: {original_path}")


def _map_visuals_to_processed(visuals):
    if isinstance(visuals, str):
        return _processed_visual_path(visuals)
    if isinstance(visuals, (list, tuple)):
        return [_map_visuals_to_processed(item) for item in visuals]
    raise TypeError(f"GVC benchmark expects local video path visuals, got {type(visuals).__name__}: {visuals!r}")


class ProcessedVisualMapper:
    def __init__(self, original_doc_to_visual):
        self.original_doc_to_visual = original_doc_to_visual

    def __call__(self, doc, lmms_eval_specific_kwargs=None):
        try:
            visuals = self.original_doc_to_visual(doc, lmms_eval_specific_kwargs)
        except TypeError:
            visuals = self.original_doc_to_visual(doc)
        return _map_visuals_to_processed(visuals)


def _resolve_task_name(task_manager, task_name):
    if task_name in task_manager.task_index:
        return task_name
    matches = task_manager.match_tasks([task_name])
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise ValueError(f"Task not found: {task_name}")
    raise ValueError(f"GVC benchmark requires explicit task names; '{task_name}' matched multiple tasks: {matches}")


def _resolved_task_name(task_manager, task_name):
    resolved_task_name = _resolve_task_name(task_manager, task_name)
    config = task_manager._get_config(resolved_task_name)
    if isinstance(config.get("task"), list):
        raise ValueError(f"GVC benchmark currently expects leaf tasks, not group task '{resolved_task_name}'")
    return resolved_task_name


def _set_task_name(task_obj, task_name):
    task_obj._config.task = task_name
    task_obj.config.task = task_name


def _set_doc_to_visual(task_obj, doc_to_visual):
    task_obj._config.doc_to_visual = doc_to_visual
    task_obj.config.doc_to_visual = doc_to_visual


def _paired_task_objects(task_manager, task_names, task_type):
    paired_tasks = []
    for task_name in task_names:
        resolved_task_name = _resolved_task_name(task_manager, task_name)
        original_task = get_task_dict([resolved_task_name], task_manager, task_type)[resolved_task_name]
        reconstructed_task = get_task_dict([resolved_task_name], task_manager, task_type)[resolved_task_name]

        if not callable(original_task.config.doc_to_visual):
            raise ValueError(f"GVC benchmark requires task '{resolved_task_name}' to define callable doc_to_visual")

        _set_task_name(original_task, f"{resolved_task_name}{ORIGINAL_TASK_SUFFIX}")
        original_task._config.task_alias = resolved_task_name
        original_task.config.task_alias = resolved_task_name

        _set_task_name(reconstructed_task, f"{resolved_task_name}{RECONSTRUCTED_TASK_SUFFIX}")
        reconstructed_task._config.task_alias = resolved_task_name
        reconstructed_task.config.task_alias = resolved_task_name
        _set_doc_to_visual(reconstructed_task, ProcessedVisualMapper(original_task.config.doc_to_visual))

        paired_tasks.extend([original_task, reconstructed_task])
    return paired_tasks


def _prepare_dataset_loading():
    evaluator._enable_reentrant_filelocks()
    import ssl

    if not hasattr(ssl.SSLContext, "_orig_reduce"):
        ssl.SSLContext._orig_reduce = True
        ssl.SSLContext.__reduce__ = lambda self: (ssl.SSLContext, (self.protocol,))


def _load_paired_task_objects(task_manager, task_names, task_type):
    _prepare_dataset_loading()
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        rank = torch.distributed.get_rank()
        if rank == 0:
            tasks = _paired_task_objects(task_manager, task_names, task_type)
        torch.distributed.barrier()
        if rank != 0:
            tasks = _paired_task_objects(task_manager, task_names, task_type)
        return tasks
    return _paired_task_objects(task_manager, task_names, task_type)


task_manager = TaskManager("INFO", include_path=include_path, model_name=payload["model"])

kwargs_handler = InitProcessGroupKwargs(timeout=_datetime.timedelta(seconds=60000))
accelerator = Accelerator(kwargs_handlers=[kwargs_handler])
is_main_process = accelerator.is_main_process
tracker = EvaluationTracker(output_path=str(output_path)) if is_main_process else None

limit = payload.get("limit")
limit = float(limit) if limit not in (None, "") else None
distributed_backend = "torchrun" if torch.distributed.is_available() and torch.distributed.is_initialized() else "accelerate"
lm = models.get_model(payload["model"]).create_from_arg_string(
    payload["model_args"],
    {
        "batch_size": payload["batch_size"],
        "max_batch_size": None,
        "device": None,
    },
)
task_type = "simple" if lm.is_simple else "chat"
tasks = _load_paired_task_objects(task_manager, task_names, task_type)
datetime_str = utils.get_datetime_str()

results = evaluator.simple_evaluate(
    model=lm,
    model_args=payload["model_args"],
    tasks=tasks,
    batch_size=payload["batch_size"],
    limit=limit,
    evaluation_tracker=tracker,
    task_manager=task_manager,
    verbosity="INFO",
    log_samples=True,
    datetime_str=datetime_str,
    distributed_executor_backend=distributed_backend,
)

accelerator.wait_for_everyone()

if is_main_process and results is not None:
    samples = results.pop("samples", None)
    tracker.save_results_aggregated(results=results, samples=samples, datetime_str=datetime_str)
    if samples:
        for task_name, task_samples in samples.items():
            tracker.save_results_samples(task_name=task_name, samples=task_samples)
    print(utils.make_table(results))

if torch.distributed.is_available() and torch.distributed.is_initialized():
    torch.distributed.destroy_process_group()
'''
    worker_path.write_text(worker_code, encoding="utf-8")
    cmd = [
        python,
        "-m",
        "accelerate.commands.launch",
        f"--num_processes={num_processes}",
        f"--main_process_port={port}",
        str(worker_path),
        str(payload_path),
    ]
    print("\n" + "=" * 40)
    print(f"Running combined eval: dataset={dataset}, model={model}")
    print(f"HF_HOME={hf_home}")
    print(f"GVC_PROCESSED_HF_HOME={processed_hf_home}")
    print(f"output_path={output_path}")
    print("=" * 40)
    subprocess.run(cmd, env=env, check=True)


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _format_number(value, precision: int = 4) -> str:
    if not _is_number(value):
        return str(value) if value not in (None, "") else "N/A"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{precision}f}".rstrip("0").rstrip(".")


def _format_metric_value(value) -> str:
    if value in (None, ""):
        return "N/A"
    return _format_number(value)


def _format_stderr(value) -> str:
    if value in (None, "", "N/A"):
        return "N/A"
    return _format_number(value)


def _performance_delta_value(original_value, processed_value) -> str:
    if not (_is_number(original_value) and _is_number(processed_value)):
        return "N/A"
    delta = -(original_value - processed_value)
    if delta == 0:
        return "0"
    return _format_number(delta)


def _md_escape(value) -> str:
    text = str(value)
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", "<br>")


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return "_No metrics found._\n"

    header = "| " + " | ".join(_md_escape(item) for item in headers) + " |"
    separator = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(_md_escape(item) for item in row) + " |" for row in rows]
    return "\n".join([header, separator, *body]) + "\n"


def _find_latest_results_file(output_path: Path) -> Path:
    results_files = sorted(
        output_path.rglob("*_results.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not results_files:
        raise FileNotFoundError(f"No *_results.json file found under {output_path}")
    return results_files[0]


def _parse_limit(limit: str | None) -> int | None:
    if limit in (None, ""):
        return None
    parsed_limit = int(float(limit))
    return parsed_limit if parsed_limit > 0 else None


def _is_local_video_path(value) -> bool:
    if not isinstance(value, str):
        return False
    if value.startswith(("http://", "https://", "data:")):
        return False
    return Path(value).suffix.lower() in VIDEO_EXTENSIONS


def _flatten_local_video_paths(visuals) -> list[Path]:
    if visuals is None:
        return []
    if _is_local_video_path(visuals):
        return [Path(visuals).expanduser().resolve()]
    if isinstance(visuals, (list, tuple)):
        paths = []
        for item in visuals:
            paths.extend(_flatten_local_video_paths(item))
        return paths
    return []


def _load_task_objects(task_names: list[str], include_path: str | None, model_name: str):
    from lmms_eval import evaluator
    from lmms_eval.tasks import TaskManager, get_task_dict

    evaluator._enable_reentrant_filelocks()
    import ssl

    if not hasattr(ssl.SSLContext, "_orig_reduce"):
        ssl.SSLContext._orig_reduce = True
        ssl.SSLContext.__reduce__ = lambda self: (ssl.SSLContext, (self.protocol,))

    print("Initializing TaskManager...", flush=True)
    task_manager = TaskManager("INFO", include_path=include_path, model_name=model_name)
    resolved_task_names = []
    for task_name in task_names:
        if task_name in task_manager.task_index:
            resolved_task_names.append(task_name)
            continue
        matches = task_manager.match_tasks([task_name])
        if len(matches) == 1:
            resolved_task_names.append(matches[0])
            continue
        if not matches:
            raise ValueError(f"Task not found: {task_name}")
        raise ValueError(f"GVC benchmark requires explicit leaf task names; '{task_name}' matched multiple tasks: {matches}")
    print(f"Loading task object(s): {', '.join(resolved_task_names)}", flush=True)
    task_dict = get_task_dict(resolved_task_names, task_manager)
    if any(isinstance(task_obj, dict) for task_obj in task_dict.values()):
        raise ValueError("GVC benchmark currently expects leaf tasks, not task groups")
    return task_dict


def _collect_task_video_paths(task_names: list[str], limit: str | None, include_path: str | None, model_name: str) -> list[Path]:
    task_dict = _load_task_objects(task_names, include_path, model_name)
    parsed_limit = _parse_limit(limit)
    video_paths_by_key = {}

    for task_name, task_obj in task_dict.items():
        if not callable(task_obj.config.doc_to_visual):
            raise ValueError(f"GVC benchmark requires task '{task_name}' to define callable doc_to_visual")

        docs = task_obj.eval_docs
        sample_count = min(parsed_limit, len(docs)) if parsed_limit is not None else len(docs)
        print(f"Collecting video paths for task '{task_name}': {sample_count} sample(s)", flush=True)
        for doc_id in range(sample_count):
            doc = docs[doc_id]
            visuals = task_obj.doc_to_visual(doc)
            video_paths = _flatten_local_video_paths(visuals)
            if not video_paths:
                raise ValueError(f"Task '{task_name}' doc {doc_id} did not produce local video paths: {visuals!r}")
            for video_path in video_paths:
                if not video_path.is_file():
                    raise FileNotFoundError(f"Task '{task_name}' doc {doc_id} video path does not exist: {video_path}")
                video_paths_by_key[str(video_path)] = video_path

    print(f"Collected {len(video_paths_by_key)} unique source video path(s).", flush=True)
    return sorted(video_paths_by_key.values())


def _parse_quality_metrics(raw_metrics: str | None) -> list[str]:
    supported = {"bpp", "kbps", "flop", "psnr", "fvd", "lpips", "dists"}
    raw_metrics = raw_metrics or "bpp,kbps,flop,psnr,fvd,lpips,dists"
    metrics = []
    for raw_metric in raw_metrics.split(","):
        metric = raw_metric.strip().lower()
        if not metric:
            continue
        if metric not in supported:
            raise ValueError(f"unsupported quality metric: {metric}. Supported metrics: {', '.join(sorted(supported))}")
        if metric not in metrics:
            metrics.append(metric)
    if not metrics:
        raise ValueError("--quality-metrics must include at least one metric")
    return metrics


def _scan_video_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root.resolve()] if root.suffix.lower() in VIDEO_EXTENSIONS else []
    if not root.is_dir():
        return []
    return sorted(path.resolve() for path in root.rglob("*") if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS)


def _validate_unique_video_stems(video_paths: list[Path]) -> None:
    by_stem = {}
    duplicates = {}
    for path in video_paths:
        existing = by_stem.setdefault(path.stem, path)
        if existing != path:
            duplicates.setdefault(path.stem, [existing]).append(path)
    if duplicates:
        preview = []
        for stem, paths in list(duplicates.items())[:10]:
            preview.append(f"- {stem}: " + ", ".join(str(path) for path in paths[:3]))
        raise ValueError(
            "GVC preprocessing requires unique video file stems because segment outputs are stem-based. "
            "Duplicate stems found:\n" + "\n".join(preview)
        )


def _resolve_ultravideo_root(raw_root: str | None, hf_home: Path | None = None) -> Path:
    if raw_root:
        root = Path(raw_root).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"UltraVideo root does not exist: {root}")
        return root

    root = _default_existing_path(DEFAULT_ULTRAVIDEO_ROOT, "/yuanc/Datasets/UltraVideo")
    if root is not None:
        return root

    if hf_home is None:
        root = Path(DEFAULT_ULTRAVIDEO_ROOT).expanduser().resolve()
        raise FileNotFoundError(f"UltraVideo root does not exist: {root}")

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("huggingface_hub is required to download/locate UltraVideo; pass --ultravideo-root to use a local directory") from exc

    return Path(snapshot_download(repo_id=ULTRAVIDEO_DATASET_REPO, repo_type="dataset", cache_dir=str(hf_home / "hub"))).resolve()


def _resolve_ultravideo_paths(args: argparse.Namespace, repo_root: Path) -> dict[str, Path]:
    root = _resolve_ultravideo_root(args.ultravideo_root)
    video_dir = Path(args.ultravideo_video_dir).expanduser().resolve() if args.ultravideo_video_dir else root / "v_1"
    caption_csv = Path(args.ultravideo_caption_csv).expanduser().resolve() if args.ultravideo_caption_csv else root / "short.csv"
    gvc_script = Path(args.ultravideo_gvc_script).expanduser().resolve() if args.ultravideo_gvc_script else repo_root / "GVC" / "Teletron2" / "examples" / "teleai" / "infer" / "run_all_combos-yc-videoufo.sh"
    caption_eval_script = Path(args.ultravideo_caption_eval_script).expanduser().resolve() if args.ultravideo_caption_eval_script else repo_root / "GVC" / "eval_caption.py"

    for label, path in {
        "UltraVideo root": root,
        "UltraVideo v_1 video dir": video_dir,
        "UltraVideo caption CSV": caption_csv,
        "UltraVideo GVC script": gvc_script,
        "UltraVideo caption eval script": caption_eval_script,
    }.items():
        if not path.exists():
            raise FileNotFoundError(f"{label} does not exist: {path}")

    return {
        "root": root,
        "video_dir": video_dir,
        "caption_csv": caption_csv,
        "gvc_script": gvc_script,
        "caption_eval_script": caption_eval_script,
    }


def _collect_ultravideo_paths(raw_root: str | None, hf_home: Path, limit: str | None) -> list[Path]:
    root = _resolve_ultravideo_root(raw_root, hf_home)
    video_paths = _scan_video_files(root)
    if not video_paths:
        raise FileNotFoundError(f"No video files found for UltraVideo under {root}")

    parsed_limit = _parse_limit(limit)
    if parsed_limit is not None:
        video_paths = video_paths[:parsed_limit]
    _validate_unique_video_stems(video_paths)

    print("\n" + "=" * 40, flush=True)
    print("Collected UltraVideo source videos", flush=True)
    print(f"root={root}", flush=True)
    print(f"videos={len(video_paths)}", flush=True)
    print(f"limit={limit or 'full dataset'}", flush=True)
    print("=" * 40, flush=True)
    return video_paths


def _collect_ultravideo_v1_paths(video_dir: Path, caption_csv: Path, limit: str | None) -> list[Path]:
    video_paths = _scan_video_files(video_dir)
    if not video_paths:
        raise FileNotFoundError(f"No video files found for UltraVideo v_1 under {video_dir}")

    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("pandas is required to read UltraVideo short.csv") from exc

    df = pd.read_csv(caption_csv)
    if "clip_id" not in df.columns:
        raise ValueError(f"UltraVideo caption CSV must contain a clip_id column: {caption_csv}")
    valid_names = set(str(name) for name in df["clip_id"].dropna())
    video_paths = [path for path in video_paths if path.name in valid_names]
    if not video_paths:
        raise FileNotFoundError(f"No UltraVideo v_1 videos matched caption CSV: {caption_csv}")

    parsed_limit = _parse_limit(limit)
    if parsed_limit is not None:
        video_paths = video_paths[:parsed_limit]
    _validate_unique_video_stems(video_paths)

    print("\n" + "=" * 40, flush=True)
    print("Collected UltraVideo v_1 source videos", flush=True)
    print(f"video_dir={video_dir}", flush=True)
    print(f"caption_csv={caption_csv}", flush=True)
    print(f"videos={len(video_paths)}", flush=True)
    print(f"limit={limit or 'full dataset'}", flush=True)
    print("=" * 40, flush=True)
    return video_paths


def _default_existing_path(*candidates: str) -> Path | None:
    for candidate in candidates:
        path = Path(candidate).expanduser()
        if path.exists():
            return path.resolve()
    return None


def _resolve_saco_root(raw_root: str | None) -> Path:
    if raw_root:
        root = Path(raw_root).expanduser().resolve()
    else:
        root = _default_existing_path(DEFAULT_SACO_ROOT, "/workspace/s/yuanc/Datasets/SACo-VEval")
        if root is None:
            root = Path(DEFAULT_SACO_ROOT).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"SACo-VEval root does not exist: {root}")
    return root


def _resolve_saco_paths(args: argparse.Namespace, repo_root: Path) -> dict[str, Path]:
    root = _resolve_saco_root(args.saco_root)
    video_dir = Path(args.saco_video_dir).expanduser().resolve() if args.saco_video_dir else root / "v_1"
    annotation = Path(args.saco_annotation).expanduser().resolve() if args.saco_annotation else root / "annotation" / "saco_veval_smartglasses_test.json"
    sam3_model_dir = Path(args.saco_sam3_model_dir).expanduser().resolve() if args.saco_sam3_model_dir else (_default_existing_path(DEFAULT_SACO_SAM3_MODEL_DIR, "/workspace/s/yuanc/Models/sam3") or Path(DEFAULT_SACO_SAM3_MODEL_DIR).expanduser().resolve())
    sam3_eval_script = Path(args.saco_sam3_eval_script).expanduser().resolve() if args.saco_sam3_eval_script else root / "sam3" / "sam3" / "eval" / "saco_veval_eval.py"
    gvc_script = Path(args.saco_gvc_script).expanduser().resolve() if args.saco_gvc_script else repo_root / "GVC" / "Teletron2" / "examples" / "teleai" / "infer" / "run-0610.py"

    for label, path in {
        "SACo video dir": video_dir,
        "SACo annotation": annotation,
        "SAM3 model dir": sam3_model_dir,
        "SAM3 eval script": sam3_eval_script,
        "SACo GVC script": gvc_script,
    }.items():
        if not path.exists():
            raise FileNotFoundError(f"{label} does not exist: {path}")

    return {
        "root": root,
        "video_dir": video_dir,
        "annotation": annotation,
        "sam3_model_dir": sam3_model_dir,
        "sam3_eval_script": sam3_eval_script,
        "gvc_script": gvc_script,
    }


def _saco_annotation_video_names(annotation_path: Path) -> list[str]:
    data = json.loads(annotation_path.read_text(encoding="utf-8"))
    videos = data.get("videos") or []
    names = []
    for video in videos:
        name = video.get("video_name") if isinstance(video, dict) else None
        if name and name not in names:
            names.append(name)
    if not names:
        raise ValueError(f"SACo annotation contains no videos: {annotation_path}")
    return names


def _collect_saco_video_paths(video_dir: Path, annotation_path: Path, limit: str | None) -> list[Path]:
    video_names = _saco_annotation_video_names(annotation_path)
    parsed_limit = _parse_limit(limit)
    if parsed_limit is not None:
        video_names = video_names[:parsed_limit]

    missing = []
    video_paths = []
    for video_name in video_names:
        path = video_dir / f"{video_name}.mp4"
        if path.is_file():
            video_paths.append(path.resolve())
        else:
            missing.append(path)
    if missing:
        preview = "\n".join(f"- {path}" for path in missing[:20])
        if len(missing) > 20:
            preview += f"\n... and {len(missing) - 20} more"
        raise FileNotFoundError(f"SACo source videos missing for annotation:\n{preview}")

    print("\n" + "=" * 40, flush=True)
    print("Collected SACo-VEval source videos", flush=True)
    print(f"video_dir={video_dir}", flush=True)
    print(f"annotation={annotation_path}", flush=True)
    print(f"videos={len(video_paths)}", flush=True)
    print(f"limit={limit or 'full dataset'}", flush=True)
    print("=" * 40, flush=True)
    return video_paths


def _metric_rows(result_dict: dict) -> list[dict]:
    rows = []
    results = result_dict.get("results", {})
    n_shot = result_dict.get("n-shot", {})
    higher_is_better = result_dict.get("higher_is_better", {})
    skip_suffixes = (
        "_stderr",
        "_stderr_clt",
        "_stderr_clustered",
        "_expected_accuracy",
        "_consensus_accuracy",
        "_internal_variance",
        "_consistency_rate",
    )

    for task_name, task_results in results.items():
        if not isinstance(task_results, dict):
            continue
        base_task_name, variant = _task_stem(task_name)
        task_label = base_task_name
        task_n_shot = n_shot.get(task_name, " ")
        task_higher_is_better = higher_is_better.get(task_name, {})

        for raw_key, raw_value in sorted(task_results.items()):
            if raw_key == "alias":
                continue
            metric_name, _, filter_name = raw_key.partition(",")
            if metric_name.startswith("paired_") or metric_name.endswith(skip_suffixes):
                continue

            direction = ""
            if task_higher_is_better.get(metric_name) is True:
                direction = "\u2191"
            elif task_higher_is_better.get(metric_name) is False:
                direction = "\u2193"

            stderr = task_results.get(f"{metric_name}_stderr,{filter_name}")
            stderr_clt = task_results.get(f"{metric_name}_stderr_clt,{filter_name}")
            stderr_clustered = task_results.get(f"{metric_name}_stderr_clustered,{filter_name}")

            rows.append(
                {
                    "key": (task_name, filter_name, metric_name),
                    "comparison_key": (base_task_name, filter_name, metric_name),
                    "variant": variant,
                    "task": task_label,
                    "filter": filter_name or "none",
                    "n_shot": task_n_shot,
                    "metric": metric_name,
                    "direction": direction,
                    "value_raw": raw_value,
                    "value": _format_metric_value(raw_value),
                    "stderr": _format_stderr(stderr),
                    "stderr_clt": _format_stderr(stderr_clt),
                    "stderr_clustered": _format_stderr(stderr_clustered),
                }
            )

    return rows


def _report_table_rows(rows: list[dict]) -> list[list[str]]:
    original_by_key = {row["comparison_key"]: row for row in rows if row["variant"] == "original"}
    processed_by_key = {row["comparison_key"]: row for row in rows if row["variant"] == "reconstructed"}
    rows = []

    for key in sorted(set(original_by_key) | set(processed_by_key)):
        original = original_by_key.get(key)
        processed = processed_by_key.get(key)
        display = processed or original
        original_value = original.get("value_raw") if original else None
        processed_value = processed.get("value_raw") if processed else None

        rows.append(
            [
                display["task"],
                display["metric"],
                original["value"] if original else "N/A",
                processed["value"] if processed else "N/A",
                _performance_delta_value(original_value, processed_value),
            ]
        )

    return rows


def _find_sample_files(eval_output_path: Path, task_name: str) -> list[Path]:
    return sorted(eval_output_path.rglob(f"*_samples_{task_name}.jsonl"), key=lambda path: path.stat().st_mtime, reverse=True)


def _load_sample_rows(eval_output_path: Path, task_name: str) -> list[dict]:
    sample_files = _find_sample_files(eval_output_path, task_name)
    if not sample_files:
        return []
    rows = []
    with sample_files[0].open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _score_from_sample(sample: dict) -> float | None:
    metric_value = sample.get("videomme_perception_score")
    if isinstance(metric_value, dict):
        score = metric_value.get("score")
        if _is_number(score):
            return float(score)
    score = sample.get("score")
    if _is_number(score):
        return float(score)
    return None


def _sample_doc(sample: dict) -> dict:
    metric_value = sample.get("videomme_perception_score")
    if isinstance(metric_value, dict):
        return metric_value
    doc = sample.get("doc")
    return doc if isinstance(doc, dict) else {}


def _mean_percentage(samples: list[dict], predicate=None) -> float | None:
    scores = []
    for sample in samples:
        doc = _sample_doc(sample)
        if predicate is not None and not predicate(doc):
            continue
        score = _score_from_sample(sample)
        if score is not None:
            scores.append(score)
    if not scores:
        return None
    return sum(scores) / len(scores) * 100


def _format_percentage(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{_format_number(value, precision=1)}%"


def _performance_delta(original_value: float | None, processed_value: float | None) -> str:
    return _performance_delta_value(original_value, processed_value)


def _videomme_breakdown_rows(eval_output_path: Path) -> list[list[str]]:
    original_samples = _load_sample_rows(eval_output_path, "videomme__original")
    processed_samples = _load_sample_rows(eval_output_path, "videomme__gvc")
    if not original_samples and not processed_samples:
        return []

    breakdown_specs = [("Overall Performance", None)]
    breakdown_specs.extend((video_type, lambda doc, video_type=video_type: doc.get("duration") == video_type) for video_type in VIDEOMME_VIDEO_TYPES)
    breakdown_specs.extend((category, lambda doc, category=category: doc.get("category") == category or doc.get("domain") == category) for category in VIDEOMME_CATEGORIES)
    breakdown_specs.extend((sub_category, lambda doc, sub_category=sub_category: doc.get("sub_category") == sub_category) for sub_category in VIDEOMME_SUB_CATEGORIES)
    breakdown_specs.extend((task_category, lambda doc, task_category=task_category: doc.get("task_category") == task_category or doc.get("task_type") == task_category) for task_category in VIDEOMME_TASK_CATEGORIES)

    rows = []
    for label, predicate in breakdown_specs:
        original_value = _mean_percentage(original_samples, predicate)
        processed_value = _mean_percentage(processed_samples, predicate)
        rows.append(
            [
                label,
                _format_percentage(original_value),
                _format_percentage(processed_value),
                _performance_delta(original_value, processed_value),
            ]
        )
    return rows


def _relative_path(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _write_benchmark_report(
    *,
    output_root: Path,
    eval_output_path: Path,
    args: argparse.Namespace,
    model_args: str,
    gvc_ckpt_path: Path,
    processed_hf_home: Path,
) -> Path:
    combined_results_file = _find_latest_results_file(eval_output_path)
    combined_result = json.loads(combined_results_file.read_text(encoding="utf-8"))
    rows = _metric_rows(combined_result)
    videomme_rows = _videomme_breakdown_rows(eval_output_path)

    report_headers = [
        "任务（数据集）",
        "评测指标",
        "原视频性能结果",
        "重建视频性能结果",
        "性能变化",
    ]

    report_path = output_root / "benchmark_report.md"
    report = [
        "# GVC Benchmark Report",
        "",
        f"- Generated: {datetime.now().isoformat(timespec='seconds')}",
        f"- Dataset: `{args.dataset}`",
        f"- Model: `{args.model}`",
        f"- Model args: `{model_args}`",
        f"- Username: `{args.username}`",
        f"- GVC model version: `{args.gvc_model_version}`",
        f"- Limit: `{args.limit or 'full dataset'}`",
        f"- GVC checkpoint: `{gvc_ckpt_path}`",
        f"- GVC sampling strategy: `{GVC_SAMPLING_STRATEGY}`",
        f"- GVC processed HF_HOME: `{processed_hf_home}`",
        f"- Eval batch size: `{args.batch_size}`",
        f"- Eval num processes: `{args.eval_num_processes}`",
        f"- GVC canny count: `{DEFAULT_GVC_CANNY_CNT}`",
        f"- Combined eval result file: `{_relative_path(combined_results_file, output_root)}`",
        "",
        "## Results",
        "",
        "`性能变化` = `-(原视频性能 - 重建视频性能)`.",
        "",
        _markdown_table(report_headers, _report_table_rows(rows)),
    ]
    if videomme_rows:
        report.extend(
            [
                "",
                "## VideoMME Breakdown",
                "",
                _markdown_table(["子类别", "原视频性能", "重建视频性能", "性能变化"], videomme_rows),
            ]
        )
    report_path.write_text("\n".join(report).rstrip() + "\n", encoding="utf-8")
    return report_path


def _write_quality_worker(output_path: Path) -> Path:
    worker_path = output_path / "gvc_quality_eval_worker.py"
    worker_code = r'''
import json
import math
import sys
from pathlib import Path


payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
repo_root = Path(payload["repo_root"])
processed_video_dir = Path(payload["processed_video_dir"])
output_path = Path(payload["output_path"])
metrics = payload["metrics"]
device_name = payload.get("device")
max_frames = int(payload["max_frames"])
frame_size = int(payload["frame_size"])


def _prepend_sys_path(path):
    path = str(path)
    if path in sys.path:
        sys.path.remove(path)
    sys.path.insert(0, path)


def _path_entry_resolves_to(entry, root):
    if not entry:
        entry_path = Path.cwd()
    else:
        entry_path = Path(entry)
    try:
        return entry_path.resolve() == root.resolve()
    except OSError:
        return False


def _drop_module_tree(module_root):
    for module_name in list(sys.modules):
        if module_name == module_root or module_name.startswith(module_root + "."):
            sys.modules.pop(module_name, None)


def _import_external_lpips():
    blocked_paths = [
        repo_root / "GVC" / "Teletron2" / "metrics" / "fvd",
        repo_root / "GVC" / "Teletron2" / "examples" / "teleai" / "infer" / "metrics" / "fvd",
    ]
    cached_lpips = sys.modules.get("lpips")
    if cached_lpips is not None:
        cached_file = getattr(cached_lpips, "__file__", "") or ""
        if any(str(path) in cached_file for path in blocked_paths):
            _drop_module_tree("lpips")

    original_sys_path = list(sys.path)
    try:
        sys.path[:] = [
            entry
            for entry in sys.path
            if not any(_path_entry_resolves_to(entry, path) for path in blocked_paths)
        ]
        import importlib

        return importlib.import_module("lpips")
    finally:
        sys.path[:] = original_sys_path


def _mean(values):
    values = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return sum(values) / len(values) if values else None


def _std(values):
    values = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if len(values) < 2:
        return 0.0 if values else None
    mu = sum(values) / len(values)
    return math.sqrt(sum((value - mu) ** 2 for value in values) / len(values))


def _video_info(path):
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if frame_count <= 0 or fps <= 0 or width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid video metadata for {path}: frames={frame_count}, fps={fps}, width={width}, height={height}")
    duration = frame_count / fps
    bits = path.stat().st_size * 8
    return {
        "frame_count": frame_count,
        "fps": fps,
        "width": width,
        "height": height,
        "duration": duration,
        "bits": bits,
        "bpp": bits / (frame_count * width * height),
        "kbps": bits / duration / 1000.0,
    }


def _sample_frame_indices(frame_count, max_frames):
    if frame_count <= max_frames:
        return list(range(frame_count))
    if max_frames <= 1:
        return [0]
    return sorted({round(i * (frame_count - 1) / (max_frames - 1)) for i in range(max_frames)})


def _read_video_tensor(path, frame_indices, frame_size):
    import cv2
    import torch
    import torch.nn.functional as F

    cap = cv2.VideoCapture(str(path))
    wanted = set(frame_indices)
    frames = []
    index = 0
    ok = True
    while ok and len(frames) < len(frame_indices):
        ok, frame = cap.read()
        if not ok:
            break
        if index in wanted:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
            frames.append(tensor)
        index += 1
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames decoded from {path}")
    video = torch.stack(frames, dim=0)
    video = F.interpolate(video, size=(frame_size, frame_size), mode="bilinear", align_corners=False)
    return video


def _aligned_pair_tensors(original_path, reconstructed_path):
    original_frame_count = _video_info(original_path)["frame_count"]
    reconstructed_frame_count = _video_info(reconstructed_path)["frame_count"]
    frame_count = min(original_frame_count, reconstructed_frame_count)
    if frame_count <= 0:
        raise RuntimeError(f"No overlapping decoded frames for {original_path} and {reconstructed_path}")
    frame_indices = _sample_frame_indices(frame_count, max_frames)
    return (
        _read_video_tensor(original_path, frame_indices, frame_size),
        _read_video_tensor(reconstructed_path, frame_indices, frame_size),
    )


def _psnr_video(original_path, reconstructed_path):
    import cv2
    import numpy as np

    original_info = _video_info(original_path)
    reconstructed_info = _video_info(reconstructed_path)
    frame_count = min(original_info["frame_count"], reconstructed_info["frame_count"])
    frame_indices = set(_sample_frame_indices(frame_count, max_frames))
    original_cap = cv2.VideoCapture(str(original_path))
    reconstructed_cap = cv2.VideoCapture(str(reconstructed_path))
    values = []
    try:
        for index in range(frame_count):
            ok_original, original_frame = original_cap.read()
            ok_reconstructed, reconstructed_frame = reconstructed_cap.read()
            if not ok_original or not ok_reconstructed:
                break
            if index not in frame_indices:
                continue
            if original_frame.shape != reconstructed_frame.shape:
                reconstructed_frame = cv2.resize(reconstructed_frame, (original_frame.shape[1], original_frame.shape[0]), interpolation=cv2.INTER_LINEAR)
            diff = original_frame.astype(np.float32) / 255.0 - reconstructed_frame.astype(np.float32) / 255.0
            mse = float(np.mean(diff * diff))
            values.append(100.0 if mse <= 1e-12 else 20.0 * math.log10(1.0 / math.sqrt(mse)))
    finally:
        original_cap.release()
        reconstructed_cap.release()
    if not values:
        raise RuntimeError(f"No overlapping frames for PSNR: {original_path} and {reconstructed_path}")
    return _mean(values)


def _lpips(original, reconstructed, device):
    try:
        lpips = _import_external_lpips()
    except ImportError as exc:
        raise RuntimeError("LPIPS metric requires the `lpips` Python package") from exc

    import torch

    if not hasattr(_lpips, "loss_fn"):
        _lpips.loss_fn = lpips.LPIPS(net="alex", spatial=True).to(device).eval()
    with torch.no_grad():
        values = _lpips.loss_fn((original.to(device) * 2 - 1), (reconstructed.to(device) * 2 - 1))
    return float(values.mean().detach().cpu().item())


def _dists(original, reconstructed, device):
    import torch

    try:
        from DISTS_pytorch import DISTS
    except ImportError as exc:
        raise RuntimeError("DISTS metric requires the `DISTS_pytorch` Python package") from exc

    if not hasattr(_dists, "loss_fn"):
        _dists.loss_fn = DISTS().to(device).eval()
    with torch.no_grad():
        values = _dists.loss_fn(original.to(device), reconstructed.to(device))
    return float(values.mean().detach().cpu().item())


def _flop_tflops(height, width, frame_count):
    flops_path = repo_root / "GVC" / "Teletron2" / "examples" / "teleai" / "infer"
    sys.path.insert(0, str(flops_path))
    from flops import calculate_wan2_inp_flops

    clip_frames = 29
    num_clips = max(1, math.ceil(frame_count / clip_frames))
    result = calculate_wan2_inp_flops(H=height, W=width, T=min(frame_count, clip_frames), S=2, cfg_passes=1)
    return float(result["Total TFLOPs"]) * num_clips


def _fvd(original_videos, reconstructed_videos, device):
    import numpy as np
    import torch

    metrics_path = repo_root / "GVC" / "Teletron2" / "metrics" / "fvd"
    original_sys_path = list(sys.path)
    try:
        _prepend_sys_path(metrics_path)
        _prepend_sys_path(repo_root)
        cached_fvd = sys.modules.get("fvd")
        if cached_fvd is not None:
            cached_file = getattr(cached_fvd, "__file__", "") or ""
            cached_paths = [str(path) for path in getattr(cached_fvd, "__path__", [])]
            if str(metrics_path) not in cached_file and not any(str(metrics_path) in path for path in cached_paths):
                _drop_module_tree("fvd")
        try:
            from calculate_fvd import calculate_fvd
        except Exception as exc:
            raise RuntimeError(f"FVD metric could not import existing GVC FVD code from {metrics_path}: {exc}") from exc

        min_frames = min(video.shape[0] for video in original_videos + reconstructed_videos)
        if min_frames < 10:
            raise RuntimeError("FVD requires at least 10 decoded frames per video")
        original_batch = torch.stack([video[:min_frames] for video in original_videos], dim=0)
        reconstructed_batch = torch.stack([video[:min_frames] for video in reconstructed_videos], dim=0)
        result = calculate_fvd(original_batch, reconstructed_batch, torch.device(device), method="styleganv", only_final=True)
    finally:
        sys.path[:] = original_sys_path
    return float(np.mean(result["value"]))


def _metric_direction(metric):
    return "higher" if metric == "psnr" else "lower"


def main():
    import torch

    output_path.mkdir(parents=True, exist_ok=True)
    device = device_name or ("cuda" if torch.cuda.is_available() else "cpu")
    samples = []
    original_tensors = []
    reconstructed_tensors = []

    for item in payload["videos"]:
        original_path = Path(item["original"])
        reconstructed_path = processed_video_dir / f"{original_path.stem}.mp4"
        if not reconstructed_path.is_file():
            raise FileNotFoundError(f"Reconstructed video not found: {reconstructed_path}")

        original_info = _video_info(original_path)
        reconstructed_info = _video_info(reconstructed_path)
        row = {
            "video": original_path.name,
            "original_path": str(original_path),
            "reconstructed_path": str(reconstructed_path),
            "original": original_info,
            "reconstructed": reconstructed_info,
            "metrics": {},
        }
        if "bpp" in metrics:
            row["metrics"]["bpp"] = reconstructed_info["bpp"]
        if "kbps" in metrics:
            row["metrics"]["kbps"] = reconstructed_info["kbps"]
        if "flop" in metrics:
            row["metrics"]["flop_tflops"] = _flop_tflops(reconstructed_info["height"], reconstructed_info["width"], reconstructed_info["frame_count"])

        if "psnr" in metrics:
            row["metrics"]["psnr"] = _psnr_video(original_path, reconstructed_path)

        needs_tensors = any(metric in metrics for metric in ("lpips", "dists", "fvd"))
        if needs_tensors:
            original_tensor, reconstructed_tensor = _aligned_pair_tensors(original_path, reconstructed_path)
            if "lpips" in metrics:
                row["metrics"]["lpips"] = _lpips(original_tensor, reconstructed_tensor, device)
            if "dists" in metrics:
                row["metrics"]["dists"] = _dists(original_tensor, reconstructed_tensor, device)
            if "fvd" in metrics:
                original_tensors.append(original_tensor)
                reconstructed_tensors.append(reconstructed_tensor)

        samples.append(row)

    aggregate = {}
    scalar_keys = sorted({key for sample in samples for key in sample["metrics"] if key != "fvd"})
    for key in scalar_keys:
        values = [sample["metrics"].get(key) for sample in samples]
        aggregate[key] = {
            "mean": _mean(values),
            "std": _std(values),
            "direction": _metric_direction(key),
        }

    if "fvd" in metrics:
        fvd_value = _fvd(original_tensors, reconstructed_tensors, device)
        aggregate["fvd"] = {
            "mean": fvd_value,
            "std": None,
            "direction": "lower",
        }

    result = {
        "dataset": payload["dataset"],
        "metrics": metrics,
        "device": device,
        "num_videos": len(samples),
        "aggregate": aggregate,
    }
    (output_path / "quality_metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output_path / "quality_samples.jsonl").open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
'''
    worker_path.write_text(worker_code, encoding="utf-8")
    return worker_path


def _run_quality_eval(
    *,
    python: str,
    repo_root: Path,
    dataset: str,
    video_paths: list[Path],
    processed_hf_home: Path,
    output_path: Path,
    metrics: list[str],
    device: str | None,
    max_frames: int,
    frame_size: int,
) -> Path:
    if max_frames <= 0:
        raise ValueError("--quality-max-frames must be positive")
    if frame_size <= 0:
        raise ValueError("--quality-frame-size must be positive")

    output_path.mkdir(parents=True, exist_ok=True)
    payload_path = output_path / "gvc_quality_eval_payload.json"
    payload = {
        "repo_root": str(repo_root),
        "dataset": dataset,
        "videos": [{"original": str(path)} for path in video_paths],
        "processed_video_dir": str(_processed_video_dir(processed_hf_home)),
        "output_path": str(output_path),
        "metrics": metrics,
        "device": device,
        "max_frames": max_frames,
        "frame_size": frame_size,
    }
    payload_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    worker_path = _write_quality_worker(output_path)

    print("\n" + "=" * 40)
    print(f"Running quality eval: dataset={dataset}")
    print(f"metrics={', '.join(metrics)}")
    print(f"processed video dir={_processed_video_dir(processed_hf_home)}")
    print(f"output_path={output_path}")
    print("=" * 40)
    subprocess.run([python, str(worker_path), str(payload_path)], check=True)
    return output_path / "quality_metrics.json"


def _write_quality_report(
    *,
    output_root: Path,
    quality_output_path: Path,
    args: argparse.Namespace,
    gvc_ckpt_path: Path,
    processed_hf_home: Path,
) -> Path:
    metrics_file = quality_output_path / "quality_metrics.json"
    result = json.loads(metrics_file.read_text(encoding="utf-8"))
    rows = []
    for metric, values in sorted(result.get("aggregate", {}).items()):
        direction = "\u2191" if values.get("direction") == "higher" else "\u2193"
        rows.append(
            [
                metric,
                direction,
                _format_metric_value(values.get("mean")),
                _format_metric_value(values.get("std")),
            ]
        )

    report_path = output_root / "benchmark_report.md"
    report = [
        "# GVC Quality Benchmark Report",
        "",
        f"- Generated: {datetime.now().isoformat(timespec='seconds')}",
        f"- Dataset: `{args.dataset}`",
        f"- Benchmark mode: `quality`",
        f"- Username: `{args.username}`",
        f"- GVC model version: `{args.gvc_model_version}`",
        f"- Limit: `{args.limit or 'full dataset'}`",
        f"- GVC checkpoint: `{gvc_ckpt_path}`",
        f"- GVC sampling strategy: `{GVC_SAMPLING_STRATEGY}`",
        f"- GVC processed HF_HOME: `{processed_hf_home}`",
        f"- Quality metrics: `{', '.join(result.get('metrics', []))}`",
        f"- Quality device: `{result.get('device')}`",
        f"- Number of videos: `{result.get('num_videos')}`",
        f"- Metrics file: `{_relative_path(metrics_file, output_root)}`",
        "",
        "## Results",
        "",
        _markdown_table(["Metric", "Direction", "Mean", "Std"], rows),
    ]
    report_path.write_text("\n".join(report).rstrip() + "\n", encoding="utf-8")
    return report_path


def _saco_param_name(args: argparse.Namespace) -> str:
    return f"ds_{args.saco_gvc_steps}__dsr_{args.saco_down_stride_ratio}__qp_{args.saco_qp}"


def _nearest_teletron_root(path: Path) -> Path | None:
    for parent in path.resolve().parents:
        if (parent / "teletron").is_dir():
            return parent
    return None


def _prepare_saco_input_dir(video_paths: list[Path], work_root: Path) -> Path:
    input_dir = work_root / "saco_input_videos"
    input_dir.mkdir(parents=True, exist_ok=True)
    for video_path in video_paths:
        target = input_dir / video_path.name
        if target.exists() or target.is_symlink():
            continue
        try:
            target.symlink_to(video_path)
        except OSError:
            shutil.copy2(video_path, target)
    return input_dir


def _prepare_named_video_input_dir(video_paths: list[Path], work_root: Path, name: str) -> Path:
    input_dir = work_root / name
    input_dir.mkdir(parents=True, exist_ok=True)
    for video_path in video_paths:
        target = input_dir / video_path.name
        if target.exists() or target.is_symlink():
            continue
        try:
            target.symlink_to(video_path)
        except OSError:
            shutil.copy2(video_path, target)
    return input_dir


def _run_ultravideo_reconstruction(
    *,
    python: str,
    script_path: Path,
    video_paths: list[Path],
    work_root: Path,
    gvc_gpu_ids: str,
    gvc_ckpt_path: Path,
    args: argparse.Namespace,
) -> Path:
    if shutil.which("ffmpeg") is None:
        raise FileNotFoundError("ffmpeg is required for UltraVideo GVC reconstruction but was not found in PATH")
    if not script_path.is_file():
        raise FileNotFoundError(f"UltraVideo GVC script does not exist: {script_path}")
    if not gvc_ckpt_path.is_file():
        raise FileNotFoundError(f"GVC checkpoint does not exist: {gvc_ckpt_path}")

    output_root = work_root / "ultravideo_reconstruction"
    param_dir = output_root / _saco_param_name(args)
    work_dir = param_dir / "v_1"
    combined_json = work_dir / "combined.json"
    video_output_dir = work_dir / "video"
    expected_recons = [video_output_dir / f"{path.stem}_recon.mp4" for path in video_paths]
    if combined_json.is_file() and all(path.is_file() for path in expected_recons):
        print(f"UltraVideo reconstruction already exists, skipping: {combined_json}")
        return video_output_dir

    input_root = work_root / "ultravideo_input"
    input_v1 = _prepare_named_video_input_dir(video_paths, input_root, "v_1")
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = env.get("OPENBLAS_NUM_THREADS", "4")
    env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS", "4")
    env["TOKENIZERS_PARALLELISM"] = env.get("TOKENIZERS_PARALLELISM", "false")
    env["VIDEO_BASE"] = str(input_root)
    env["OUTPUT_ROOT"] = str(output_root)
    env["STEPS_LIST"] = str(args.saco_gvc_steps)
    env["DOWN_STRIDE_LIST"] = str(args.saco_down_stride_ratio)
    env["QP_LIST"] = str(args.saco_qp)
    env["VIDEO_START"] = "1"
    env["VIDEO_END"] = "1"
    env["GPU_IDS"] = gvc_gpu_ids
    env["MAX_FRAMES"] = str(args.saco_max_frames)
    env["CFG_SCALE"] = str(args.saco_cfg_scale)
    env["GVC_CKPT_PATH"] = str(gvc_ckpt_path)
    env["PYTHON"] = python

    teletron_root = _nearest_teletron_root(script_path)
    keyframe_cpp_build = script_path.parent / "third_party" / "keyframe_src" / "cpp" / "build"
    keyframe_cpp_paths = [str(path) for path in sorted(keyframe_cpp_build.glob("lib.*")) if any(path.glob("MLCodec_extensions_cpp*.so"))]
    python_paths = []
    if teletron_root is not None:
        python_paths.append(str(teletron_root))
    python_paths.extend(keyframe_cpp_paths)
    if python_paths:
        env["PYTHONPATH"] = os.pathsep.join([*python_paths, env.get("PYTHONPATH", "")]).rstrip(os.pathsep)

    print("\n" + "=" * 40)
    print("Running UltraVideo GVC reconstruction")
    print(f"script={script_path}")
    print(f"input_v1={input_v1}")
    print(f"output_root={output_root}")
    print(f"params={_saco_param_name(args)}")
    print(f"GVC checkpoint={gvc_ckpt_path}")
    print("=" * 40)
    subprocess.run(["bash", str(script_path)], cwd=str(script_path.parent), env=env, check=True)
    missing = [path for path in expected_recons if not path.is_file()]
    if missing:
        preview = "\n".join(f"- {path}" for path in missing[:20])
        if len(missing) > 20:
            preview += f"\n... and {len(missing) - 20} more"
        raise FileNotFoundError(f"UltraVideo reconstructed videos missing:\n{preview}")
    return video_output_dir


def _run_saco_reconstruction(
    *,
    python: str,
    script_path: Path,
    video_paths: list[Path],
    work_root: Path,
    gvc_gpu_ids: str,
    gvc_ckpt_path: Path,
    args: argparse.Namespace,
) -> Path:
    if shutil.which("ffmpeg") is None:
        raise FileNotFoundError("ffmpeg is required for SACo GVC reconstruction but was not found in PATH")
    if not script_path.is_file():
        raise FileNotFoundError(f"SACo GVC script does not exist: {script_path}")
    if not gvc_ckpt_path.is_file():
        raise FileNotFoundError(f"GVC checkpoint does not exist: {gvc_ckpt_path}")

    param_dir = work_root / "saco_reconstruction" / _saco_param_name(args)
    work_dir = param_dir / "v_1"
    combined_json = work_dir / "combined.json"
    video_output_dir = work_dir / "video"
    if combined_json.is_file() and video_output_dir.is_dir():
        print(f"SACo reconstruction already exists, skipping: {combined_json}")
        return video_output_dir

    input_dir = _prepare_saco_input_dir(video_paths, work_root)
    work_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        python,
        str(script_path),
        "--video_list_path",
        str(input_dir),
        "--work_dir",
        str(work_dir),
        "--down_stride_ratio",
        str(args.saco_down_stride_ratio),
        "--qp_i",
        str(args.saco_qp),
        "--qp_p",
        str(args.saco_qp),
        "--num_inference_steps",
        str(args.saco_gvc_steps),
        "--gpu_ids",
        args.gvc_gpu_ids,
        "--max_frames",
        str(args.saco_max_frames),
        "--cfg_scale",
        str(args.saco_cfg_scale),
        "--gvc-ckpt-path",
        str(gvc_ckpt_path),
    ]

    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = env.get("OPENBLAS_NUM_THREADS", "4")
    env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS", "4")
    env["TOKENIZERS_PARALLELISM"] = env.get("TOKENIZERS_PARALLELISM", "false")
    env["GVC_CKPT_PATH"] = str(gvc_ckpt_path)
    teletron_root = _nearest_teletron_root(script_path)
    keyframe_cpp_build = script_path.parent / "third_party" / "keyframe_src" / "cpp" / "build"
    keyframe_cpp_paths = [str(path) for path in sorted(keyframe_cpp_build.glob("lib.*")) if any(path.glob("MLCodec_extensions_cpp*.so"))]
    python_paths = []
    if teletron_root is not None:
        python_paths.append(str(teletron_root))
    python_paths.extend(keyframe_cpp_paths)
    if python_paths:
        env["PYTHONPATH"] = os.pathsep.join([*python_paths, env.get("PYTHONPATH", "")]).rstrip(os.pathsep)

    print("\n" + "=" * 40)
    print("Running SACo GVC reconstruction")
    print(f"script={script_path}")
    print(f"input_dir={input_dir}")
    print(f"work_dir={work_dir}")
    print(f"params={_saco_param_name(args)}")
    print(f"GVC checkpoint={gvc_ckpt_path}")
    print("=" * 40)
    subprocess.run(cmd, cwd=str(script_path.parent), env=env, check=True)
    return video_output_dir


def _run_saco_segmentation_eval(
    *,
    python: str,
    repo_root: Path,
    video_dir: Path,
    annotation: Path,
    sam3_model_dir: Path,
    sam3_eval_script: Path,
    output_path: Path,
    sam3_gpu_ids: str | None = None,
    force: bool = False,
) -> Path:
    sam3_eval = repo_root / "GVC" / "sam3_eval.py"
    if not sam3_eval.is_file():
        raise FileNotFoundError(f"SAM3 eval wrapper does not exist: {sam3_eval}")
    output_path.mkdir(parents=True, exist_ok=True)
    pred_output = output_path / "saco_veval_pred.json"
    result_output = output_path / "saco_veval_res.json"
    cmd = [
        python,
        str(sam3_eval),
        "--sam3-model-dir",
        str(sam3_model_dir),
        "--gt-annot-path",
        str(annotation),
        "--video-dir",
        str(video_dir),
        "--eval-script-path",
        str(sam3_eval_script),
        "--pred-output-path",
        str(pred_output),
        "--eval-res-output-path",
        str(result_output),
        "--python",
        python,
    ]
    if sam3_gpu_ids:
        cmd.extend(["--sam3-gpu-ids", sam3_gpu_ids])
    if force:
        cmd.append("--force")

    env = os.environ.copy()
    sam3_root = sam3_eval_script.parents[2]
    env["PYTHONPATH"] = str(sam3_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    print("\n" + "=" * 40)
    print("Running SACo SAM3 segmentation eval")
    print(f"video_dir={video_dir}")
    print(f"annotation={annotation}")
    print(f"output_path={output_path}")
    print(f"sam3_gpu_ids={sam3_gpu_ids or 'current CUDA device'}")
    print("=" * 40)
    subprocess.run(cmd, env=env, check=True)
    if not result_output.is_file():
        raise FileNotFoundError(f"SACo segmentation result was not generated: {result_output}")
    return result_output


def _run_ultravideo_caption_eval(
    *,
    python: str,
    eval_script: Path,
    video_dir: Path,
    caption_csv: Path,
    caption_model_path: Path,
    metrics: str,
    output_path: Path,
    force: bool = False,
    skip_inference: bool = False,
) -> Path:
    if not eval_script.is_file():
        raise FileNotFoundError(f"UltraVideo caption eval script does not exist: {eval_script}")
    if not caption_csv.is_file():
        raise FileNotFoundError(f"UltraVideo caption CSV does not exist: {caption_csv}")
    if not skip_inference and not caption_model_path.exists():
        raise FileNotFoundError(f"Caption model path does not exist: {caption_model_path}")

    output_path.mkdir(parents=True, exist_ok=True)
    pred_output = output_path / "generated_captions_nosample.json"
    result_output = output_path / "caption_eval_results_nosample.json"
    cmd = [
        python,
        str(eval_script),
        "--video-dir",
        str(video_dir),
        "--caption-csv",
        str(caption_csv),
        "--model-path",
        str(caption_model_path),
        "--pred-output-path",
        str(pred_output),
        "--eval-res-output-path",
        str(result_output),
        "--metrics",
        metrics,
    ]
    if force:
        cmd.append("--force")
    if skip_inference:
        cmd.append("--skip-inference")

    print("\n" + "=" * 40)
    print("Running UltraVideo caption eval")
    print(f"video_dir={video_dir}")
    print(f"caption_csv={caption_csv}")
    print(f"output_path={output_path}")
    print(f"caption_model_path={caption_model_path}")
    print("=" * 40)
    env = os.environ.copy()
    env["FORCE_QWENVL_VIDEO_READER"] = env.get("FORCE_QWENVL_VIDEO_READER", "decord")
    subprocess.run(cmd, env=env, check=True)
    if not result_output.is_file():
        raise FileNotFoundError(f"UltraVideo caption result was not generated: {result_output}")
    return result_output


def _flatten_metric_dict(value, prefix="") -> list[tuple[str, object]]:
    if isinstance(value, dict):
        rows = []
        for key, child in sorted(value.items()):
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            rows.extend(_flatten_metric_dict(child, child_prefix))
        return rows
    return [(prefix, value)]


def _load_caption_metrics(result_file: Path) -> dict:
    result = json.loads(result_file.read_text(encoding="utf-8"))
    metrics = result.get("metrics", result)
    return metrics if isinstance(metrics, dict) else {}


def _write_ultravideo_caption_report(
    *,
    output_root: Path,
    original_result_file: Path,
    reconstructed_result_file: Path,
    args: argparse.Namespace,
    ultravideo_paths: dict[str, Path],
    reconstructed_video_dir: Path,
    caption_model_path: Path,
) -> Path:
    original_metrics = _load_caption_metrics(original_result_file)
    reconstructed_metrics = _load_caption_metrics(reconstructed_result_file)
    rows = []
    for metric in sorted(set(original_metrics) | set(reconstructed_metrics)):
        original_value = original_metrics.get(metric)
        reconstructed_value = reconstructed_metrics.get(metric)
        rows.append(
            [
                metric,
                _format_metric_value(original_value),
                _format_metric_value(reconstructed_value),
                _performance_delta_value(original_value, reconstructed_value),
            ]
        )

    report_path = output_root / "benchmark_report.md"
    report = [
        "# GVC UltraVideo Caption Benchmark Report",
        "",
        f"- Generated: {datetime.now().isoformat(timespec='seconds')}",
        f"- Dataset: `{args.dataset}`",
        f"- Benchmark mode: `caption`",
        f"- Username: `{args.username}`",
        f"- GVC model version: `{args.gvc_model_version}`",
        f"- Limit: `{args.limit or 'full dataset'}`",
        f"- UltraVideo root: `{ultravideo_paths['root']}`",
        f"- UltraVideo video dir: `{ultravideo_paths['video_dir']}`",
        f"- UltraVideo caption CSV: `{ultravideo_paths['caption_csv']}`",
        f"- Reconstructed video dir: `{reconstructed_video_dir}`",
        f"- Caption model path: `{caption_model_path}`",
        f"- GVC params: `{_saco_param_name(args)}`",
        f"- Original result file: `{_relative_path(original_result_file, output_root)}`",
        f"- Reconstructed result file: `{_relative_path(reconstructed_result_file, output_root)}`",
        "",
        "## Results",
        "",
        "`性能变化` = `重建视频分数 - 原视频分数`.",
        "",
        _markdown_table(["Metric", "Original", "Reconstructed", "Delta"], rows),
    ]
    report_path.write_text("\n".join(report).rstrip() + "\n", encoding="utf-8")
    return report_path


def _write_saco_report(
    *,
    output_root: Path,
    result_file: Path,
    args: argparse.Namespace,
    saco_paths: dict[str, Path],
    video_dir: Path,
) -> Path:
    result = json.loads(result_file.read_text(encoding="utf-8"))
    dataset_results = result.get("dataset_results", result)
    rows = []
    for metric, value in _flatten_metric_dict(dataset_results):
        rows.append([metric, _format_metric_value(value)])

    report_path = output_root / "benchmark_report.md"
    report = [
        "# GVC SACo-VEval Segmentation Benchmark Report",
        "",
        f"- Generated: {datetime.now().isoformat(timespec='seconds')}",
        f"- Dataset: `{args.dataset}`",
        f"- Benchmark mode: `segmentation`",
        f"- Username: `{args.username}`",
        f"- GVC model version: `{args.gvc_model_version}`",
        f"- Limit: `{args.limit or 'full dataset'}`",
        f"- SACo root: `{saco_paths['root']}`",
        f"- SACo annotation: `{saco_paths['annotation']}`",
        f"- Reconstructed video dir: `{video_dir}`",
        f"- SAM3 model dir: `{saco_paths['sam3_model_dir']}`",
        f"- GVC params: `{_saco_param_name(args)}`",
        f"- Result file: `{_relative_path(result_file, output_root)}`",
        "",
        "## Results",
        "",
        _markdown_table(["Metric", "Value"], rows),
    ]
    report_path.write_text("\n".join(report).rstrip() + "\n", encoding="utf-8")
    return report_path


def _prepare_processed_hf_home(source_hf_home: Path, processed_hf_home: Path) -> Path:
    processed_hf_home.mkdir(parents=True, exist_ok=True)
    processed_data_dir = _processed_video_dir(processed_hf_home)
    processed_data_dir.mkdir(parents=True, exist_ok=True)

    for cache_name in ("datasets", "hub", "xet"):
        source_cache = source_hf_home / cache_name
        target_cache = processed_hf_home / cache_name
        if source_cache.exists() and not target_cache.exists():
            target_cache.symlink_to(source_cache, target_is_directory=source_cache.is_dir())

    return processed_data_dir


def _segment_files_for(segment_dir: Path, stem: str) -> list[Path]:
    prefix = f"{stem}_p"
    files = [
        path
        for path in segment_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() == ".mp4"
        and path.stem.startswith(prefix)
        and path.stem[len(prefix) :].isdigit()
    ]
    return sorted(files, key=lambda path: int(path.stem[len(prefix) :]))


def _run_gvc_worker_payload(python: str, payload_path: Path) -> subprocess.Popen:
    worker_code = r'''
import importlib.util
import json
import sys
from pathlib import Path

payload_path = Path(sys.argv[1])
payload = json.loads(payload_path.read_text(encoding="utf-8"))
gvc_script = Path(payload["gvc_script"])
sys.path.insert(0, str(gvc_script.parent))

spec = importlib.util.spec_from_file_location("daily_check_1_3b_v1_canny", gvc_script)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Could not import GVC script: {gvc_script}")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

module.run_inference_pipeline(
    video_list=[[path] for path in payload["videos"]],
    gpu_ids=[payload["gpu_id"]],
    canny_cnt=payload["canny_cnt"],
    save_dir=payload["save_dir"],
    enable_key_frame=payload["enable_key_frame"],
    ckpt_path=payload["gvc_ckpt_path"],
    qwen_aligned_sampling=payload.get("qwen_aligned_sampling", False),
)
'''
    return subprocess.Popen([python, "-c", worker_code, str(payload_path)])


def _run_gvc_preprocess(
    *,
    python: str,
    dataset: str,
    source_hf_home: Path,
    processed_hf_home: Path,
    gvc_script: Path,
    gvc_ckpt_path: Path,
    gvc_gpu_ids: str,
    gvc_canny_cnt: int,
    gvc_enable_key_frame: bool,
    work_root: Path,
    video_paths: list[Path],
    qwen_aligned_sampling: bool,
) -> None:
    if not gvc_script.is_file():
        raise FileNotFoundError(f"GVC script does not exist: {gvc_script}")
    if not gvc_ckpt_path.is_file():
        raise FileNotFoundError(f"GVC checkpoint does not exist: {gvc_ckpt_path}")
    if shutil.which("ffmpeg") is None:
        raise FileNotFoundError("ffmpeg is required for merging GVC video segments but was not found in PATH")

    segment_dir = work_root / "segments"
    concat_dir = work_root / "concat_lists"
    payload_dir = work_root / "worker_payloads"
    segment_dir.mkdir(parents=True, exist_ok=True)
    concat_dir.mkdir(parents=True, exist_ok=True)
    payload_dir.mkdir(parents=True, exist_ok=True)
    processed_data_dir = _prepare_processed_hf_home(source_hf_home, processed_hf_home)
    _validate_unique_video_stems(video_paths)
    missing_outputs = [path for path in video_paths if not (processed_data_dir / f"{path.stem}.mp4").exists()]
    needs_gvc = missing_outputs

    print("\n" + "=" * 40)
    print("Preparing GVC-processed videos")
    print(f"dataset={dataset}")
    print(f"source HF_HOME={source_hf_home}")
    print(f"processed HF_HOME={processed_hf_home}")
    print(f"processed video dir={processed_data_dir}")
    print(f"segments={segment_dir}")
    print(f"GVC checkpoint={gvc_ckpt_path}")
    print(f"Source videos: {len(video_paths)}")
    print(f"Already merged GVC videos: {len(video_paths) - len(missing_outputs)}")
    print(f"Videos requiring GVC segment generation: {len(needs_gvc)}")
    print("=" * 40)

    if needs_gvc:
        gpu_ids = [int(item.strip()) for item in gvc_gpu_ids.split(",") if item.strip()]
        if not gpu_ids:
            raise ValueError("--gvc-gpu-ids must contain at least one GPU id")
        active_gpu_ids = gpu_ids[: min(len(gpu_ids), len(needs_gvc))]
        groups = [[] for _ in active_gpu_ids]
        for index, video_path in enumerate(needs_gvc):
            groups[index % len(active_gpu_ids)].append(str(video_path))

        processes = []
        for rank, (gpu_id, group) in enumerate(zip(active_gpu_ids, groups)):
            if not group:
                continue
            payload_path = payload_dir / f"gvc_worker_rank{rank}_gpu{gpu_id}.json"
            payload = {
                "gvc_script": str(gvc_script),
                "gvc_ckpt_path": str(gvc_ckpt_path),
                "videos": group,
                "gpu_id": gpu_id,
                "canny_cnt": gvc_canny_cnt,
                "save_dir": str(segment_dir),
                "enable_key_frame": gvc_enable_key_frame,
                "qwen_aligned_sampling": qwen_aligned_sampling,
            }
            payload_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            print(f"Starting GVC worker rank {rank} on GPU {gpu_id}: {len(group)} videos")
            processes.append((rank, gpu_id, _run_gvc_worker_payload(python, payload_path)))

        failed_workers = []
        for rank, gpu_id, process in processes:
            return_code = process.wait()
            if return_code != 0:
                failed_workers.append((rank, gpu_id, return_code))
        if failed_workers:
            detail = ", ".join(f"rank {rank} gpu {gpu_id} exit {return_code}" for rank, gpu_id, return_code in failed_workers)
            raise RuntimeError(f"GVC worker failure: {detail}")

    failed = []
    merged_count = 0
    for video_path in video_paths:
        final_path = processed_data_dir / f"{video_path.stem}.mp4"
        if final_path.exists() and final_path.stat().st_size > 0:
            continue

        segments = _segment_files_for(segment_dir, video_path.stem)
        if not segments:
            failed.append((video_path, "no GVC segments"))
            continue

        list_file = concat_dir / f"{video_path.stem}.txt"
        with list_file.open("w", encoding="utf-8") as handle:
            for segment in segments:
                handle.write(f"file '{segment.resolve()}'\n")

        tmp_path = final_path.with_suffix(".tmp.mp4")
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
            "-c",
            "copy",
            str(tmp_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            failed.append((video_path, result.stderr.strip() or "ffmpeg concat failed"))
            if tmp_path.exists():
                tmp_path.unlink()
            continue

        tmp_path.replace(final_path)
        merged_count += 1

    if failed:
        preview = "\n".join(f"- {path}: {reason}" for path, reason in failed[:20])
        if len(failed) > 20:
            preview += f"\n... and {len(failed) - 20} more"
        raise RuntimeError(f"Failed to prepare {len(failed)} processed videos:\n{preview}")

    print(f"Merged new GVC videos: {merged_count}")
    print(f"Processed data directory: {processed_data_dir}")


def run_gvc_benchmark(args: argparse.Namespace) -> None:
    repo_root = _repo_root()
    _fill_interactive_args(args, repo_root)
    source_hf_home = Path(args.hf_home).expanduser().resolve()
    gvc_script = _default_gvc_script(repo_root)
    gvc_ckpt_path = Path(args.gvc_ckpt_path).expanduser().resolve()
    mode = _dataset_mode(args.dataset)

    if mode == "caption":
        args.output_dataset_name = args.dataset
        args.output_model_name = CAPTION_BENCHMARK_MODEL_NAME
        output_root = _resolve_output_root(args.output_root, repo_root, args.username, args.gvc_model_version, args.output_dataset_name, args.output_model_name)
        work_root = output_root / "gvc_processed_dataset"
        eval_output_path = output_root / "caption_eval"
        output_root.mkdir(parents=True, exist_ok=True)

        if args.dataset != "ultravideo":
            raise ValueError(f"Unsupported caption dataset: {args.dataset}")
        ultravideo_paths = _resolve_ultravideo_paths(args, repo_root)
        video_paths = _collect_ultravideo_v1_paths(ultravideo_paths["video_dir"], ultravideo_paths["caption_csv"], args.limit)
        reconstructed_video_dir = _run_ultravideo_reconstruction(
            python=args.python,
            script_path=ultravideo_paths["gvc_script"],
            video_paths=video_paths,
            work_root=work_root,
            gvc_gpu_ids=args.gvc_gpu_ids,
            gvc_ckpt_path=gvc_ckpt_path,
            args=args,
        )
        caption_model_path = Path(args.caption_model_path).expanduser().resolve()
        original_result_file = _run_ultravideo_caption_eval(
            python=args.python,
            eval_script=ultravideo_paths["caption_eval_script"],
            video_dir=ultravideo_paths["video_dir"],
            caption_csv=ultravideo_paths["caption_csv"],
            caption_model_path=caption_model_path,
            metrics=args.caption_metrics,
            output_path=eval_output_path / "original",
            force=args.caption_force,
            skip_inference=args.caption_skip_inference,
        )
        reconstructed_result_file = _run_ultravideo_caption_eval(
            python=args.python,
            eval_script=ultravideo_paths["caption_eval_script"],
            video_dir=reconstructed_video_dir,
            caption_csv=ultravideo_paths["caption_csv"],
            caption_model_path=caption_model_path,
            metrics=args.caption_metrics,
            output_path=eval_output_path / "reconstructed",
            force=args.caption_force,
            skip_inference=args.caption_skip_inference,
        )
        report_path = _write_ultravideo_caption_report(
            output_root=output_root,
            original_result_file=original_result_file,
            reconstructed_result_file=reconstructed_result_file,
            args=args,
            ultravideo_paths=ultravideo_paths,
            reconstructed_video_dir=reconstructed_video_dir,
            caption_model_path=caption_model_path,
        )

        print("\n" + "=" * 40)
        print("GVC UltraVideo caption benchmark complete")
        print(f"Caption eval output: {eval_output_path}")
        print(f"Reconstructed videos: {reconstructed_video_dir}")
        print(f"Markdown report: {report_path}")
        print("=" * 40)
        return

    if mode == "quality":
        args.output_dataset_name = args.dataset
        args.output_model_name = QUALITY_BENCHMARK_MODEL_NAME
        output_root = _resolve_output_root(args.output_root, repo_root, args.username, args.gvc_model_version, args.output_dataset_name, args.output_model_name)
        work_root = output_root / "gvc_processed_dataset"
        processed_hf_home = work_root / "hf_home"
        quality_output_path = output_root / "quality_eval"
        output_root.mkdir(parents=True, exist_ok=True)

        if args.dataset != "ultravideo":
            raise ValueError(f"Unsupported quality dataset: {args.dataset}")
        video_paths = _collect_ultravideo_paths(args.ultravideo_root, source_hf_home, args.limit)

        _run_gvc_preprocess(
            python=args.python,
            dataset=args.dataset,
            source_hf_home=source_hf_home,
            processed_hf_home=processed_hf_home,
            gvc_script=gvc_script,
            gvc_ckpt_path=gvc_ckpt_path,
            gvc_gpu_ids=args.gvc_gpu_ids,
            gvc_canny_cnt=DEFAULT_GVC_CANNY_CNT,
            gvc_enable_key_frame=args.gvc_enable_key_frame,
            work_root=work_root,
            video_paths=video_paths,
            qwen_aligned_sampling=False,
        )

        metrics = _parse_quality_metrics(args.quality_metrics)
        _run_quality_eval(
            python=args.python,
            repo_root=repo_root,
            dataset=args.dataset,
            video_paths=video_paths,
            processed_hf_home=processed_hf_home,
            output_path=quality_output_path,
            metrics=metrics,
            device=args.quality_device,
            max_frames=args.quality_max_frames,
            frame_size=args.quality_frame_size,
        )

        report_path = _write_quality_report(
            output_root=output_root,
            quality_output_path=quality_output_path,
            args=args,
            gvc_ckpt_path=gvc_ckpt_path,
            processed_hf_home=processed_hf_home,
        )

        print("\n" + "=" * 40)
        print("GVC quality benchmark complete")
        print(f"Quality eval output: {quality_output_path}")
        print(f"GVC processed HF_HOME: {processed_hf_home}")
        print(f"Markdown report: {report_path}")
        print("=" * 40)
        return

    if mode == "segmentation":
        args.output_dataset_name = args.dataset
        args.output_model_name = SEGMENTATION_BENCHMARK_MODEL_NAME
        output_root = _resolve_output_root(args.output_root, repo_root, args.username, args.gvc_model_version, args.output_dataset_name, args.output_model_name)
        work_root = output_root / "gvc_processed_dataset"
        eval_output_path = output_root / "segmentation_eval"
        output_root.mkdir(parents=True, exist_ok=True)

        if args.dataset != "saco_veval":
            raise ValueError(f"Unsupported segmentation dataset: {args.dataset}")
        saco_paths = _resolve_saco_paths(args, repo_root)
        video_paths = _collect_saco_video_paths(saco_paths["video_dir"], saco_paths["annotation"], args.limit)
        reconstructed_video_dir = _run_saco_reconstruction(
            python=args.python,
            script_path=saco_paths["gvc_script"],
            video_paths=video_paths,
            work_root=work_root,
            gvc_gpu_ids=args.gvc_gpu_ids,
            gvc_ckpt_path=gvc_ckpt_path,
            args=args,
        )
        result_file = _run_saco_segmentation_eval(
            python=args.python,
            repo_root=repo_root,
            video_dir=reconstructed_video_dir,
            annotation=saco_paths["annotation"],
            sam3_model_dir=saco_paths["sam3_model_dir"],
            sam3_eval_script=saco_paths["sam3_eval_script"],
            output_path=eval_output_path,
            sam3_gpu_ids=args.sam3_gpu_ids,
        )
        report_path = _write_saco_report(
            output_root=output_root,
            result_file=result_file,
            args=args,
            saco_paths=saco_paths,
            video_dir=reconstructed_video_dir,
        )

        print("\n" + "=" * 40)
        print("GVC segmentation benchmark complete")
        print(f"Segmentation eval output: {eval_output_path}")
        print(f"Reconstructed video dir: {reconstructed_video_dir}")
        print(f"Markdown report: {report_path}")
        print("=" * 40)
        return

    _apply_task_model_defaults(args)
    output_root = _resolve_output_root(args.output_root, repo_root, args.username, args.gvc_model_version, args.output_dataset_name, args.output_model_name)
    work_root = output_root / "gvc_processed_dataset"
    processed_hf_home = work_root / "hf_home"
    model_args = _build_model_args(args)
    eval_output_path = output_root / "combined_eval"

    output_root.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 40, flush=True)
    print("Loading task metadata and collecting source video paths", flush=True)
    print(f"dataset={args.dataset}", flush=True)
    print(f"model={args.model}", flush=True)
    print(f"limit={args.limit or 'full dataset'}", flush=True)
    print(f"HF_HOME={source_hf_home}", flush=True)
    print("=" * 40, flush=True)

    previous_hf_home = os.environ.get("HF_HOME")
    os.environ["HF_HOME"] = str(source_hf_home)
    try:
        video_paths = _collect_task_video_paths(_task_names(args.dataset), args.limit, args.include_path, args.model)
    finally:
        if previous_hf_home is None:
            os.environ.pop("HF_HOME", None)
        else:
            os.environ["HF_HOME"] = previous_hf_home

    _run_gvc_preprocess(
        python=args.python,
        dataset=args.dataset,
        source_hf_home=source_hf_home,
        processed_hf_home=processed_hf_home,
        gvc_script=gvc_script,
        gvc_ckpt_path=gvc_ckpt_path,
        gvc_gpu_ids=args.gvc_gpu_ids,
        gvc_canny_cnt=DEFAULT_GVC_CANNY_CNT,
        gvc_enable_key_frame=args.gvc_enable_key_frame,
        work_root=work_root,
        video_paths=video_paths,
        qwen_aligned_sampling=True,
    )

    _run_combined_eval(
        python=args.python,
        hf_home=source_hf_home,
        processed_hf_home=processed_hf_home,
        output_path=eval_output_path,
        model=args.model,
        model_args=model_args,
        dataset=args.dataset,
        include_path=args.include_path,
        batch_size=args.batch_size,
        limit=args.limit,
        num_processes=args.eval_num_processes,
        port=args.eval_port,
        force_qwenvl_video_reader=args.force_qwenvl_video_reader,
    )

    report_path = _write_benchmark_report(
        output_root=output_root,
        eval_output_path=eval_output_path,
        args=args,
        model_args=model_args,
        gvc_ckpt_path=gvc_ckpt_path,
        processed_hf_home=processed_hf_home,
    )

    print("\n" + "=" * 40)
    print("GVC benchmark complete")
    print(f"Combined eval output: {eval_output_path}")
    print(f"GVC processed HF_HOME: {processed_hf_home}")
    print(f"Markdown report: {report_path}")
    print("=" * 40)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="gvc-benchmark",
        description="Run a benchmark on original videos and GVC-processed videos",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    _add_gvc_benchmark_arguments(parser)
    args = parser.parse_args()
    _print_gvc_benchmark_banner(no_banner=args.no_banner)
    run_gvc_benchmark(args)


if __name__ == "__main__":
    main()
