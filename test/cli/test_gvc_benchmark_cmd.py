import pytest

import json

from lmms_eval.cli.gvc_benchmark_cmd import _add_gvc_benchmark_arguments, _apply_task_model_defaults, _benchmark_name, _collect_saco_video_paths, _collect_ultravideo_v1_paths, _dataset_mode, _fill_interactive_args, _model_output_name, _parse_dataset_selection, _parse_quality_metrics, _prompt_dataset_choice_menu, _prompt_model_preset, _resolve_ultravideo_paths


def test_parse_dataset_selection_by_number():
    assert _parse_dataset_selection("1", ["videomme"]) == "videomme"


def test_parse_dataset_selection_by_name_case_insensitive():
    assert _parse_dataset_selection("VideoMME", ["videomme"]) == "videomme"


def test_parse_dataset_selection_supports_ultravideo():
    assert _parse_dataset_selection("UltraVideo", ["videomme", "ultravideo"]) == "ultravideo"


def test_parse_dataset_selection_supports_saco_veval():
    assert _parse_dataset_selection("saco_veval", ["videomme", "ultravideo", "saco_veval"]) == "saco_veval"


def test_parse_dataset_selection_deduplicates_multiple_values():
    assert _parse_dataset_selection("1, videomme", ["videomme"]) == "videomme"


def test_parse_dataset_selection_rejects_unknown_dataset():
    with pytest.raises(ValueError, match="unsupported dataset"):
        _parse_dataset_selection("unknown", ["videomme"])


def test_parse_dataset_selection_rejects_out_of_range_number():
    with pytest.raises(ValueError, match="out of range"):
        _parse_dataset_selection("2", ["videomme"])


def test_prompt_dataset_choice_menu_returns_none_without_tty(monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setattr("sys.stdout.isatty", lambda: False)

    assert _prompt_dataset_choice_menu("videomme") is None


def test_benchmark_name_uses_pretrained_leaf_name():
    model_name = _model_output_name("qwen3_vl", "/models/Qwen3-VL-30B-A3B-Instruct")

    assert model_name == "Qwen3-VL-30B-A3B-Instruct"
    assert _benchmark_name("videomme", model_name) == "videomme+Qwen3-VL-30B-A3B-Instruct"


def test_dataset_mode_caption_for_ultravideo():
    assert _dataset_mode("ultravideo") == "caption"


def test_dataset_mode_segmentation_for_saco_veval():
    assert _dataset_mode("saco_veval") == "segmentation"


def test_parse_quality_metrics_deduplicates_and_validates():
    assert _parse_quality_metrics("psnr,bpp,psnr") == ["psnr", "bpp"]
    with pytest.raises(ValueError, match="unsupported quality metric"):
        _parse_quality_metrics("psnr,unknown")


def test_fill_interactive_args_does_not_prompt_for_model_or_pretrained(monkeypatch, tmp_path):
    import argparse

    parser = argparse.ArgumentParser()
    _add_gvc_benchmark_arguments(parser)
    args = parser.parse_args([])

    ckpt_path = tmp_path / "gvc.pt"
    ckpt_path.write_bytes(b"checkpoint")
    answers = iter(
        [
            "alice",
            "20260619",
            str(ckpt_path),
            "",
        ]
    )
    prompts = []

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("lmms_eval.cli.gvc_benchmark_cmd._prompt_dataset_choice", lambda default=None: default)
    monkeypatch.setattr("lmms_eval.cli.gvc_benchmark_cmd._prompt_model_preset", lambda dataset, include_path, default=None: "qwen3-vl-8b")

    def fake_input(prompt):
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", fake_input)

    _fill_interactive_args(args, tmp_path)

    assert args.model is None
    assert args.pretrained is None
    assert args.model_preset == "qwen3-vl-8b"
    assert not any(prompt.startswith("model") for prompt in prompts)
    assert not any(prompt.startswith("pretrained model path") for prompt in prompts)


def test_fill_interactive_args_quality_dataset_does_not_prompt_model_preset(monkeypatch, tmp_path):
    import argparse

    parser = argparse.ArgumentParser()
    _add_gvc_benchmark_arguments(parser)
    args = parser.parse_args(["--dataset", "ultravideo"])

    ckpt_path = tmp_path / "gvc.pt"
    ckpt_path.write_bytes(b"checkpoint")
    answers = iter(["alice", "20260619", str(ckpt_path), ""])

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("lmms_eval.cli.gvc_benchmark_cmd._prompt_dataset_choice", lambda default=None: "ultravideo")

    def fail_prompt_model_preset(dataset, include_path, default=None):
        raise AssertionError("quality datasets should not prompt for VLM model preset")

    monkeypatch.setattr("lmms_eval.cli.gvc_benchmark_cmd._prompt_model_preset", fail_prompt_model_preset)
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))

    _fill_interactive_args(args, tmp_path)

    assert args.dataset == "ultravideo"
    assert args.model_preset is None


def test_fill_interactive_args_segmentation_dataset_does_not_prompt_model_preset(monkeypatch, tmp_path):
    import argparse

    parser = argparse.ArgumentParser()
    _add_gvc_benchmark_arguments(parser)
    args = parser.parse_args(["--dataset", "saco_veval"])

    ckpt_path = tmp_path / "gvc.pt"
    ckpt_path.write_bytes(b"checkpoint")
    answers = iter(["alice", "20260619", str(ckpt_path), ""])

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("lmms_eval.cli.gvc_benchmark_cmd._prompt_dataset_choice", lambda default=None: "saco_veval")

    def fail_prompt_model_preset(dataset, include_path, default=None):
        raise AssertionError("segmentation datasets should not prompt for VLM model preset")

    monkeypatch.setattr("lmms_eval.cli.gvc_benchmark_cmd._prompt_model_preset", fail_prompt_model_preset)
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))

    _fill_interactive_args(args, tmp_path)

    assert args.dataset == "saco_veval"
    assert args.model_preset is None


def test_collect_saco_video_paths_filters_annotation_and_limit(tmp_path):
    video_dir = tmp_path / "v_1"
    video_dir.mkdir()
    (video_dir / "a.mp4").write_bytes(b"a")
    (video_dir / "b.mp4").write_bytes(b"b")
    (video_dir / "unused.mp4").write_bytes(b"unused")
    annotation = tmp_path / "ann.json"
    annotation.write_text(json.dumps({"videos": [{"video_name": "a"}, {"video_name": "b"}]}), encoding="utf-8")

    paths = _collect_saco_video_paths(video_dir, annotation, "1")

    assert [path.name for path in paths] == ["a.mp4"]


def test_collect_ultravideo_v1_paths_filters_caption_csv_and_limit(tmp_path):
    video_dir = tmp_path / "v_1"
    video_dir.mkdir()
    (video_dir / "a.mp4").write_bytes(b"a")
    (video_dir / "b.mp4").write_bytes(b"b")
    (video_dir / "unused.mp4").write_bytes(b"unused")
    caption_csv = tmp_path / "short.csv"
    caption_csv.write_text("clip_id,Detailed Description\na.mp4,A\nb.mp4,B\n", encoding="utf-8")

    paths = _collect_ultravideo_v1_paths(video_dir, caption_csv, "1")

    assert [path.name for path in paths] == ["a.mp4"]


def test_resolve_ultravideo_paths_defaults_to_v1_and_short_csv(tmp_path):
    import argparse

    root = tmp_path / "UltraVideo"
    video_dir = root / "v_1"
    video_dir.mkdir(parents=True)
    caption_csv = root / "short.csv"
    caption_csv.write_text("clip_id,Detailed Description\n", encoding="utf-8")
    gvc_script = tmp_path / "run_all_combos-yc-videoufo.sh"
    gvc_script.write_text("#!/bin/bash\n", encoding="utf-8")
    eval_script = tmp_path / "eval_caption.py"
    eval_script.write_text("print('ok')\n", encoding="utf-8")
    args = argparse.Namespace(
        ultravideo_root=str(root),
        ultravideo_video_dir=None,
        ultravideo_caption_csv=None,
        ultravideo_gvc_script=str(gvc_script),
        ultravideo_caption_eval_script=str(eval_script),
    )

    paths = _resolve_ultravideo_paths(args, tmp_path)

    assert paths["video_dir"] == video_dir.resolve()
    assert paths["caption_csv"] == caption_csv.resolve()


def _preset_defaults():
    return {
        "limit": None,
        "model_presets": {
            "qwen3-vl-8b": {
                "model": "qwen3_vl",
                "pretrained": "/models/qwen3-vl-8b",
                "max_pixels": "12845056",
                "interleave_visuals": False,
                "eval_batch_size": "1",
                "eval_num_processes": 8,
            },
            "qwen3-vl-30b-a3b": {
                "model": "qwen3_vl",
                "pretrained": "/models/Qwen3-VL-30B-A3B-Instruct",
                "max_pixels": "12845056",
                "interleave_visuals": False,
                "eval_batch_size": "1",
                "eval_num_processes": 1,
            },
        },
    }


def test_prompt_model_preset_uses_task_file_defaults(monkeypatch):
    answers = iter(["2"])
    prompts = []

    monkeypatch.setattr("lmms_eval.cli.gvc_benchmark_cmd._gvc_benchmark_defaults_from_task_files", lambda task_names, include_path: _preset_defaults())

    def fail_task_manager_path(task_names, include_path, model_name):
        raise AssertionError("TaskManager path should not be used for prompt-only preset selection")

    monkeypatch.setattr("lmms_eval.cli.gvc_benchmark_cmd._gvc_benchmark_defaults_from_tasks", fail_task_manager_path)

    def fake_input(prompt):
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", fake_input)

    assert _prompt_model_preset("videomme", None) == "qwen3-vl-30b-a3b"
    assert prompts == ["model preset number/name: "]


def test_apply_task_model_defaults_requires_preset_for_multiple_presets(monkeypatch):
    import argparse

    parser = argparse.ArgumentParser()
    _add_gvc_benchmark_arguments(parser)
    args = parser.parse_args(["--dataset", "videomme"])

    monkeypatch.setattr("lmms_eval.cli.gvc_benchmark_cmd._gvc_benchmark_defaults_from_tasks", lambda task_names, include_path, model_name: _preset_defaults())

    with pytest.raises(ValueError, match="--model-preset is required"):
        _apply_task_model_defaults(args)


def test_apply_task_model_preset_8b(monkeypatch):
    import argparse

    parser = argparse.ArgumentParser()
    _add_gvc_benchmark_arguments(parser)
    args = parser.parse_args(["--dataset", "videomme", "--model-preset", "qwen3-vl-8b"])

    monkeypatch.setattr("lmms_eval.cli.gvc_benchmark_cmd._gvc_benchmark_defaults_from_tasks", lambda task_names, include_path, model_name: _preset_defaults())

    _apply_task_model_defaults(args)

    assert args.model == "qwen3_vl"
    assert args.model_preset == "qwen3-vl-8b"
    assert args.pretrained == "/models/qwen3-vl-8b"
    assert args.max_pixels == "12845056"
    assert args.limit is None
    assert args.batch_size == "1"
    assert args.eval_num_processes == 8
    assert args.output_dataset_name == "videomme"
    assert args.output_model_name == "qwen3-vl-8b"
    assert args.model_args == "pretrained=/models/qwen3-vl-8b,max_pixels=12845056,interleave_visuals=False"


def test_apply_task_model_preset_override(monkeypatch):
    import argparse

    parser = argparse.ArgumentParser()
    _add_gvc_benchmark_arguments(parser)
    args = parser.parse_args(["--dataset", "videomme", "--model-preset", "qwen3-vl-30b-a3b"])

    monkeypatch.setattr("lmms_eval.cli.gvc_benchmark_cmd._gvc_benchmark_defaults_from_tasks", lambda task_names, include_path, model_name: _preset_defaults())

    _apply_task_model_defaults(args)

    assert args.model_preset == "qwen3-vl-30b-a3b"
    assert args.pretrained == "/models/Qwen3-VL-30B-A3B-Instruct"
    assert args.eval_num_processes == 1
    assert args.output_dataset_name == "videomme"
    assert args.output_model_name == "Qwen3-VL-30B-A3B-Instruct"


def test_apply_task_limit_default(monkeypatch):
    import argparse

    parser = argparse.ArgumentParser()
    _add_gvc_benchmark_arguments(parser)
    args = parser.parse_args(["--dataset", "custom_task"])
    defaults = {
        "model": "qwen3_vl",
        "pretrained": "/models/qwen3-vl",
        "limit": 8,
    }

    monkeypatch.setattr("lmms_eval.cli.gvc_benchmark_cmd._gvc_benchmark_defaults_from_tasks", lambda task_names, include_path, model_name: defaults)

    _apply_task_model_defaults(args)

    assert args.limit == "8"
