"""Protocol 1: Prism's schema-2 Hadamard pack -> mlx-lm text inference.

The package's own vision_artifact loader applies the author's Packed layers.
Only its language model is exposed to Chat. No image/tool support is advertised.
The obsolete requires_runtime field in this schema points to the schema-1 loader;
never dispatch to that path or load these weights as ordinary affine Qwen weights.
"""
import importlib.util
import json
import pathlib
import re
import sys


def load_text(directory):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.tokenizer_utils import load as load_tokenizer

    directory = pathlib.Path(directory)
    config = json.loads((directory / "config.json").read_text())
    contract = json.loads((directory / "hadamard.json").read_text())
    required = {"prism.hadamard.version": 1,
                "prism.hadamard.transform": "normalized-sylvester-walsh-hadamard",
                "prism.hadamard.axis": "input-last-dimension",
                "prism.hadamard.sign_mode": "explicit",
                "prism.hadamard.block_size": 1024, "prism.hadamard.gdn_v_grouped": True}
    if any(contract.get(k) != v for k, v in required.items()):
        raise ValueError("unsupported_hadamard_contract")
    records = config.get("modules", [])
    if not records or len(records) > 4096:
        raise ValueError("invalid_packed_modules")
    seen = set()
    for record in records:
        name = record.get("path", "")
        if (not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*(?:\.(?:[A-Za-z][A-Za-z0-9_]*|[0-9]+))*", name)
                or name in seen or record.get("dtype") != "float16"
                or type(record.get("embedding")) is not bool
                or record.get("block") not in (0, 512, 1024, 2048, 4096)):
            raise ValueError("invalid_packed_record")
        seen.add(name)
    expected_names = {"language_model." + r["path"] + ".weight" for r in records if r["block"] and not r["embedding"]}
    inverse_names = {"language_model." + r["path"] + ".weight" for r in records if r["block"] and r["embedding"]}
    if (set(contract.get("prism.hadamard.weight_names", [])) != expected_names
            or set(contract.get("prism.hadamard.inverse_weight_names", [])) != inverse_names):
        raise ValueError("hadamard_manifest_mismatch")
    # Imports are permitted only after the app's exact-package consent. Fixed
    # filenames prevent the stale config field from selecting another loader.
    runtime = directory / "runtime"
    for name in ("runtime.py", "vision_artifact.py"):
        file = runtime / name
        if file.is_symlink() or not file.is_file() or file.stat().st_size > 2 * 1024 * 1024:
            raise ValueError("invalid_package_runtime")
    sys.path.insert(0, str(runtime))
    spec = importlib.util.spec_from_file_location("llmmini_prism_artifact", runtime / "vision_artifact.py")
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)

    # Validate affine/transform storage before the author's strict weight load.
    from mlx_vlm.models.qwen3_5 import Model, ModelConfig
    prototype = Model(ModelConfig.from_dict(config)).language_model
    expected_shapes = []
    for record in records:
        target = prototype
        for part in record["path"].split("."):
            target = target[int(part)] if part.isdigit() else getattr(target, part)
        if not isinstance(target, (nn.Linear, nn.Embedding)) or record["embedding"] != isinstance(target, nn.Embedding):
            raise ValueError("packed_layer_kind_mismatch")
        expected_shapes.append(target.weight.shape)
    del prototype
    expected_shapes = iter(expected_shapes)
    original_packed = loader.Packed

    def checked_packed(arrays, block, signs, embedding, dtype):
        weight, scales, biases = arrays
        if weight.ndim != 2 or weight.dtype != mx.uint32:
            raise ValueError("invalid_packed_storage")
        rows, packed_width = weight.shape
        width = packed_width * 16
        if (rows, width) != next(expected_shapes):
            raise ValueError("packed_layer_shape_mismatch")
        if width % 128 or scales.shape != (rows, width // 128) or biases.shape != scales.shape:
            raise ValueError("invalid_affine_dimensions")
        if any(a.dtype not in (mx.float16, mx.float32, mx.bfloat16)
               or not mx.all(mx.isfinite(a)).item() for a in (scales, biases)):
            raise ValueError("invalid_affine_parameters")
        if block:
            if width % block or signs is None or signs.shape != (width,):
                raise ValueError("invalid_transform_dimensions")
        elif signs is not None:
            raise ValueError("unexpected_sign_vector")
        return original_packed(arrays, block, signs, embedding, dtype)

    loader.Packed = checked_packed
    model, _, loaded_config = loader.load_vl_model(directory, load_processor=False)

    class TextModel(nn.Module):
        def __init__(self, language):
            super().__init__()
            self.language = language

        def __call__(self, inputs, cache=None):
            return self.language(inputs, cache=cache).logits

        def make_cache(self):
            return self.language.make_cache()

        @property
        def layers(self):
            return self.language.layers

    text = TextModel(model.language_model)
    # Keep the package template verbatim, including thinking controls and history.
    # Match the author's processor: the tokenizer's im_end ends a turn. The
    # text_config EOS is endoftext and would emit subsequent role delimiters.
    tokenizer = load_tokenizer(directory, {"local_files_only": True, "trust_remote_code": False})
    return text, tokenizer
