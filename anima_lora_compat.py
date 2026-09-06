"""Scoped legacy Anima LoRA support for Umbra's loaders; never patches Comfy globally."""

import logging
import re


# Layout facts from Gazingstars123/Anima-2.9B's official expand_manifest.json.
# https://huggingface.co/Gazingstars123/Anima-2.9B/blob/main/expand_manifest.json
_NEW_LAYERS = {2, 5, 8, 11, 14, 17, 21, 24, 27, 30, 33, 36}
BASE_LAYER_TARGETS = tuple(layer for layer in range(40) if layer not in _NEW_LAYERS)
_BLOCK_KEY = re.compile(
    r"^(?:(?:diffusion_model\.|net\.|transformer\.)?blocks\."
    r"(?P<dot>\d+)(?=\.)|lora_unet_(?:net_)?blocks_(?P<underscore>\d+)(?=_))"
)


class AnimaLoraCompatibilityError(ValueError):
    pass


def prepare_anima_lora(model, state):
    """Reindex proven 28-block LoRAs in memory, preserving cached tensors and TE keys."""
    if model is None:
        return state
    diffusion = model.get_model_object("diffusion_model")
    if not hasattr(diffusion, "llm_adapter") or len(getattr(diffusion, "blocks", ())) != 40:
        return state

    matches = {key: _BLOCK_KEY.match(key) for key in state if isinstance(key, str)}
    matches = {key: match for key, match in matches.items() if match is not None}
    indices = {int(match.group("dot") or match.group("underscore")) for match in matches.values()}
    if not indices:
        return state
    if max(indices) >= 40:
        raise AnimaLoraCompatibilityError("This LoRA targets more layers than Anima 2.9B supports.")
    if max(indices) >= 28:
        # Includes native 40-block LoRAs and already-converted legacy LoRAs.
        return state
    if indices != set(range(28)):
        raise AnimaLoraCompatibilityError(
            "Cannot determine whether this partial-layer LoRA uses original Anima or Anima 2.9B indices. "
            "Use a confirmed 2.9B-converted LoRA; refusing to apply it to potentially incorrect layers."
        )

    remapped = {}
    for key, tensor in state.items():
        match = matches.get(key)
        if match is None:
            remapped[key] = tensor
            continue
        group = "dot" if match.group("dot") is not None else "underscore"
        start, end = match.span(group)
        destination = BASE_LAYER_TARGETS[int(match.group(group))]
        remapped[key[:start] + str(destination) + key[end:]] = tensor
    logging.info("[Umbra] Applied legacy Anima LoRA layer mapping: 28 -> 40 blocks (in memory).")
    return remapped
