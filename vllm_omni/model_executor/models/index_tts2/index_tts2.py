"""vLLM-omni wrapper for IndexTTS-2.

This module follows the same pattern as ``Qwen3TTSModelForGeneration``:
a thin ``nn.Module`` that the vLLM runner instantiates, with a ``forward``
method that delegates to the upstream ``indextts`` library for the actual
speech synthesis.

The upstream model handles its own weight loading from ``.pth`` checkpoints
so ``load_weights`` is intentionally a no-op.
"""

from __future__ import annotations

import base64
import os
import urllib.request
from collections.abc import Iterable
from typing import Any
from urllib.parse import urlparse

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.sequence import IntermediateTensors

from vllm_omni.model_executor.models.output_templates import OmniOutput

logger = init_logger(__name__)


# ---------------------------------------------------------------------------
# Audio I/O helpers
# ---------------------------------------------------------------------------


def _is_url(s: str) -> bool:
    try:
        u = urlparse(s)
        return u.scheme in ("http", "https") and bool(u.netloc)
    except Exception:
        return False


def _is_probably_base64(s: str) -> bool:
    if s.startswith("data:audio"):
        return True
    if ("/" not in s and "\\" not in s) and len(s) > 256:
        return True
    return False


def _decode_base64_to_wav_bytes(b64: str) -> bytes:
    if "," in b64 and b64.strip().startswith("data:"):
        b64 = b64.split(",", 1)[1]
    return base64.b64decode(b64)


def _load_audio_to_file(audio_ref: str) -> str:
    """Resolve *audio_ref* (path / URL / base64) to a local file path.

    The upstream ``indextts`` API expects a file path for reference audio,
    so we materialise remote/base64 sources to a temporary file and return
    the path.
    """
    if _is_url(audio_ref):
        import tempfile

        with urllib.request.urlopen(audio_ref) as resp:
            audio_bytes = resp.read()
        suffix = ".wav"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(audio_bytes)
        tmp.flush()
        tmp.close()
        return tmp.name

    if _is_probably_base64(audio_ref):
        import tempfile

        wav_bytes = _decode_base64_to_wav_bytes(audio_ref)
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        tmp.write(wav_bytes)
        tmp.flush()
        tmp.close()
        return tmp.name

    # Assume local path
    return audio_ref


# ---------------------------------------------------------------------------
# IndexTTS2Model – wrapper around ``indextts.infer_v2.IndexTTS2``
# ---------------------------------------------------------------------------


class IndexTTS2Model:
    """Thin wrapper that loads IndexTTS-2 via the ``indextts`` package and
    exposes a simple ``infer`` method returning ``(audio_np, sample_rate)``.
    """

    def __init__(self, tts_model, sample_rate: int = 24000):
        self.tts_model = tts_model
        self.sample_rate = sample_rate

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        *,
        use_fp16: bool = True,
        use_cuda_kernel: bool = False,
        **kwargs: Any,
    ) -> IndexTTS2Model:
        """Load the IndexTTS-2 model from *model_path*.

        Parameters
        ----------
        model_path:
            Directory containing the IndexTTS-2 checkpoints and ``config.yaml``.
        use_fp16:
            Half-precision inference (default ``True``).
        use_cuda_kernel:
            Use custom CUDA kernels when available (default ``False``).
        """
        from indextts.infer_v2 import IndexTTS2 as _IndexTTS2

        cfg_path = os.path.join(model_path, "config.yaml")
        if not os.path.isfile(cfg_path):
            raise FileNotFoundError(
                f"IndexTTS-2 config.yaml not found at {cfg_path}. "
                f"Please ensure {model_path} is a valid IndexTTS-2 checkpoint directory."
            )

        tts = _IndexTTS2(
            cfg_path=cfg_path,
            model_dir=model_path,
            is_fp16=use_fp16,
            use_cuda_kernel=use_cuda_kernel,
        )

        return cls(tts_model=tts, sample_rate=24000)

    @torch.inference_mode()
    def infer(
        self,
        text: str,
        ref_audio: str,
        *,
        emo_audio: str | None = None,
        emo_text: str | None = None,
        emo_alpha: float | None = None,
        target_dur: float | None = None,
        **kwargs: Any,
    ) -> tuple[np.ndarray, int]:
        """Synthesise speech.

        Parameters
        ----------
        text:
            Text to synthesise.
        ref_audio:
            Path / URL / base64 of the speaker reference audio.
        emo_audio:
            Optional emotion reference audio.
        emo_text:
            Optional emotion description text.
        emo_alpha:
            Emotion blending factor (0.0 – 1.0).
        target_dur:
            Target duration in seconds.

        Returns
        -------
        tuple[np.ndarray, int]
            ``(waveform_float32, sample_rate)``
        """
        import tempfile

        # Resolve audio references to local paths
        ref_audio_path = _load_audio_to_file(ref_audio)

        # Build kwargs for the upstream infer call
        infer_kwargs: dict[str, Any] = {}
        if target_dur is not None:
            infer_kwargs["target_dur"] = target_dur

        # Handle emotion parameters if the upstream API supports them
        if emo_audio is not None:
            emo_audio_path = _load_audio_to_file(emo_audio)
            infer_kwargs["emo_audio"] = emo_audio_path
        if emo_text is not None:
            infer_kwargs["emo_text"] = emo_text
        if emo_alpha is not None:
            infer_kwargs["emo_alpha"] = emo_alpha

        # The upstream API writes to a file; use a temp file then read back.
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            output_path = tmp.name

        try:
            self.tts_model.infer(
                ref_audio_path,
                text,
                output_path,
                **infer_kwargs,
            )
            audio, sr = sf.read(output_path, dtype="float32")
        finally:
            if os.path.exists(output_path):
                os.unlink(output_path)

        if audio.ndim > 1:
            audio = np.mean(audio, axis=-1)

        return audio.astype(np.float32), int(sr)


# ---------------------------------------------------------------------------
# IndexTTS2ModelForGeneration – vLLM-omni integration
# ---------------------------------------------------------------------------


class IndexTTS2ModelForGeneration(nn.Module):
    """vLLM-omni model wrapper for IndexTTS-2.

    Follows the same contract as ``Qwen3TTSModelForGeneration``:
    * ``forward()`` returns an ``OmniOutput`` with audio in ``multimodal_outputs``
    * ``load_weights()`` is a no-op (weights loaded by upstream library)
    * ``compute_logits()`` returns ``None`` (non-autoregressive)
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        model_path = vllm_config.model_config.model

        hf_config = vllm_config.model_config.hf_config
        use_fp16 = getattr(hf_config, "use_fp16", True)
        use_cuda_kernel = getattr(hf_config, "use_cuda_kernel", False)

        self.model = IndexTTS2Model.from_pretrained(
            model_path,
            use_fp16=use_fp16,
            use_cuda_kernel=use_cuda_kernel,
        )

        self.have_multimodal_outputs = True
        self.vllm_config = vllm_config

    # -- main entry point ---------------------------------------------------

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> OmniOutput:
        runtime_additional_information = kwargs.get("runtime_additional_information", [{}])
        if isinstance(runtime_additional_information, list) and len(runtime_additional_information) > 0:
            runtime_additional_information = runtime_additional_information[0]

        text = runtime_additional_information.pop("text", [""])[0]
        ref_audio = runtime_additional_information.pop("ref_audio", [""])[0]
        emo_audio_list = runtime_additional_information.pop("emo_audio", [None])
        emo_audio = emo_audio_list[0] if emo_audio_list else None
        emo_text_list = runtime_additional_information.pop("emo_text", [None])
        emo_text = emo_text_list[0] if emo_text_list else None
        emo_alpha_list = runtime_additional_information.pop("emo_alpha", [None])
        emo_alpha = emo_alpha_list[0] if emo_alpha_list else None
        target_dur_list = runtime_additional_information.pop("target_dur", [None])
        target_dur = target_dur_list[0] if target_dur_list else None

        # Profile / warmup: empty text → return short dummy audio
        if not text:
            logger.info("Profile run detected (empty text). Returning dummy audio.")
            dummy_audio = torch.zeros(2400, dtype=torch.float32)
            return OmniOutput(
                text_hidden_states=None,
                multimodal_outputs={
                    "model_outputs": dummy_audio,
                    "sr": torch.tensor(24000, dtype=torch.int),
                },
            )

        if not ref_audio:
            raise ValueError(
                "IndexTTS-2 requires a reference audio (ref_audio) for voice cloning. "
                "Please provide a path, URL, or base64-encoded audio."
            )

        audio_np, sr = self.model.infer(
            text=text,
            ref_audio=ref_audio,
            emo_audio=emo_audio,
            emo_text=emo_text,
            emo_alpha=emo_alpha,
            target_dur=target_dur,
        )

        return self.make_omni_output((audio_np, sr))

    # -- output conversion --------------------------------------------------

    def make_omni_output(
        self,
        model_outputs: torch.Tensor | OmniOutput | tuple,
        **kwargs: Any,
    ) -> OmniOutput:
        if isinstance(model_outputs, OmniOutput):
            return model_outputs

        if isinstance(model_outputs, tuple) and len(model_outputs) == 2:
            audio_data, sr = model_outputs
            if isinstance(audio_data, np.ndarray):
                audio_tensor = torch.from_numpy(audio_data).float()
            elif isinstance(audio_data, torch.Tensor):
                audio_tensor = audio_data.float()
            else:
                audio_tensor = torch.tensor(audio_data, dtype=torch.float32)
            return OmniOutput(
                text_hidden_states=None,
                multimodal_outputs={
                    "model_outputs": audio_tensor,
                    "sr": torch.tensor(int(sr), dtype=torch.int),
                },
            )

        if isinstance(model_outputs, torch.Tensor):
            return OmniOutput(
                text_hidden_states=None,
                multimodal_outputs={"model_outputs": model_outputs},
            )

        raise ValueError(f"Unsupported model_outputs type: {type(model_outputs)}")

    # -- required interface stubs -------------------------------------------

    def make_empty_intermediate_tensors(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> IntermediateTensors:
        return IntermediateTensors({})

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: Any = None,
        is_multimodal: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        return torch.zeros(
            (input_ids.shape[0], input_ids.shape[1], 1024),
            dtype=torch.bfloat16,
            device=input_ids.device,
        )

    def embed_multimodal(self, **kwargs: Any) -> Any:
        return None

    def load_weights(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> set[str]:
        loaded_params: set[str] = set()
        for name, _loaded_weight in weights:
            loaded_params.add(name)
        return loaded_params

    def compute_logits(
        self,
        hidden_states: torch.Tensor | OmniOutput,
        sampling_metadata: Any = None,
    ) -> torch.Tensor | None:
        return None
