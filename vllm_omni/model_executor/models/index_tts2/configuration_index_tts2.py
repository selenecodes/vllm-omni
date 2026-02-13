"""HuggingFace-style configuration for IndexTTS-2.

IndexTTS-2 natively uses a YAML config and .pth checkpoints.  This thin
``PretrainedConfig`` subclass bridges the two worlds so that vLLM / Omni can
discover the model via ``AutoConfig`` without requiring IndexTTS-2 to ship a
``config.json``.
"""

from transformers.configuration_utils import PretrainedConfig
from transformers.utils import logging

logger = logging.get_logger(__name__)


class IndexTTS2Config(PretrainedConfig):
    """Configuration for :class:`IndexTTS2ForConditionalGeneration`.

    When used with vLLM-omni the ``model`` path points at the IndexTTS-2
    checkpoint directory.  The actual model loading is delegated entirely to
    ``indextts.infer_v2.IndexTTS2``; this config merely stores the minimal
    metadata that vLLM's ``ModelConfig`` / ``AutoConfig`` machinery requires.

    Args:
        model_dir: Path to the IndexTTS-2 checkpoint directory.
        sample_rate: Output waveform sample rate (default 24 000 Hz).
        use_fp16: Whether to load the model in FP16 (default ``True``).
        use_cuda_kernel: Whether to enable custom CUDA kernels (default ``False``).
        model_dim: GPT hidden dimension (default 1024).
        num_layers: Number of GPT transformer layers (default 24).
        num_heads: Number of GPT attention heads (default 16).
        max_mel_tokens: Maximum mel-spectrogram token length (default 600).
        max_text_tokens: Maximum text token length (default 400).
        number_text_tokens: Text vocabulary size (default 148).
        number_mel_codes: Mel code-book size (default 8194).
    """

    model_type = "index_tts2"

    def __init__(
        self,
        model_dir: str | None = None,
        sample_rate: int = 24000,
        use_fp16: bool = True,
        use_cuda_kernel: bool = False,
        # GPT architectural parameters (sensible defaults matching IndexTTS-2)
        model_dim: int = 1024,
        num_layers: int = 24,
        num_heads: int = 16,
        max_mel_tokens: int = 600,
        max_text_tokens: int = 400,
        number_text_tokens: int = 148,
        number_mel_codes: int = 8194,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.model_dir = model_dir
        self.sample_rate = sample_rate
        self.use_fp16 = use_fp16
        self.use_cuda_kernel = use_cuda_kernel

        # GPT params – exposed so vLLM can introspect hidden_size / num_heads.
        self.model_dim = model_dim
        self.hidden_size = model_dim
        self.num_layers = num_layers
        self.num_hidden_layers = num_layers
        self.num_heads = num_heads
        self.num_attention_heads = num_heads
        self.max_mel_tokens = max_mel_tokens
        self.max_text_tokens = max_text_tokens
        self.number_text_tokens = number_text_tokens
        self.number_mel_codes = number_mel_codes

        # Dummy fields expected by vLLM's multimodal plumbing.
        self.image_token_id = 0
        self.video_token_id = 0
        self.vision_start_token_id = 0
        self.vision_config = PretrainedConfig()
        self.vision_config.spatial_merge_size = 1

    def get_text_config(self, **kwargs):
        """Return *self* so vLLM can read ``hidden_size`` / ``num_attention_heads``."""
        return self


__all__ = ["IndexTTS2Config"]
