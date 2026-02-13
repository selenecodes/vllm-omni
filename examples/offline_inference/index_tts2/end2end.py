"""Offline inference demo for IndexTTS-2 via vLLM Omni.

Demonstrates zero-shot voice cloning with optional emotion control.
"""

import os
from typing import NamedTuple

import soundfile as sf

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

from vllm import SamplingParams
from vllm.utils.argparse_utils import FlexibleArgumentParser

from vllm_omni import Omni


class QueryResult(NamedTuple):
    """Container for a prepared Omni request."""

    inputs: dict | list[dict]
    model_name: str


def get_tts_query(
    text: str,
    ref_audio: str,
    model_path: str,
    *,
    emo_audio: str | None = None,
    emo_text: str | None = None,
    emo_alpha: float | None = None,
) -> QueryResult:
    """Build an IndexTTS-2 voice-cloning query.

    Args:
        text: Text to synthesise.
        ref_audio: Path / URL / base64 of the reference speaker audio.
        model_path: Local path to the IndexTTS-2 checkpoint directory.
        emo_audio: Optional emotion reference audio.
        emo_text: Optional emotion description text.
        emo_alpha: Emotion blending factor (0.0 – 1.0).
    """
    prompt = f"<|tts|>{text}"
    additional_information: dict = {
        "text": [text],
        "ref_audio": [ref_audio],
    }
    if emo_audio is not None:
        additional_information["emo_audio"] = [emo_audio]
    if emo_text is not None:
        additional_information["emo_text"] = [emo_text]
    if emo_alpha is not None:
        additional_information["emo_alpha"] = [emo_alpha]

    inputs = {
        "prompt": prompt,
        "additional_information": additional_information,
    }
    return QueryResult(inputs=inputs, model_name=model_path)


def get_batch_query(model_path: str, ref_audio: str) -> QueryResult:
    """Build a batch of IndexTTS-2 queries for demonstration."""
    texts = [
        "Hello, this is a test of the IndexTTS-2 voice cloning system.",
        "The quick brown fox jumps over the lazy dog.",
    ]
    inputs = []
    for text in texts:
        prompt = f"<|tts|>{text}"
        inputs.append(
            {
                "prompt": prompt,
                "additional_information": {
                    "text": [text],
                    "ref_audio": [ref_audio],
                },
            }
        )
    return QueryResult(inputs=inputs, model_name=model_path)


def main(args):
    """Run offline inference."""
    if args.use_batch_sample:
        query_result = get_batch_query(args.model, args.ref_audio)
    else:
        query_result = get_tts_query(
            text=args.text,
            ref_audio=args.ref_audio,
            model_path=args.model,
            emo_audio=args.emo_audio,
            emo_text=args.emo_text,
            emo_alpha=args.emo_alpha,
        )

    omni = Omni(
        model=query_result.model_name,
        stage_configs_path=args.stage_configs_path,
        log_stats=args.log_stats,
        stage_init_timeout=args.stage_init_timeout,
    )

    sampling_params = SamplingParams(
        temperature=0.9,
        top_p=1.0,
        top_k=50,
        max_tokens=2048,
        detokenize=False,
    )

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    omni_generator = omni.generate(query_result.inputs, [sampling_params])
    for stage_outputs in omni_generator:
        for output in stage_outputs.request_output:
            request_id = output.request_id
            audio_tensor = output.outputs[0].multimodal_output["audio"]
            audio_samplerate = output.outputs[0].multimodal_output["sr"].item()

            audio_numpy = audio_tensor.float().detach().cpu().numpy()
            if audio_numpy.ndim > 1:
                audio_numpy = audio_numpy.flatten()

            output_wav = os.path.join(output_dir, f"output_{request_id}.wav")
            sf.write(output_wav, audio_numpy, samplerate=audio_samplerate, format="WAV")
            print(f"Request ID: {request_id}, Saved audio to {output_wav}")


def parse_args():
    parser = FlexibleArgumentParser(description="IndexTTS-2 offline inference demo via vLLM Omni")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to the IndexTTS-2 checkpoint directory.",
    )
    parser.add_argument(
        "--ref-audio",
        type=str,
        required=True,
        help="Path to the reference speaker audio file.",
    )
    parser.add_argument(
        "--text",
        type=str,
        default="Hello, this is a test of the IndexTTS-2 voice cloning system.",
        help="Text to synthesise.",
    )
    parser.add_argument(
        "--emo-audio",
        type=str,
        default=None,
        help="Path to emotion reference audio (optional).",
    )
    parser.add_argument(
        "--emo-text",
        type=str,
        default=None,
        help="Emotion description text (optional).",
    )
    parser.add_argument(
        "--emo-alpha",
        type=float,
        default=None,
        help="Emotion blending factor 0.0-1.0 (optional).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output_audio",
        help="Output directory for WAV files.",
    )
    parser.add_argument(
        "--stage-configs-path",
        type=str,
        default=None,
        help="Path to stage configs YAML.",
    )
    parser.add_argument(
        "--log-stats",
        action="store_true",
        default=False,
        help="Enable statistics logging.",
    )
    parser.add_argument(
        "--stage-init-timeout",
        type=int,
        default=300,
        help="Timeout for stage initialisation in seconds.",
    )
    parser.add_argument(
        "--use-batch-sample",
        action="store_true",
        default=False,
        help="Run a batch of two sample prompts.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
