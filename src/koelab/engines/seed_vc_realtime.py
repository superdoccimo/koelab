"""Real-time voice conversion using Seed-VC (DiT v1).

Based on Plachtaa/seed-vc real-time-gui.py.
Uses sounddevice for audio I/O, SOLA for crossfading.
"""

from __future__ import annotations

import os
import sys
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np


class RealtimeVC:
    """Real-time voice conversion engine using Seed-VC DiT model."""

    def __init__(
        self,
        *,
        block_time: float = 0.25,
        crossfade_time: float = 0.05,
        extra_time_ce: float = 2.5,
        extra_time_right: float = 2.0,
        diffusion_steps: int = 10,
        cfg_rate: float = 0.7,
        max_prompt_length: float = 3.0,
        device: str = "auto",
        input_device: int | str | None = None,
        output_device: int | str | None = None,
        fp16: bool = False,
        silence_threshold: float = 0.0,
        save_output: Path | None = None,
    ) -> None:
        self.block_time = block_time
        self.crossfade_time = crossfade_time
        self.extra_time_ce = extra_time_ce
        self.extra_time_right = extra_time_right
        self.diffusion_steps = diffusion_steps
        self.cfg_rate = cfg_rate
        self.max_prompt_length = max_prompt_length
        self.fp16 = fp16
        self.silence_threshold = silence_threshold
        self.save_output = save_output

        self._device_str = device
        self._input_device = input_device
        self._output_device = output_device
        self._device = None
        self._model_set = None
        self._stream = None
        self._running = False
        self._input_device_name = "not initialized"
        self._output_device_name = "not initialized"
        self._recorded_output_chunks: list[np.ndarray] = []

        # Buffers (initialized in start())
        self._input_wav = None
        self._input_wav_res = None
        self._sola_buffer = None
        self._fade_in_window = None
        self._fade_out_window = None
        self._reference_wav = None

        # Prompt cache
        self._prompt_condition = None
        self._mel2 = None
        self._style2 = None

        # Display throttle
        self._last_display_time = 0.0

        # Adaptive silence detection
        self._silent_blocks = 0
        self._noise_floor = 1e-4
        self._level_peak = 0.0
        self._speech_active = False
        self._silence_flushed = False

    def _capture_output_chunk(self, chunk: np.ndarray) -> None:
        if self.save_output is None:
            return
        self._recorded_output_chunks.append(np.asarray(chunk, dtype=np.float32).reshape(-1).copy())

    def _flush_output_capture(self) -> Path | None:
        if self.save_output is None:
            return None

        output_path = self.save_output
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if self._recorded_output_chunks:
            audio = np.concatenate(self._recorded_output_chunks)
        else:
            audio = np.zeros(0, dtype=np.float32)

        pcm16 = np.int16(np.clip(audio, -1.0, 1.0) * 32767)
        with wave.open(str(output_path), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(getattr(self, "_samplerate", 22050))
            wav_file.writeframes(pcm16.tobytes())
        self._recorded_output_chunks = []
        return output_path

    def _resolve_device(self) -> None:
        import torch

        if self._device_str == "auto":
            if torch.cuda.is_available():
                self._device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self._device = torch.device("mps")
            else:
                self._device = torch.device("cpu")
        else:
            self._device = torch.device(self._device_str)

    def load_models(self, repo_dir: Path) -> None:
        """Load the DiT v1 model for real-time inference."""
        import warnings

        import torch
        import yaml

        # Suppress noisy but harmless warnings during model loading
        warnings.filterwarnings("ignore", message=".*weight_norm.*", category=FutureWarning)
        warnings.filterwarnings("ignore", message=".*PySoundFile.*", category=UserWarning)
        warnings.filterwarnings("ignore", message=".*audioread.*", category=FutureWarning)

        self._resolve_device()

        # Ensure repo is on sys.path
        repo_str = str(repo_dir)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

        # Patch BigVGAN compatibility
        from koelab.engines.seed_vc import _patch_bigvgan

        _patch_bigvgan(repo_dir)

        # Suppress HF Hub and transformers logging noise
        import logging

        logging.getLogger("transformers").setLevel(logging.ERROR)
        logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)
        logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

        original_cwd = os.getcwd()
        try:
            os.chdir(repo_str)

            # Redirect stdout/stderr to suppress model loading print noise
            import io

            _real_stdout = sys.stdout
            _real_stderr = sys.stderr

            class _QuietStream(io.TextIOBase):
                """Swallow prints from upstream code."""

                def write(self, s):
                    return len(s)

                def flush(self):
                    pass

            sys.stdout = _QuietStream()
            sys.stderr = _QuietStream()

            from hf_utils import load_custom_model_from_hf
            from modules.commons import build_model, load_checkpoint, recursive_munch

            # Download DiT checkpoint if needed
            dit_checkpoint_path, dit_config_path = load_custom_model_from_hf(
                "Plachta/Seed-VC",
                "DiT_uvit_tat_xlsr_ema.pth",
                "config_dit_mel_seed_uvit_xlsr_tiny.yml",
            )

            config = yaml.safe_load(open(dit_config_path))
            model_params = recursive_munch(config["model_params"])
            model_params.dit_type = "DiT"
            model = build_model(model_params, stage="DiT")

            self._sr = config["preprocess_params"]["sr"]
            self._hop_length = config["preprocess_params"]["spect_params"]["hop_length"]

            model, _, _, _ = load_checkpoint(
                model,
                None,
                dit_checkpoint_path,
                load_only_params=True,
                ignore_modules=[],
                is_distributed=False,
            )
            for key in model:
                model[key].eval()
                model[key].to(self._device)
            model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)

            # CAMPPlus speaker encoder
            from modules.campplus.DTDNN import CAMPPlus

            campplus_path = load_custom_model_from_hf(
                "funasr/campplus",
                "campplus_cn_common.bin",
                config_filename=None,
            )
            campplus_model = CAMPPlus(feat_dim=80, embedding_size=192)
            campplus_model.load_state_dict(torch.load(campplus_path, map_location="cpu"))
            campplus_model.eval().to(self._device)

            # Vocoder
            vocoder_type = model_params.vocoder.type
            if vocoder_type == "bigvgan":
                from modules.bigvgan import bigvgan

                bigvgan_model = bigvgan.BigVGAN.from_pretrained(
                    model_params.vocoder.name,
                    use_cuda_kernel=False,
                )
                bigvgan_model.remove_weight_norm()
                vocoder_fn = bigvgan_model.eval().to(self._device)
            elif vocoder_type == "hifigan":
                from modules.hifigan.f0_predictor import ConvRNNF0Predictor
                from modules.hifigan.generator import HiFTGenerator

                hift_config = yaml.safe_load(open("configs/hifigan.yml"))
                hift_gen = HiFTGenerator(
                    **hift_config["hift"],
                    f0_predictor=ConvRNNF0Predictor(**hift_config["f0_predictor"]),
                )
                hift_path = load_custom_model_from_hf("FunAudioLLM/CosyVoice-300M", "hift.pt", None)
                hift_gen.load_state_dict(torch.load(hift_path, map_location="cpu"))
                vocoder_fn = hift_gen.eval().to(self._device)
            else:
                msg = f"Unknown vocoder type: {vocoder_type}"
                raise ValueError(msg)

            # Speech tokenizer
            speech_tokenizer_type = model_params.speech_tokenizer.type
            if speech_tokenizer_type == "xlsr":
                from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

                model_name = config["model_params"]["speech_tokenizer"]["name"]
                output_layer = config["model_params"]["speech_tokenizer"]["output_layer"]
                wav2vec_feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
                wav2vec_model = Wav2Vec2Model.from_pretrained(model_name)
                wav2vec_model.encoder.layers = wav2vec_model.encoder.layers[:output_layer]
                wav2vec_model = wav2vec_model.eval().half().to(self._device)

                def semantic_fn(waves_16k):
                    input_list = [waves_16k[b].cpu().numpy() for b in range(len(waves_16k))]
                    inputs = wav2vec_feature_extractor(
                        input_list,
                        return_tensors="pt",
                        return_attention_mask=True,
                        padding=True,
                        sampling_rate=16000,
                    ).to(self._device)
                    with torch.no_grad():
                        outputs = wav2vec_model(inputs.input_values.half())
                    return outputs.last_hidden_state.float()

            elif speech_tokenizer_type == "whisper":
                from transformers import AutoFeatureExtractor, WhisperModel

                whisper_name = model_params.speech_tokenizer.name
                whisper_model = WhisperModel.from_pretrained(
                    whisper_name,
                    torch_dtype=torch.float16,
                ).to(self._device)
                del whisper_model.decoder
                whisper_fe = AutoFeatureExtractor.from_pretrained(whisper_name)

                def semantic_fn(waves_16k):
                    inputs = whisper_fe(
                        [waves_16k.squeeze(0).cpu().numpy()],
                        return_tensors="pt",
                        return_attention_mask=True,
                    )
                    input_features = whisper_model._mask_input_features(
                        inputs.input_features,
                        attention_mask=inputs.attention_mask,
                    ).to(self._device)
                    with torch.no_grad():
                        outputs = whisper_model.encoder(
                            input_features.to(whisper_model.encoder.dtype),
                            head_mask=None,
                            output_attentions=False,
                            output_hidden_states=False,
                            return_dict=True,
                        )
                    s = outputs.last_hidden_state.to(torch.float32)
                    return s[:, : waves_16k.size(-1) // 320 + 1]
            else:
                msg = f"Unknown speech tokenizer: {speech_tokenizer_type}"
                raise ValueError(msg)

            # Mel spectrogram function
            mel_fn_args = {
                "n_fft": config["preprocess_params"]["spect_params"]["n_fft"],
                "win_size": config["preprocess_params"]["spect_params"]["win_length"],
                "hop_size": self._hop_length,
                "num_mels": config["preprocess_params"]["spect_params"]["n_mels"],
                "sampling_rate": self._sr,
                "fmin": config["preprocess_params"]["spect_params"].get("fmin", 0),
                "fmax": None
                if config["preprocess_params"]["spect_params"].get("fmax", "None") == "None"
                else 8000,
                "center": False,
            }
            from modules.audio import mel_spectrogram

            def to_mel(x):
                return mel_spectrogram(x, **mel_fn_args)

            self._model_set = (model, semantic_fn, vocoder_fn, campplus_model, to_mel, mel_fn_args)

            sys.stdout = _real_stdout
            sys.stderr = _real_stderr

        finally:
            sys.stdout = _real_stdout
            sys.stderr = _real_stderr
            os.chdir(original_cwd)

    def start(self, reference_path: Path) -> None:
        """Start real-time voice conversion stream."""
        import librosa
        import sounddevice as sd
        import torch
        import torchaudio.transforms as tat

        sr = self._model_set[-1]["sampling_rate"]
        self._reference_wav, _ = librosa.load(str(reference_path), sr=sr)

        self._samplerate = sr
        self._zc = sr // 50
        self._block_frame = int(np.round(self.block_time * sr / self._zc)) * self._zc
        self._block_frame_16k = 320 * self._block_frame // self._zc
        self._crossfade_frame = int(np.round(self.crossfade_time * sr / self._zc)) * self._zc
        self._sola_buffer_frame = min(self._crossfade_frame, 4 * self._zc)
        self._sola_search_frame = self._zc
        self._extra_frame = int(np.round(self.extra_time_ce * sr / self._zc)) * self._zc
        self._extra_frame_right = int(np.round(self.extra_time_right * sr / self._zc)) * self._zc

        total_input = (
            self._extra_frame
            + self._crossfade_frame
            + self._sola_search_frame
            + self._block_frame
            + self._extra_frame_right
        )
        self._input_wav = torch.zeros(total_input, device=self._device, dtype=torch.float32)
        self._input_wav_res = torch.zeros(
            320 * total_input // self._zc,
            device=self._device,
            dtype=torch.float32,
        )
        self._sola_buffer = torch.zeros(
            self._sola_buffer_frame,
            device=self._device,
            dtype=torch.float32,
        )
        self._skip_head = self._extra_frame // self._zc
        self._skip_tail = self._extra_frame_right // self._zc
        self._return_length = (
            self._block_frame + self._sola_buffer_frame + self._sola_search_frame
        ) // self._zc

        self._fade_in_window = (
            torch.sin(
                0.5
                * np.pi
                * torch.linspace(0.0, 1.0, steps=self._sola_buffer_frame, device=self._device)
            )
            ** 2
        )
        self._fade_out_window = 1 - self._fade_in_window

        self._resampler = tat.Resample(
            orig_freq=sr,
            new_freq=16000,
            dtype=torch.float32,
        ).to(self._device)

        # Reset prompt cache
        self._prompt_condition = None
        self._mel2 = None
        self._style2 = None
        self._silent_blocks = 0
        self._noise_floor = 1e-4
        self._level_peak = 0.0
        self._speech_active = False
        self._silence_flushed = False
        self._recorded_output_chunks = []

        # Start audio stream
        self._running = True
        stream_kwargs = {
            "callback": self._audio_callback,
            "blocksize": self._block_frame,
            "samplerate": sr,
            "channels": 1,
            "dtype": "float32",
            "device": (
                self._input_device if self._input_device is not None else sd.default.device[0],
                self._output_device if self._output_device is not None else sd.default.device[1],
            ),
        }
        self._stream = sd.Stream(
            **stream_kwargs,
        )
        self._stream.start()
        input_index, output_index = self._stream.device
        self._input_device_name = sd.query_devices(input_index, "input")["name"]
        self._output_device_name = sd.query_devices(output_index, "output")["name"]

    def _reset_stream_buffers(self) -> None:
        for name in ("_input_wav", "_input_wav_res", "_sola_buffer"):
            buf = getattr(self, name, None)
            if buf is not None:
                buf.zero_()

    def _detect_speech(self, in_level: float) -> tuple[bool, float, float, float]:
        level = max(in_level, 1e-6)
        if (not self._speech_active) or level <= self._noise_floor * 1.5:
            alpha = 0.2 if level < self._noise_floor else 0.05
            self._noise_floor = max(1e-6, (1 - alpha) * self._noise_floor + alpha * level)

        self._level_peak = max(level, self._level_peak * 0.92)

        if self.silence_threshold > 0:
            # When the user specifies a threshold, treat it as a fixed gate.
            start_threshold = self.silence_threshold
            stop_threshold = max(self.silence_threshold * 0.8, 1e-6)
        else:
            base_threshold = 0.001
            start_threshold = max(base_threshold, self._noise_floor * 3.0)
            stop_threshold = max(base_threshold * 0.7, self._noise_floor * 2.0)
        active_threshold = stop_threshold if self._speech_active else start_threshold
        is_speech = level >= active_threshold

        if is_speech:
            self._silent_blocks = 0
            self._speech_active = True
            self._silence_flushed = False
        else:
            self._silent_blocks += 1
            self._speech_active = False

        return is_speech, self._level_peak, start_threshold, stop_threshold

    @staticmethod
    def _clone_safe(t: Any) -> Any:
        """Clone tensor to escape inference mode if needed."""
        import torch

        if isinstance(t, torch.Tensor) and t.is_inference():
            return t.clone()
        return t

    def _infer(self, input_wav_res: Any) -> Any:
        """Run inference on a single chunk."""
        import torch
        import torchaudio
        import torchaudio.compliance.kaldi as kaldi

        model, semantic_fn, vocoder_fn, campplus_model, to_mel, mel_fn_args = self._model_set
        sr = mel_fn_args["sampling_rate"]
        hop_length = mel_fn_args["hop_size"]

        # Compute reference embeddings on first call
        if self._prompt_condition is None:
            ref_wav = self._reference_wav[: int(sr * self.max_prompt_length)]
            ref_tensor = torch.from_numpy(ref_wav).to(self._device)
            ori_16k = torchaudio.functional.resample(ref_tensor, sr, 16000)
            semantic_ref = semantic_fn(ori_16k.unsqueeze(0))
            feat2 = kaldi.fbank(
                ori_16k.unsqueeze(0),
                num_mel_bins=80,
                dither=0,
                sample_frequency=16000,
            )
            feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
            self._style2 = campplus_model(feat2.unsqueeze(0))
            self._mel2 = to_mel(ref_tensor.unsqueeze(0))
            target2_lengths = torch.LongTensor([self._mel2.size(2)]).to(self._mel2.device)
            self._prompt_condition = model.length_regulator(
                semantic_ref,
                ylens=target2_lengths,
                n_quantizers=3,
                f0=None,
            )[0]

        # Extract semantic features from input
        semantic_input = semantic_fn(input_wav_res.unsqueeze(0))

        ce_dit_frame_diff = int(2.0 * 50)
        semantic_input = semantic_input[:, ce_dit_frame_diff:]
        target_lengths = torch.LongTensor(
            [
                (self._skip_head + self._return_length + self._skip_tail - ce_dit_frame_diff)
                / 50
                * sr
                // hop_length
            ]
        ).to(semantic_input.device)

        cond = model.length_regulator(
            semantic_input,
            ylens=target_lengths,
            n_quantizers=3,
            f0=None,
        )[0]
        cat_condition = torch.cat([self._prompt_condition, cond], dim=1)

        # autocast only on GPU with fp16; CPU uses no extra context (already in no_grad)
        from contextlib import nullcontext

        use_autocast = self._device.type != "cpu" and self.fp16
        ctx = (
            torch.autocast(device_type=self._device.type, dtype=torch.float16)
            if use_autocast
            else nullcontext()
        )

        # Suppress tqdm in flow_matching module during real-time inference
        import modules.flow_matching as fm_mod

        original_tqdm = fm_mod.tqdm
        fm_mod.tqdm = lambda *a, **kw: original_tqdm(*a, **{**kw, "disable": True})
        try:
            with ctx:
                vc_target = model.cfm.inference(
                    cat_condition,
                    torch.LongTensor([cat_condition.size(1)]).to(self._mel2.device),
                    self._mel2,
                    self._style2,
                    None,
                    n_timesteps=self.diffusion_steps,
                    inference_cfg_rate=self.cfg_rate,
                )
        finally:
            fm_mod.tqdm = original_tqdm
            vc_target = vc_target[:, :, self._mel2.size(-1) :]
            vc_wave = vocoder_fn(vc_target).squeeze()

        output_len = self._return_length * sr // 50
        tail_len = self._skip_tail * sr // 50
        if tail_len > 0:
            return vc_wave[-output_len - tail_len : -tail_len]
        return vc_wave[-output_len:]

    def _audio_callback(
        self,
        indata: np.ndarray,
        outdata: np.ndarray,
        frames: int,
        time_info: Any,
        status: Any,
    ) -> None:
        """sounddevice callback — process each audio block."""
        import torch

        with torch.no_grad():
            self._audio_callback_inner(indata, outdata, frames)

    def _audio_callback_inner(
        self,
        indata: np.ndarray,
        outdata: np.ndarray,
        frames: int,
    ) -> None:
        import librosa
        import torch
        import torch.nn.functional as functional

        if not self._running:
            outdata[:] = 0
            return

        start = time.perf_counter()
        indata_mono = librosa.to_mono(indata.T)

        # Always update ring buffers with new audio
        in_level = np.abs(indata_mono).mean()
        now = time.perf_counter()

        # Shift input ring buffer
        self._input_wav[: -self._block_frame] = self._input_wav[self._block_frame :].clone()
        self._input_wav[-indata_mono.shape[0] :] = torch.from_numpy(indata_mono).to(self._device)

        # Resample to 16kHz for semantic extraction
        self._input_wav_res[: -self._block_frame_16k] = self._input_wav_res[
            self._block_frame_16k :
        ].clone()
        resampled = librosa.resample(
            self._input_wav[-indata_mono.shape[0] - 2 * self._zc :].cpu().numpy(),
            orig_sr=self._samplerate,
            target_sr=16000,
        )[320:]
        self._input_wav_res[-320 * (indata_mono.shape[0] // self._zc + 1) :] = torch.from_numpy(
            resampled
        ).to(self._device)

        is_speech, level_peak, start_threshold, stop_threshold = self._detect_speech(in_level)

        if not is_speech:
            outdata[:] = 0
            self._capture_output_chunk(outdata)
            self._sola_buffer[:] = 0
            flush_block_limit = max(2, int(np.ceil(0.5 / self.block_time)))
            if self._silent_blocks >= flush_block_limit and not self._silence_flushed:
                self._reset_stream_buffers()
                self._silence_flushed = True
            if now - self._last_display_time >= 0.5:
                self._last_display_time = now
                bar = "=" * min(int(in_level * 500), 30)
                msg = (
                    f"Lvl {in_level:.4f} thr {start_threshold:.4f} "
                    f"noise {self._noise_floor:.4f} | "
                    f"[{bar:<30}] silent"
                )
                print(f"\r{msg:<70}", end="", flush=True)
            return

        # Run inference
        try:
            infer_wav = self._infer(self._input_wav_res)
        except Exception as e:
            print(f"\r[Error] Inference failed: {e}", end="", flush=True)
            outdata[:] = 0
            return

        # SOLA crossfade algorithm
        conv_input = infer_wav[None, None, : self._sola_buffer_frame + self._sola_search_frame]
        cor_nom = functional.conv1d(conv_input, self._sola_buffer[None, None, :])
        cor_den = torch.sqrt(
            functional.conv1d(
                conv_input**2,
                torch.ones(1, 1, self._sola_buffer_frame, device=self._device),
            )
            + 1e-8
        )
        tensor = cor_nom[0, 0] / cor_den[0, 0]
        sola_offset = torch.argmax(tensor).item() if tensor.numel() > 1 else 0

        infer_wav = infer_wav[sola_offset:]
        infer_wav[: self._sola_buffer_frame] *= self._fade_in_window
        infer_wav[: self._sola_buffer_frame] += self._sola_buffer * self._fade_out_window
        self._sola_buffer[:] = infer_wav[
            self._block_frame : self._block_frame + self._sola_buffer_frame
        ]

        # Write output
        outdata[:] = infer_wav[: self._block_frame].cpu().numpy().reshape(-1, 1)
        self._capture_output_chunk(outdata)

        elapsed = time.perf_counter() - start
        now = time.perf_counter()
        if now - self._last_display_time >= 0.5:
            self._last_display_time = now
            bar = "=" * min(int(in_level * 500), 30)
            msg = (
                f"Lvl {in_level:.4f} thr {stop_threshold:.4f} "
                f"noise {self._noise_floor:.4f} | "
                f"Latency: {elapsed * 1000:.0f}ms | [{bar:<30}]"
            )
            print(f"\r{msg:<70}", end="", flush=True)

    def stop(self) -> Path | None:
        """Stop the real-time stream."""
        self._running = False
        if self._stream is not None:
            self._stream.abort()
            self._stream.close()
            self._stream = None
        return self._flush_output_capture()

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def device_name(self) -> str:
        return str(self._device) if self._device else "not initialized"

    @property
    def input_device_name(self) -> str:
        return self._input_device_name

    @property
    def output_device_name(self) -> str:
        return self._output_device_name
