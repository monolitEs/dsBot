"""Stateful PCM segmentation for one participant."""
from pathlib import Path
import io
import wave
from typing import NamedTuple

import numpy as np
from pydub.utils import audioop
import sherpa_onnx

from .transcription import SttError

MODEL_PATH = Path(__file__).resolve().parents[2] / 'models' / 'silero_vad.onnx'


class VoiceChunk(NamedTuple):
    wav: bytes
    continuation: bool  # Same phrase as the immediately preceding WAV.


class SpeechDetector:
    MAX_PHRASE_BYTES = 60 * 16000 * 2
    def __init__(self):
        if not MODEL_PATH.is_file():
            raise SttError('Missing models/silero_vad.onnx')
        config = sherpa_onnx.VadModelConfig()
        config.silero_vad.model = str(MODEL_PATH)
        config.silero_vad.threshold = 0.5
        config.silero_vad.min_speech_duration = 0.1
        config.silero_vad.min_silence_duration = 0.6
        config.sample_rate = 16000
        config.num_threads = 1
        self.model = sherpa_onnx.VadModel.create(config)
        self.window_bytes = self.model.window_size() * 2
        self.reset()

    def reset(self):
        self.model.reset()
        self.resampler = None
        self.raw = b''
        self.pending = bytearray()
        self.pre_roll = bytearray()
        self.phrase = bytearray()
        self.active = False
        self.continuation = False
        self.last_poll = None

    def feed(self, data: bytes, now: float, user_id=None, channel_id=None) -> list[VoiceChunk]:
        if data:
            self.raw += data
            count = len(self.raw) // 4 * 4  # PCM16 stereo frames may cross reads.
            mono = audioop.tomono(self.raw[:count], 2, 0.5, 0.5)
            self.raw = self.raw[count:]
            pcm, self.resampler = audioop.ratecv(mono, 2, 1, 48000, 16000, self.resampler)
        elif self.last_poll is not None:
            # Discord may send no packets during silence. Count wall time once.
            elapsed = min(2, max(0, now - self.last_poll))
            pcm = bytes(int(elapsed * 16000) * 2)
        else:
            pcm = b''
        self.last_poll = now
        self.pending.extend(pcm)
        completed = []
        count = len(self.pending) // self.window_bytes * self.window_bytes
        for offset in range(0, count, self.window_bytes):
            frame = self.pending[offset:offset + self.window_bytes]
            samples = np.frombuffer(frame, dtype='<i2').astype(np.float32) / 32768
            reason = self._append_frame(frame, self.model.is_speech(samples))
            if reason:
                if reason == 'silence' and not data:
                    reason = 'no_packets'
                continues = reason == 'duration_limit' and self.active
                wav = self._finish_phrase(reason, user_id, channel_id)
                completed.append(VoiceChunk(wav, self.continuation))
                self.continuation = continues
        del self.pending[:count]
        return completed

    def _append_frame(self, frame, speaking):
        if not self.active and not speaking:
            self.continuation = False
            self.pre_roll.extend(frame)
            del self.pre_roll[:-9600]  # Keep 300 ms before confirmed speech.
            return
        if not self.active:
            self.phrase.extend(self.pre_roll)
            self.pre_roll.clear()
            print('STT: Обнаружена речь')
        self.phrase.extend(frame)
        self.active = speaking
        if len(self.phrase) >= self.MAX_PHRASE_BYTES:
            return 'duration_limit'
        if not speaking:
            return 'silence'

    def _finish_phrase(self, reason, user_id, channel_id):
        pcm = self.phrase[:self.MAX_PHRASE_BYTES]
        del self.phrase[:len(pcm)]
        if not self.active:
            self.phrase.clear()
        self.active = bool(self.phrase)
        output = io.BytesIO()
        with wave.open(output, 'wb') as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(pcm)
        print(f'VAD: INFO Конец речи, причина={reason} channel={channel_id} '
              f'user={user_id} duration_s={len(pcm) / 32000:.3f}')
        return output.getvalue()
